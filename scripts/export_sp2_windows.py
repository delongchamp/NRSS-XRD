"""Export actual SP2 window fixtures through the installed production routes."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import gemmi
import numpy as np

from NRSS_XRD import (
    Beam, CoherenceDomain, Crystal, FiniteDomain, Layer, LayerStack, LayeredScattering, OOPRule,
    OpticalConstants, ScatteringRegion, atomic_f0, layered_chart_powder,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.coherence_window import box_moments
from NRSS_XRD.qualification import installed_wheel_digest, stable_digest
from NRSS_XRD.sp2_dispatch import array_identity
from check_ac_strips import DEPTHS, DEPTH_WEIGHTS, experiment
from check_p3ht_dwba import motif_cell
from check_p3ht_textured import tensor_setup
from qualification_sp2_cases import _connected


INPUTS = ("plans/born_window_reference.json", "plans/dwba_window_reference.json",
          "plans/film_window_reference.json", "reference/window/window.json", "reference/connected/n1.json",
          "reference/connected/n4.json", "tools/window_check.py", "plans/window_workloads.json")


def input_hash(packet):
    checksum = sha256()
    for name in INPUTS:
        checksum.update(name.encode()+b"\0"+sha256((packet/name).read_bytes()).digest())
    return checksum.hexdigest()


def complex_array(pairs):
    array = np.asarray(pairs)
    return array[...,0]+1j*array[...,1]


def complex_pairs(array):
    return np.stack([array.real, array.imag], axis=-1)


class Export:
    def __init__(self, packet, data, backend, registry, *, angle_block):
        self.packet, self.data, self.registry = packet, data, registry
        self.medium = resolve_backend(backend)
        self.native_backend = backend
        self.calls = []
        self.angle_block = angle_block

    def _registry(self, family):
        return self.registry.get(family) if isinstance(self.registry,dict) else self.registry

    def run(self, arm, *, connected=True):
        begin = perf_counter()
        reference = arm == "reference"
        arrays = {}
        self._born(arrays, reference)
        self._paths(arrays, reference)
        self._film(arrays, reference)
        self._radial(arrays, reference)
        self._smooth(arrays, reference)
        if connected:
            self._cuts(arrays, reference)
        print(arm, len(arrays), round(perf_counter()-begin, 3), flush=True)
        return arrays

    def _load(self, name):
        return json.loads((self.packet/name).read_bytes())

    def _put(self, arrays, outputs, method, details, physical):
        self.medium.synchronize()
        host = {key: self.medium.to_host(value) for key,value in outputs.items()}
        arrays.update({key: value.tolist() for key,value in host.items()})
        self.calls.append(dict(backend=self.native_backend, requested=method, executed=details["executed"],
                               output_sha256=stable_digest({key: array_identity(value) for key,value in host.items()}),
                               keys=list(host), physical=physical))

    def _born(self, arrays, reference):
        info = self._load(INPUTS[0])["inputs"]
        chain = info["chains"]
        period = chain["period_A"]
        q = np.column_stack([np.asarray(chain["qa_rad"])/period, np.zeros((len(chain["qa_rad"]),2))])
        mode = "box_pair" if reference else "auto"
        options = dict(backend=self.native_backend, method=mode, recipe_registry=self._registry("CBOX"))
        for tag in ("mono", "two"):
            case = chain[tag]
            sites = case["sites_fractional"]
            u = np.column_stack([sites, np.zeros((len(sites),2))])
            domain = CoherenceDomain((case["full_width_A"]/10,.1,.1), phase=(None,0,0))
            result = domain.born(np.diag([period,1.,1.]), u, q, case["amplitudes_e"], **options)
            self._put(arrays, {f"born/{tag}_window_e2": result.per_window.real.ravel()}, mode, result.diagnostics,
                      dict(chain=tag, period_A=period, fractional=u.tolist(), q_Ainv=q.tolist(), **domain.provenance()))
        case = info["skew"]
        cell, q, u, pose = (np.asarray(case[key]) for key in (
            "cell_columns_A", "q_lab_Ainv", "fractional_sites", "crystal_to_lab"))
        amplitudes = complex_array(case["constant_crystal_tensors_e"])
        domain = CoherenceDomain(np.asarray(case["full_face_separations_A"])/10)
        e = complex_array(case["incident_lab"])
        a = np.asarray(case["analyzer_lab"])
        project = np.einsum("rai,sj->rasij", a, e).reshape(len(q),2,len(e),9)
        xp = self.medium.xp
        with self.medium.context():
            proj = xp.asarray(project)
            def power(moment):
                return xp.einsum("rasu,ruv,rasv->ras", proj, moment, proj.conj()).real

            for compensated in (False, True):
                held = "uniform" if compensated else None
                answer = domain.born(cell, u, q, amplitudes, rotation=pose, reference=held, **options)
                values = ({"born/skew_contrast_per_cell_e2": power(answer.per_cell)} if compensated else {
                    "born/skew_window_e2": power(answer.per_window), "born/skew_per_cell_e2": power(answer.per_cell)})
                self._put(arrays, values, mode, answer.diagnostics, dict(input="skew", uniform=compensated,
                          cell=array_identity(cell), fractional=array_identity(u), q=array_identity(q),
                          tensors=array_identity(amplitudes), lab_projector=array_identity(project), **domain.provenance()))
            shifts = np.arange(3*len(u), dtype=int).reshape(len(u),3)%7-3
            transformed = domain.born(cell, (u+shifts)[::-1], q, amplitudes[::-1],
                                      rotation=pose, reference="uniform", **options)
            self._put(arrays, {"born/reindexed_contrast_per_cell_e2": power(transformed.per_cell)},
                      mode, transformed.diagnostics, dict(input="skew reindex", shifts=shifts.tolist(), reversed=True))

    def _paths(self, arrays, reference):
        data = self._load(INPUTS[1])
        e = complex_array(data["axes"]["incident_jones"])
        mode = "path_overlap" if reference else "auto"
        for row in data["rows"]:
            item = row["inputs"]
            y = np.asarray(item["y_over_a"])
            q = complex_array(item["qza"])
            c = complex_array(item["C_e"]).reshape(len(q),len(y),4)
            bg = complex_array(item["B_e"]).sum(0).reshape(1,4)
            u = np.column_stack([np.zeros((len(y),2)),y])
            width = item["window_over_a"]
            domain = CoherenceDomain((.1,.1,width/10), phase=(0.,0.,None)).resolve(np.eye(3))
            rate = np.column_stack([np.zeros((len(q),2)),-1j*q])
            c *= np.exp(np.where(rate[:,2].real > 0, rate[:,2]*width, 0.))[:,None,None]
            answer = box_moments(self.medium, domain, u, c[None], rate[None], reference=bg, method=mode)
            mean = self.medium.to_host(answer.mean_amplitude).reshape(2,2)
            raw = self.medium.to_host(answer.per_window)[0]
            power = np.einsum("oioj,si,sj->os", raw.reshape(2,2,2,2), e, e.conj()).real
            prefix = "paths/"+row["case"]+"/"
            self._put(arrays, {prefix+"mean_jones_e": complex_pairs(mean), prefix+"coherency_e2": complex_pairs(raw),
                               prefix+"power_e2": power, prefix+"power_per_cell_e2": power/width},
                      mode, answer.diagnostics, item | {"incident": data["axes"]["incident_jones"]})

    def _film(self, arrays, reference):
        energy = 2477.6
        depth, width, period = 230., 10., 7.6
        indices = [3.6e-5+2e-7j, 8.4e-5+3e-7j]
        critical = np.degrees(np.arccos(1-indices[0].real))
        angles = np.deg2rad([critical-.06,critical-.0005,critical,critical+.0005,critical+.06,1.6,80.9009])
        optical = [OpticalConstants(None,n,scope="bulk",quantity="index_decrement") for n in indices]
        stack = LayerStack(Layer("air"), [Layer("film",optical[0],thickness_nm=100.)], Layer("substrate",optical[1]))
        beam = Beam.grazing(1.6, "s")
        rays = np.column_stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)])
        plan = LayeredScattering(stack, energy, beam.k_in, rays, backend=self.native_backend)
        crystal = Crystal([[.5,.5,-.08],[.5,.5,-.43]], site_ids=["C1","C2"],
                          cell=np.diag([1.,1.,period]), fractional=True)
        domain = CoherenceDomain((.1,.1,width/10), phase=(0.,0.,None))
        region = ScatteringRegion.from_crystal("film", crystal, [1.1+.6j,-.7+.25j], domain=domain,
                                               origin_A=(0,0,-depth-width/2))
        mode = "path_overlap" if reference else "auto"
        cell, raw, _, details = plan.window_power(region, fields=beam.polarization, method=mode,
                                                   recipe_registry=self._registry("CDWB"))
        self._put(arrays, dict(zip(("film/s_to_s_per_window_e2","film/s_to_s_per_cell_e2"),
                                   (raw[:,0,0],cell[:,0,0]),strict=True)), mode, details,
                  plan._window_power_inputs((region,), beam.polarization, None, None, 257))

    def _radial(self, arrays, reference):
        folder = self.packet/"reference/window"
        energy = 2477.6
        crystal = Crystal.from_cif(folder/"P3HT_Dudenko.cif", x_hkl=[1,0,0], z_uvw=[0,0,1])
        inverse = np.linalg.inv(crystal.cell_A)
        pitch = 1/np.linalg.norm(inverse, axis=1)
        magnitude = np.linspace(1.2,2.8,321)*2*np.pi/pitch[1]
        q = magnitude[:,None]*inverse[1]*pitch[1]
        data = np.genfromtxt(folder/"S_anomalous.csv",delimiter=",",names=True)
        line, = data[data["energy_eV"] == energy]
        correction = {"C": complex(*gemmi.cromer_liberman(6, energy)).conjugate(), "H": 0j,
                      "S": line["fp_z"]-1j*line["fpp_z"]}
        factors = np.stack([atomic_f0(e,magnitude)+correction[e] for e in crystal.elements],axis=1)
        mode = "box_pair" if reference else "auto"
        for i,width in enumerate([pitch[1]/10,1.,2*pitch[1]/10,3.,5.]):
            domain = CoherenceDomain((pitch[0]/10,width,pitch[2]/10), phase=(0.,None,0.))
            answer = domain.born(crystal.cell_A, crystal.fractional, q, factors, method=mode,
                                 backend=self.native_backend, reference="uniform", recipe_registry=self._registry("CBOX"))
            self._put(arrays, {f"radial/{i}": answer.per_cell.real.ravel()}, mode, answer.diagnostics,
                      dict(energy_eV=energy, cell=array_identity(crystal.cell_A), fractional=array_identity(crystal.fractional),
                           q=array_identity(q), factors=array_identity(factors), **domain.provenance()))

    def _smooth(self, arrays, reference):
        q = np.column_stack([[0.,.37,np.pi/2,np.pi,2*np.pi-.11,2*np.pi],np.zeros((6,2))])
        for envelope in ("gaussian","exponential"):
            for i,ratio in enumerate([.35,1.3,3.25]):
                domain = CoherenceDomain((.1*ratio,.0005,.0005), envelope=envelope)
                mode = envelope+"_pair" if reference else "auto"
                answer = domain.born(np.eye(3),[[0.,0.,0.]],q,[1.],method=mode,backend=self.native_backend,
                                     recipe_registry=self._registry("CGAU" if envelope=="gaussian" else "CEXP"))
                self._put(arrays,{f"smooth/{envelope}_{i}": answer.per_cell.real.ravel()}, mode, answer.diagnostics,
                          dict(cell_A=np.eye(3).tolist(), q_Ainv=q.tolist(), **domain.provenance()))

    def _cuts(self, arrays, reference):
        model = experiment(self.data,.172,1)
        centered = model["rays"][[len(model["rays"])//2]]
        k_in, fields = model["beam"].k_in, model["beam"].fields([0.])
        mode = "dense_reference" if reference else "auto"
        for height in (1,4):
            rules = [OOPRule.solid_angle(48., b, g, 241, gamma_shift=.687, spin_shift=.783)
                     for b,g in (((48,70),(56,134)) if height == 1 else ((52,81),(60,145)))]
            repeats = np.array([4,1,height])
            lattice = model["crystal"].cell_A
            domain = FiniteDomain(repeats,lattice,origin_A=-lattice@(repeats-1)/2)
            combined = {}
            for label,cut in zip("AB",_connected(model["crystal"]),strict=True):
                grain,tensor,q0,elastic = tensor_setup(self.data,cut,2477.6)
                plan = LayeredScattering(model["stack"], 2477.6, k_in, centered, backend=self.native_backend,
                                         trial_workspace_bytes=2**28)
                regions = [ScatteringRegion.from_crystal("P3HT",grain,tensor,domain=domain,origin_A=(0,0,-500.),
                            uniform_cell=motif_cell(grain),rotation=chart,elastic_terms=elastic,
                            elastic_reference_Ainv=q0) for chart in model["charts"]]
                _, _, mixture, details = layered_chart_powder(plan, regions, rules, DEPTHS, DEPTH_WEIGHTS, (.6,.4),
                    fields=fields, pole_block=self.angle_block, method=mode, recipe_registry=self._registry("JOINT"))
                key = f"connected/{height}/{label}"
                self._put(arrays, {key: mixture[0]}, mode, details, dict(repeats=repeats.tolist(), cut=label,
                          basis=grain.provenance, eV=2477.6, center=centered.tolist(), powers_norm="per crystallite"))
                combined[label] = mixture[0]
            value = .37*combined["A"]+.63*combined["B"]
            self._put(arrays, {f"connected/{height}/mixture": value}, "power_mixture",
                      dict(executed="power_mixture"), dict(mass=[.37,.63], order=["A","B"]))
            print("connected", height, mode, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--backend",required=True,choices=("numpy","cupy"))
    parser.add_argument("--commit",required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--registry",type=Path)
    selection.add_argument("--registry-set",type=Path,help="map exact family IDs to live private registry paths")
    parser.add_argument("--stage", choices=("installed","restored","development"),default="installed")
    parser.add_argument("--angle-block",type=int,default=64)
    parser.add_argument("--skip-connected",action="store_true")
    args=parser.parse_args()
    wheel=installed_wheel_digest()
    if not wheel and args.stage != "development":
        raise ValueError("export from a verified wheel installation")
    if args.skip_connected and args.stage != "development":
        parser.error("installed acceptance requires all connected fixtures")
    registry = args.registry
    if args.registry_set is not None:
        registry = json.loads(args.registry_set.read_bytes())
        if (not isinstance(registry,dict) or
                not set(registry) <= {"CBOX","CGAU","CEXP","CDWB","CEDIT","CMIX","JOINT"} or
                any(type(path) is not str or not Path(path).is_absolute() for path in registry.values())):
            raise ValueError("supply absolute live registry paths by family")
    state = Export(args.packet,args.data,args.backend,registry,angle_block=args.angle_block)
    identity = dict(backend=args.backend,stage=args.stage,commit=args.commit,wheel_sha256=wheel,
                    input_sha256=input_hash(args.packet))
    arrays = {}
    for arm in ("reference","automatic"):
        arrays[arm] = state.run(arm,connected=not args.skip_connected)
    args.output.mkdir(parents=True,exist_ok=True)
    stage = {"installed":"pre-","restored":"","development":"dev-"}[args.stage]
    basename = "window-"+stage+args.backend
    evidence = basename+"-execution.json"
    device = {"device_calls": len(state.calls), "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES")}
    def write(name,value):
        with (args.output/name).open("x") as dest:
            json.dump(value,dest,allow_nan=False,indent=2)
            dest.write("\n")
    dispatch = registry if isinstance(registry,dict) else None if registry is None else str(registry)
    write(evidence,identity | {"calls":state.calls,"registry":dispatch} | (device if args.backend=="cupy" else {}))
    write(basename+".json",identity | dict(schema="SP2-window-v1",origins="uniform_common",runs=arrays,
                                            execution_evidence="checks/"+evidence))


if __name__ == "__main__":
    main()
