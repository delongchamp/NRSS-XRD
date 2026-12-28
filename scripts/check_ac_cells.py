"""Export actual alphas' uniform-cell ET and signed OOP observables."""

import argparse
import json
from pathlib import Path

import numpy as np

from NRSS_XRD import Beam, DetectorPanel, LayeredPowder, OOPRule, ScatteringRegion
from NRSS_XRD.conventions import wavelength_A
from check_p3ht_dwba import fixture, motif_cell
from check_p3ht_textured import tensor_setup
from check_spectral_screen import setup


ET = {
    "joint-primary": (4, 4, 5, .172, 0.),
    "joint-held_out": (7, 5, 9, .075, .047),
    "joint-sentinel": (1, 1, 3, .172, -.051),
    "small-primary": (1, 1, 5, .172, 0.),
    "small-held_out": (4, 3, 7, .075, -.073),
    "small-sentinel": (1, 1, 3, .075, .061),
}


def finite(value):
    array = np.asarray(value)
    return np.where(np.isfinite(array), array.astype(object), None).tolist()


def et_checks(packet, backend):
    arrays, records = {}, {}
    for name, (slots, poses, rays, pitch, offset) in ET.items():
        plan = setup(packet, pitch, rays, poses, slots, shaped_density=poses > 1, offset=offset)
        recipes, diagnostics = {}, {}
        for recipe in ("direct", "compact", "spectral_batch"):
            out = plan.run(recipe=recipe, backend=backend, ray_block=64,
                           energy_block=4, pose_block=4, trial_workspace_bytes=64*2**20)
            recipes[recipe] = {"node": finite(out.I_node_analyzed_integral)}
            trace = json.loads(out.attrs["provenance_json"])
            if set(trace["executed_group_tiles"]) != {recipe}:
                raise RuntimeError(f"{name} requested {recipe} and executed {trace['executed_group_tiles']}")
            diagnostics[recipe] = {
                "trace": trace, "node_valid": out.node_valid.values.tolist(),
                "coverage": finite(out.coverage), "labeled_integral": finite(out.I_analyzed_integral),
            }
            if "I_detector" in out:
                diagnostics[recipe]["readout"] = finite(out.I_detector)
        arrays["ET-"+name] = recipes
        records["ET-"+name] = diagnostics
    return arrays, records


def crop_checks(packet, archive, backend):
    energy, crystal, _, domain, *_ = fixture(packet)
    stack = setup(packet, .172, 5, 1, 4).stack
    beam = Beam.grazing(1.6, "s")
    s, p = beam.polarization, np.cross(beam.k_in, beam.polarization)
    fields = np.array([s, p, (s+1j*p)/np.sqrt(2), (s-1j*p)/np.sqrt(2), .6*s+.8j*p])
    rho = fields[:, :, None]*fields[:, None, :].conj()
    rho = np.concatenate([rho, (.31*rho[2]+.69*rho[4])[None]])

    arrays, records = {}, {}
    for row in json.loads(archive.read_text()):
        hkl, pitch = np.asarray(row["hkl"]), row["detector_pitch_mm"]
        name = "crop-"+"".join(map(str, hkl))+"-"+str(round(pitch*1000))
        q = np.linalg.norm(2*np.pi*hkl @ np.linalg.inv(crystal.cell_A))
        target = 2*np.arcsin(q*wavelength_A(energy)/(4*np.pi))-np.deg2rad(1.6)
        panel = DetectorPanel((1, 5), [145., 0., 145*np.tan(target)], (pitch, pitch),
                              u_hat=(0, 1, 0), v_hat=(0, 0, 1))
        geometry = panel.geometry(beam, [energy])
        rays = geometry.k_out_unit.values.reshape(-1, 3)
        omega = geometry.solid_angle_sr.values.ravel()
        grid = row["convergence"][-1]
        spin = 2*np.pi*(np.arange(grid["nodes"])+grid["shift"])/grid["nodes"]
        rule = OOPRule.finite(row["poles"], spin, crystal_datum=(0., 0., 1.))

        def donor(e):
            grain, contrast, q0, elastic = tensor_setup(packet, crystal, e)
            return ScatteringRegion.from_crystal(
                "P3HT", grain, contrast, domain=domain, origin_A=(0, 0, -500.),
                elastic_terms=elastic, elastic_reference_Ainv=q0, uniform_cell=motif_cell(grain),
            )

        request = LayeredPowder(stack, row["energies_eV"], beam, rays, donor,
                                analyzer_basis=[0., 1., .21], backend=backend)
        recipes, diagnostics = {}, {}
        for recipe in ("oop_nested", "oop_blocked"):
            measured = request.run(rule, row["masses"], coherency=rho, recipe=recipe)
            if measured.diagnostics["executed"] != recipe:
                raise RuntimeError(f"{name} requested {recipe} and executed {measured.diagnostics['executed']}")
            area = np.einsum("dtrai,r->dtai", measured.power, omega)
            readout = np.einsum("dtai,a->dti", area, [.84, .69])*.93
            recipes[recipe] = dict(power=finite(measured.power), area=finite(area), readout=finite(readout))
            diagnostics[recipe] = measured.diagnostics
        arrays[name] = recipes
        records[name] = diagnostics
    return arrays, records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packet", type=Path)
    ap.add_argument("crops", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--wheel-sha256", required=True)
    args = ap.parse_args()
    et, et_trace = et_checks(args.packet, args.backend)
    crops, crop_trace = crop_checks(args.packet, args.crops, args.backend)
    evidence = dict(backend=args.backend, commit=args.commit, wheel_sha256=args.wheel_sha256, arrays=et | crops)
    args.output.write_text(json.dumps(evidence, allow_nan=False)+"\n")
    args.output.with_suffix(".trace.json").write_text(json.dumps(et_trace | crop_trace, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
