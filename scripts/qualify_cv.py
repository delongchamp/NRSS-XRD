"""Freeze and replay local convergence qualification on an installed build."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq

import NRSS_XRD
from NRSS_XRD import Crystal, FiniteDomain, LayeredScattering, ScatteringRegion
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD.qualification import package_code_digest, stable_digest
from NRSS_XRD.qualified_recipes import publish_qualified_recipe

ROLES = ("primary", "held_out", "sentinel")
ARMS = ("incident_reuse", "compact")
WORKSPACE = 256 * 2**20


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def array_digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def host_peak_rss():
    """Measure the worker image independently of the exec caller's RSS."""
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def trial_order(seed, role):
    order = ["AB"] * 8 + ["BA"] * 8
    random.Random(seed + 961 * ROLES.index(role)).shuffle(order)
    return order


class Campaign:
    """Construct all exact measurements from an immutable build and scientific input."""

    def __init__(self, args):
        self.args = args
        self.job = args.job.resolve()
        packet = args.packet.resolve()
        self.out = args.out.resolve()
        self.plan_path = args.plan.resolve()
        if not Path(NRSS_XRD.__file__).resolve().is_relative_to(self.job / "installed"):
            raise ValueError("qualification requires this job's installed wheel")
        if self.plan_path != self.job / "plans" / f"{args.backend}.json":
            raise ValueError("qualification plan must use the current job namespace")
        if args.registry_root.resolve() != self.job / "qualified" / args.backend:
            raise ValueError("registry must be scoped to this build job and backend")
        if not self.out.is_relative_to(self.job):
            raise ValueError("output must use the current job namespace")
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=packet, check=True)
        sys.path[:0] = [str(packet / "policy"), str(packet / "panels/tools"), str(packet / "controls/fixture")]
        import decision as policy
        from motif_lookup import ROOT, fixture
        from race_repeats import setup
        import split as control

        self.policy, self.control = policy, control
        self.design = json.loads((packet / "plan/campaign.json").read_text())
        self.seeds = self.design["qualification"]["session_order_seeds"]
        if len(self.seeds) != 2 or len(set(self.seeds)) != 2:
            raise ValueError("two independent session seeds required")
        self.backend = NRSS_XRD.get_backend_info(args.backend)
        exact_source = (self.job / "receipts/source.txt").read_text().splitlines()
        revision = (self.job / "revision").read_text().strip()
        if len(revision) != 40 or revision == self.design["source"]["commit"]:
            raise ValueError("qualification requires a distinct committed candidate")
        expected_distributions = (self.job / "receipts/distributions.sha256").read_text()
        artifacts = sorted(p for p in (self.job / "dist").iterdir() if p.suffix in (".whl", ".gz"))
        distributions = {p.name: sha(p) for p in artifacts}
        if sorted(expected_distributions.splitlines()) != sorted(f"{v}  dist/{k}" for k, v in distributions.items()):
            raise ValueError("distribution digests do not match")
        installed = self.job / "installed"
        imported = {p.relative_to(installed).as_posix(): sha(p) for p in sorted((installed / "NRSS_XRD").rglob("*"))
                    if p.is_file() and "__pycache__" not in p.parts}
        wheel, = (p for p in artifacts if p.suffix == ".whl")
        with ZipFile(wheel) as archive:
            archived = {member: sha256(archive.read(member)).hexdigest() for member in archive.namelist()
                        if member.startswith("NRSS_XRD/") and not member.endswith("/")}
        if imported != archived:
            raise ValueError("installed resources differ from the frozen wheel")
        hardware = dict(backend=self.backend, python=sys.version, platform=platform.platform(), host=platform.node(),
                        cores=sorted(os.sched_getaffinity(0)), blas=np.show_config(mode="dicts"),
                        threads={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                        versions={k: version(k) for k in ("numpy","scipy","xarray")})
        if args.backend == "cupy":
            import cupy as cp

            pci = cp.cuda.Device(0).pci_bus_id
            if cp.cuda.runtime.getDeviceCount() != 1 or int(cp.arange(7).sum().get()) != 21:
                raise ValueError("expected an isolated real CUDA device")
            hardware.update(pci=pci, visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                            uuid=subprocess.check_output(["nvidia-smi", "--id", pci, "--query-gpu=uuid",
                                                          "--format=csv,noheader"], text=True).strip(),
                            compute_capability=cp.cuda.Device(0).compute_capability,
                            stream="single synchronized current stream")
        optics, main, _, _ = setup()
        h_optics, other = fixture(True)
        h_cell = Crystal.from_cif(ROOT / "reference/mcneill/P3HT_Kayunkid.cif", x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
        points = Crystal([[0., 0., 0.], [1e-4, 0., 0.], [2.3e-4, 0., 0.]])
        self.items = {
            "primary": (optics, main.crystal, main.motif_contrast, main.domain.repeat_vectors_A,
                        [1.7,-.3,0.], [.13,-.28,-500.], 33, 512391),
            "held_out": (h_optics, other.crystal, other.motif_contrast, h_cell.cell_A,
                         [-.9,.5,0.], [-3.1,1.2,-540.], 31, 219437),
            "sentinel": ((control.stack, control.E, control.beam.k_in), points, np.array([1,-2,1]) * (1+1j),
                         control.A, [1.7,-.3,0.], [.06,-.12,-13.9], 19, 987593),
        }
        self.scopes, inputs = {}, {}
        for case in ROLES:
            plan, region = self.solver(case, "direct")
            self.scopes[case] = plan.jones_recipe_scope(region, return_paths=True)
            inputs[case] = dict(rays=plan.k_out.tolist(), q_Ainv=plan.q_lab_Ainv.tolist(),
                                live=plan.valid.tolist(), sites=region.site_count, scope=self.scopes[case],
                                energy_eV=plan.energy_eV, tensor=array_digest(region._contrast),
                                region_origin_A=region.origin_A.tolist(), repeats=region.domain.repeats.tolist(),
                                lattice=region.domain.repeat_vectors_A.tolist(), domain_origin_A=region.domain.origin_A.tolist())
        provenance = dict(revision=revision, source=exact_source, distributions=distributions,
                          imported=stable_digest(imported), implementation=package_code_digest(),
                          harness=sha(Path(__file__)), packet_manifest=sha(packet / "SHA256SUMS"),
                          gates=sha(packet / "policy/gates.json"), fixtures=sha(packet / "plan/campaign.json"))
        caps = {"host_rss": 2 * 2**30}
        if args.backend == "cupy":
            caps.update(dict.fromkeys(("cuda_live", "cuda_reserved", "cuda_total"), 8 * 2**30))
        self.definition = dict(policy=stable_digest(policy.RULES), runtime=stable_digest(hardware),
                               build=stable_digest(provenance), workload=stable_digest(inputs), backend=args.backend,
                               precision="complex128", boundary="prepared path Jones synchronized to host",
                               observable="path and summed Jones, projected pure and mixed power",
                               baseline=ARMS[0], candidate=ARMS[1], cases=dict(zip(ROLES, ROLES, strict=True)),
                               memory_cap=caps, contract="exact", harmonic=False, explicit_sampling=False,
                               angular_mode="population", power_tolerance=1e-9)
        self.manifest = dict(format="nrss-xrd-convergence-plan-1", build=provenance, hardware=hardware,
                             inputs=inputs, qualification=self.definition, seeds=self.seeds, workspace=WORKSPACE,
                             planned_scopes={"E": "frozen exact Jones point scope with fresh controls",
                                             "S": "development evidence only, resolved all-ray audit included",
                                             "H": "development evidence only, finite sequence comparisons",
                                             "P": "development evidence only, full aperture comparisons",
                                             "T": "verified cuts only"})
        # Normalize the representation before comparing serialized manifests.
        self.manifest = json.loads(json.dumps(self.manifest, allow_nan=False))

    def solver(self, case, recipe, *, backend=None, registry=None, reverse=False):
        media, crystal, response, vectors, offset, origin, count, seed = self.items[case]
        rng = np.random.default_rng(seed)
        uv = rng.uniform([-.181,.0045],[.213,.111],(count,2))
        uv[:3] = [[0.,.0084],[.037,.0096],[0.,.0122]]
        if case != "sentinel":
            z = .0121
            _, energy, kin = media
            scale = 2*np.pi/wavelength_A(energy)
            def phase(u):
                planar = np.array([np.sqrt(1-u*u-z*z),u]) - kin[:2]
                return scale * (planar @ vectors[:2,0]) + 2*np.pi/24
            uv[3] = [brentq(phase, -.46, 0.), z]
        rays = np.column_stack((np.sqrt(1 - (uv**2).sum(axis=1)), uv))
        if reverse:
            rays = rays[::-1]
        domain = FiniteDomain((24,1,1),vectors,origin_A=offset)
        region = ScatteringRegion.from_crystal("P3HT",crystal,response,domain=domain,origin_A=origin)
        return LayeredScattering(*media,rays,backend=backend or self.args.backend,recipe=recipe,
                                 trial_workspace_bytes=WORKSPACE,recipe_registry=registry), region

    def oracle(self, case):
        p, region = self.solver(case, "direct", backend="numpy")
        if case == "sentinel":
            # Independent 80-bit complex exponentials on all uncentered physical positions.
            if np.finfo(np.longdouble).nmant <= 52:
                raise ArithmeticError("sentinel evaluation requires extended precision")
            v = region.domain.repeat_vectors_A[:,0].astype(np.longdouble)
            if v[2] != 0 or np.any(region._offsets[:,2] != 0):
                raise ArithmeticError("lateral sentinel requires equal depths")
            origin = region.origin_A.astype(np.longdouble) + region.domain.origin_A.astype(np.longdouble)
            xyz = origin + np.arange(24,dtype=np.longdouble)[:,None,None]*v + region._offsets.astype(np.longdouble)
            q = p.q_lab_Ainv[:,:2].astype(np.longdouble)
            phase = np.exp(-1j * (q @ xyz.reshape(-1,3)[:,:2].T))
            form = (phase @ np.tile(np.array([1,-2,1],dtype=np.clongdouble)*(1+1j),24)).astype(complex)
            unit = ScatteringRegion(region.layer, [[0,0,region.origin_A[2]]], [1.])
            return p, p.jones(unit,return_paths=True) * form[:,None,None,None,None]
        xyz, factors, occupancy = region.materialize()
        expanded = ScatteringRegion(region.layer,xyz,factors,occupancy=occupancy)
        chunks = [LayeredScattering(p.stack,p.energy_eV,p.k_in,k).jones(expanded,return_paths=True)
                  for k in np.array_split(p.k_out, 5)]
        return p, np.concatenate(chunks)

    @staticmethod
    def observe(p, region, expected):
        b = p.backend
        with b.context():
            events = (b.xp.cuda.Event(), b.xp.cuda.Event()) if b.device is not None else None
            b.synchronize()
            start = perf_counter_ns()
            if events:
                events[0].record()
            z = p.jones(region, return_paths=True)
            if events:
                events[1].record()
            y = b.to_host(z)
            b.synchronize()
            wall = 1e-6 * (perf_counter_ns() - start)
            event = float(b.xp.cuda.get_elapsed_time(*events)) if events else None
        if (p.last_recipe != expected or y.shape != (len(p.valid),2,2,2,2)
                or not np.isfinite(y[p.valid]).all() or not np.isnan(y[~p.valid]).all()):
            raise ValueError("actual recipe, live paths or invalid mask mismatch")
        return y, (wall,event), p.last_stable_regions

    def session(self, index):
        seed = self.seeds[index]
        raw = dict(index=index, seed=seed, plan=stable_digest(self.manifest), cases={})
        for case in ROLES:
            _, oracle = self.oracle(case)
            control = [self.solver(case, method) for method in ARMS]
            warm = [[self.observe(*solver, method)[1] for method, solver in zip(ARMS, control, strict=True)]
                    for _ in range(3)]
            rows, outputs = [], []
            for i, order in enumerate(trial_order(seed,case)):
                observed = {}
                for letter in order:
                    arm = "AB".index(letter)
                    observed[letter] = self.observe(*control[arm], ARMS[arm])
                outputs.append([observed[k][0] for k in "AB"])
                rows.append(dict(id=f"{index}/{case}/{i}",order=order,observed=list(ARMS),
                                 wall_ms=[observed[k][1][0] for k in "AB"],
                                 event_ms=[observed[k][1][1] for k in "AB"],synchronized=True,
                                 centered_regions=[observed[k][2] for k in "AB"]))
            data = self.out / f"exact-{index}-{case}.npz"
            with data.open("xb") as f:
                np.savez_compressed(f, paths=np.asarray(outputs), oracle=oracle)
            raw["cases"][case] = dict(pairs=rows, warm=warm, arrays=data.name, bytes=sha(data))
        save(self.out / f"session-{index}.json", raw)

    def memory(self, role, index, registry=None, *, report=False):
        recipe = ARMS[index] if registry is None else "auto"
        b, region = self.solver(role, recipe, registry=registry)
        medium = b.backend
        data = {}
        if medium.device is not None:
            pool = medium.xp.get_default_memory_pool()
            start_free = medium.xp.cuda.runtime.memGetInfo()[0]
            for _ in range(3):
                self.observe(b,region,ARMS[index])
            data.update(cuda_reserved_at_end=pool.total_bytes(),cuda_live_at_end=pool.used_bytes(),
                        cuda_device_delta_at_end=start_free-medium.xp.cuda.runtime.memGetInfo()[0],
                        missing_peak="unobserved transient and non-pool allocations")
        else:
            for _ in range(3):
                self.observe(b,region,ARMS[index])
        data["host_rss"] = host_peak_rss()
        if report:
            print(json.dumps(data, allow_nan=False))
        else:
            save(self.out / f"memory-{role}-{index}.json", data)

    def replay(self, registry, index):
        p, target = self.oracle("primary")
        solver, region = self.solver("primary", "auto", registry=registry)
        x, elapsed, _ = self.observe(solver, region, ARMS[1])
        metrics, where = errors(p,x,target)
        excluded, region = self.solver("primary", "auto", registry=registry, reverse=True)
        self.observe(excluded, region, "direct")
        explicit, region = self.solver("primary","direct")
        self.observe(explicit, region,"direct")
        if any(metrics[k] > v for k,v in self.policy.RULES["ceilings"]["exact"].items()):
            raise ValueError("replayed power differs from independent paths")
        baseline, region = self.solver("primary", ARMS[0])
        for _ in range(3):
            self.observe(baseline, region, ARMS[0])
            self.observe(solver, region, ARMS[1])
        rows = []
        for order in trial_order(self.seeds[index], "primary"):
            seen = {}
            for letter in order:
                plan = baseline if letter == "A" else solver
                expected = ARMS["AB".index(letter)]
                result, ms, _ = self.observe(plan, region, expected)
                checks, _ = errors(p,result,target)
                if any(checks[k]>limit for k,limit in self.policy.RULES["ceilings"]["exact"].items()):
                    raise ValueError("staged timed public replay missed exact thresholds")
                seen[letter] = ms
            rows.append(dict(order=order, wall_ms=[seen[k][0] for k in "AB"],
                             event_ms=[seen[k][1] for k in "AB"]))
        mid, low = self.policy.stats([r["wall_ms"][0] / r["wall_ms"][1] for r in rows])
        limits = self.policy.RULES
        if mid < limits["primary_median_min"] or low <= limits["primary_lower_strict"]:
            raise ValueError("public automatic replay lost the required speed margin")
        memory = json.loads(self.worker("--replay-memory",str(registry)))
        incumbent = json.loads(self.worker("--replay-incumbent-memory"))
        for name, cap in self.definition["memory_cap"].items():
            if (name not in memory or memory[name] > cap
                    or memory[name] > limits["peak_byte_ratio_max"] * incumbent[name]):
                raise ValueError(f"public automatic replay lacks comparable {name}: "
                                 f"{memory.get(name)} candidate vs {incumbent.get(name)} incumbent")
        print(json.dumps(dict(observed_recipe=solver.last_recipe, errors=metrics, worst=where, wall_ms=elapsed[0],
                              median=mid,lower=low,peak=memory,incumbent_peak=incumbent,pairs=rows,
                              exclusions="ordered rays and explicit direct"),allow_nan=False))

    def worker(self, *extra):
        args = self.args
        launch = [sys.executable, __file__, "--job", str(args.job), "--backend", args.backend,
                  "--packet", str(args.packet), "--out", str(args.out), "--plan", str(args.plan),
                  "--registry-root", str(args.registry_root), *extra]
        completed = subprocess.run(launch, capture_output=True, text=True, timeout=900)
        if completed.returncode:
            raise ValueError(completed.stderr.strip() or f"qualification worker exited {completed.returncode}")
        return completed.stdout

    def decide(self, session_seals, memory_seals):
        record = {**self.definition, "plan":stable_digest(self.definition), "executed_backend":self.args.backend,
                  "sessions":[]}
        signed, stats = {}, {}
        for index, seed in enumerate(self.seeds):
            f = self.out / f"session-{index}.json"
            if sha(f) != session_seals[index]:
                raise ValueError("session rows changed after observation")
            raw = json.loads(f.read_text())
            if raw["plan"] != stable_digest(self.manifest) or raw["seed"] != seed or raw["index"] != index:
                raise ValueError("stale or wrong execution manifest")
            session = {"id":str(index),"cases":{}}
            for case in ROLES:
                row = raw["cases"][case]
                pairs = row["pairs"]
                if ([pair["order"] for pair in pairs] != trial_order(seed, case)
                        or [pair["id"] for pair in pairs] != [f"{index}/{case}/{i}" for i in range(16)]
                        or row["arrays"] != f"exact-{index}-{case}.npz"
                        or len(row["warm"]) != 3 or any(len(w) != 2 or any(not t[0] > 0 for t in w) for w in row["warm"])):
                    raise ValueError("unbalanced, incomplete or duplicate timing measurements")
                array = self.out / row["arrays"]
                if sha(array) != row["bytes"]:
                    raise ValueError("measured arrays changed after observation")
                plan, source = self.oracle(case)
                with np.load(array, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["oracle"], source)
                    samples = data["paths"]
                    if samples.shape != (16,2,*source.shape):
                        raise ValueError("incomplete measured paths")
                    measured, locations = {}, {}
                    for observed in samples.reshape(-1,*source.shape):
                        metric, details = errors(plan,observed,source)
                        for k,v in metric.items():
                            if v > measured.get(k, -1):
                                measured[k], locations[k] = v, details[k]
                mem = []
                for a in range(2):
                    f = self.out / f"memory-{case}-{a}.json"
                    if sha(f) != memory_seals[(case,a)]:
                        raise ValueError("memory replay changed after observation")
                    mem.append(json.loads(f.read_text()))
                peaks = {k:[m[k] for m in mem] for k in self.definition["memory_cap"] if all(k in m for m in mem)}
                session["cases"][case] = dict(warmups=[3,3], skips=[], failures=[], fallbacks=[],
                                               peaks=peaks, pairs=pairs, errors=measured)
                signed[f"{index}/{case}"] = locations
                ratios = [p["wall_ms"][0]/p["wall_ms"][1] for p in pairs]
                mid, low = self.policy.stats(ratios)
                stats[f"{index}/{case}"] = dict(median=mid, lower=low,
                    median_wall_ms=[median(p["wall_ms"][j] for p in pairs) for j in range(2)],
                    p95_wall_ms=[float(np.percentile([p["wall_ms"][j] for p in pairs],95)) for j in range(2)],
                    memory=mem, errors=measured)
            record["sessions"].append(session)
        return record, dict(timing=stats, signed_errors=signed)


def errors(p, candidate, oracle):
    if candidate.shape != oracle.shape or not np.isfinite(candidate).all():
        raise ValueError("invalid live path measurement")
    candidate_j = candidate.sum(axis=(-1,-2))
    oracle_j = oracle.sum(axis=(-1,-2))
    metrics, details = {}, {}

    def measure(key, delta, scale, *, where=True):
        scale = np.broadcast_to(scale, delta.shape)
        error = np.where(where, abs(delta)/np.where(scale>0, scale, 1.), 0.)
        if np.any(np.asarray(where) & (scale == 0) & (delta != 0)):
            raise ValueError("nonzero residual in an identically zero channel")
        i = np.unravel_index(error.argmax(),error.shape)
        if error[i] >= metrics.get(key,-1):
            metrics[key] = float(error[i])
            details[key] = dict(index=list(map(int,i)), real=float(delta[i].real), imaginary=float(delta[i].imag),
                                scale=float(scale[i]))

    for a,b in ((candidate,oracle),(candidate_j,oracle_j)):
        measure("amplitude_scaled", a-b, abs(b).max(axis=0))
    s, pol = p.incoming_basis
    ell = .6*s + .8j*pol
    coherency = .73*np.outer(s,s) + .27*np.outer(ell,ell.conj())
    for field in (dict(fields=[s,pol,ell]),dict(coherency=coherency)):
        a = p.intensity(candidate_j,analyzer_basis=[0,1,.23],**field)
        b = p.intensity(oracle_j,analyzer_basis=[0,1,.23],**field)
        delta = a-b
        peak = abs(b).max(axis=0)
        weak = abs(b) <= 1e-7*peak
        measure("power_peak", delta, peak)
        measure("weak_scaled", delta, peak, where=weak)
        measure("weak_absolute_e2", delta, 1., where=weak)
        measure("resolved_relative", delta, abs(b), where=~weak)
        for subset in (slice(None),slice(0,9,2)):
            measure("integrated_relative", delta[subset].sum(axis=0),abs(b[subset].sum(axis=0)))
    return metrics, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("job","packet","plan","out","registry-root"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--backend", choices=("numpy","cupy"), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--auto-promote", action="store_true")
    modes.add_argument("--session", type=int)
    modes.add_argument("--memory", nargs=2)
    modes.add_argument("--replay", nargs=2)
    modes.add_argument("--replay-memory", type=Path)
    modes.add_argument("--replay-incumbent-memory", action="store_true")
    args = parser.parse_args()
    campaign = Campaign(args)
    if args.freeze:
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        save(args.plan,campaign.manifest)
        args.plan.chmod(0o444)
        print(args.plan,sha(args.plan))
        return
    if json.loads(args.plan.read_text()) != campaign.manifest:
        raise ValueError("missing or changed frozen candidate, plan, fixtures or runtime")
    if args.session is not None:
        campaign.session(args.session)
        return
    if args.memory is not None:
        campaign.memory(args.memory[0],int(args.memory[1]))
        return
    if args.replay_memory is not None:
        campaign.memory("primary", 1, args.replay_memory, report=True)
        return
    if args.replay_incumbent_memory:
        campaign.memory("primary", 0, report=True)
        return
    if args.replay is not None:
        campaign.replay(Path(args.replay[0]), int(args.replay[1]))
        return

    raw, memory = {}, {}
    for i in range(2):
        campaign.worker("--session",str(i))
        raw[i] = sha(args.out / f"session-{i}.json")
        print(f"verified session {i} output written",flush=True)
    for case in ROLES:
        for i in range(2):
            campaign.worker("--memory",case,str(i))
            memory[case,i] = sha(args.out / f"memory-{case}-{i}.json")
    record, audit = campaign.decide(raw,memory)
    gate = campaign.policy.decide(campaign.definition,record)
    audit["numerical_gate"] = gate
    audit["scopes"] = {k:dict(decision="retain",reason=reason) for k,reason in
        {"S":"no frozen production scope with independent optical checks and matched proofs",
         "H":"development edit replays only",
         "P":"full-panel point measures do not establish independent paired timing or peaks",
         "T":"no verified full-panel continuous race"}.items()}
    decision = dict(decision="retain", reason=gate.get("reason","dry run"))
    audit["local_activations"] = 0
    if gate["decision"] == "numeric_pass" and args.auto_promote:
        active = args.registry_root / "active.json"
        replays = iter(range(2))
        def verify(staged):
            return json.loads(campaign.worker("--replay",str(staged),str(next(replays))))
        certificate = dict(verified_gates="passed",plan_digest=sha(args.plan),
                           evidence_digest=stable_digest(dict(sessions=raw,rows=record)))
        try:
            used = publish_qualified_recipe(active, scope=campaign.scopes["primary"], recipe=ARMS[1],
                                             certificate=certificate, verify=verify)
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            decision["reason"] = f"automatic replay or publication failed: {error}"
        else:
            decision = dict(decision="promote", active=str(active), scope=campaign.scopes["primary"], **used)
            audit["local_activations"] = 1
    audit["scopes"]["E"] = decision
    save(args.out / "exact-decision.json",audit)
    save(args.out / "recomputed-rows.json",record)
    print(json.dumps(audit["scopes"],indent=2))


if __name__ == "__main__":
    main()
