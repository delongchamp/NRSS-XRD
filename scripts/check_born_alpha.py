"""Run Alpha 2.1 resource preflight and installed-profile readback on Glados."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def measurements():
    from NRSS_XRD._born_dispatch import host_remaining

    record = dict(
        affinity=sorted(os.sched_getaffinity(0)),
        cgroup=Path("/proc/self/cgroup").read_text().strip(),
        memory_map=Path("/sys/fs/cgroup/cgroup.controllers").is_file(),
        os_mem_available=next(s for s in Path("/proc/meminfo").read_text().splitlines()
                              if s.startswith("MemAvailable:")),
        cgroup_mounts=[s for s in Path("/proc/self/mountinfo").read_text().splitlines()
                       if " - cgroup" in s],
    )
    try:
        record["admissible_host_bytes"] = host_remaining()
    except (OSError, ValueError) as error:
        record["failure"] = str(error)
    return record


def readback(backend):
    import NRSS_XRD as x
    import numpy as np

    from NRSS_XRD._born_policy import digest, private_path, read_private
    from NRSS_XRD.backends import resolve_backend

    medium = resolve_backend(backend)
    path = private_path(sys.prefix)
    profile = read_private(sys.prefix, Path(x.__file__).parent, x.__version__)
    disabled = os.environ.get("NRSS_XRD_BORN_AUTO") == "0"
    expected = "disabled" if disabled else ("unqualified" if profile is not None else "inactive")
    cell, positions = np.diag([8., 5., 7.]), [[0., 0., 0.]]
    q = [[0., 0., 0.], [-.4, .13, .29], [.7, -.28, -.01]]
    targets = ORACLES.targets()
    evidence = {}
    for key, model in (("CGAU", "gaussian"), ("CEXP", "exponential")):
        residuals = {}
        for width_index, widths in enumerate(targets["widths_A"]):
            domain = x.CoherenceDomain(np.asarray(widths)*.1, envelope=model)
            for method in ("auto", f"{model}_pair", f"{model}_fast"):
                exact = np.asarray(targets[key][width_index])[np.asarray([0, 2, 3])]
                result = domain.born(cell, positions, q, [1.], reference="uniform",
                                     backend=backend, method=method)
                assert isinstance(result.per_cell, medium.xp.ndarray)
                assert result.per_cell.dtype == np.complex128
                medium.synchronize()
                observed = medium.to_host(result.per_cell)[:, 0, 0]
                np.testing.assert_allclose(observed, exact, rtol=1e-10, atol=1e-11)
                residuals[str(width_index) + "/" + method] = float(max(abs(observed-exact)))
        dark = x.CoherenceDomain((.29, .36, .41), envelope=model)
        states = [[0, 1, 0], [1, 0, 0], [.8j, .6, 0]]
        common = dict(k_in=[0, 0, 1], k_out=np.tile([.6, 0, .8], (len(q), 1)),
                      fields=states, reference="uniform", backend=backend)
        default = dark.born_power(cell, positions, q, [np.eye(3)], **common)
        explicit = dark.born_power(cell, positions, q, [np.eye(3)], method=f"{model}_pair", **common)
        zero = dark.born_power(cell, positions, q, [np.zeros((3, 3))], **common)
        assert isinstance(default[0], medium.xp.ndarray)
        np.testing.assert_array_equal(medium.to_host(default[0]), medium.to_host(explicit[0]))
        np.testing.assert_array_equal(medium.to_host(zero[0]), np.zeros((len(q), 2, 3)))
        assert default[3]["born_policy"]["reason"] == (
            expected if backend == "cupy" or key == "CGAU" else "explicit-or-ineligible")
        assert default[3]["executed"] == f"{model}_pair"
        evidence[key] = dict(residuals=residuals, default=default[3]["born_policy"],
                             forced=explicit[3]["born_policy"], dark_abs_e2=0.0)
    if backend == "cupy":
        pool = medium.xp.cuda.MemoryPool()
        with medium.context():
            pool.set_limit(size=1)
            with medium.xp.cuda.using_allocator(pool.malloc):
                try:
                    dark.born(cell, positions, q, [1.], reference="uniform", backend=backend,
                              method="exponential_fast")
                except medium.xp.cuda.memory.OutOfMemoryError as error:
                    evidence["isolated_pool_failure"] = str(error)
                else:
                    raise AssertionError("the constrained pool should raise an allocation error")
        medium.synchronize()
    return dict(interpreter=sys.executable, origin=x.__file__, version=x.__version__,
                path=str(path), profile=digest(profile) if profile is not None else None,
                active=[] if profile is None else [entry["key"] for entry in profile["entries"]],
                disabled=disabled, calls=evidence)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=["preflight", "readback"])
    args.add_argument("--packet", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--build", type=Path, required=True)
    args.add_argument("--disabled", action="store_true")
    args = args.parse_args()
    core = json.loads((args.out / "core.json").read_bytes())
    candidate = json.loads((args.out / "candidate.json").read_bytes())
    for backend in core["born"]:
        python = args.build / ("venv-" + backend) / "bin/python"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NRSS", "PYTHON", "PYTEST", "XRD_"))}
        env["CUDA_VISIBLE_DEVICES"] = core["gpu"] if backend == "cupy" else ""
        if args.disabled:
            env["NRSS_XRD_BORN_AUTO"] = "0"
        command = [str(python), "-IB", str(Path(__file__).resolve()), "_worker", args.action,
                   str(args.packet.resolve()), backend]
        result = subprocess.run(command, env=env, cwd=args.build, check=True, capture_output=True,
                                text=True, timeout=90)
        row = json.loads(result.stdout)
        assert row["version"] == candidate["version"] and row["interpreter"] == str(python)
        assert Path(row["origin"]).is_relative_to(python.parent.parent)
        if args.action == "readback":
            print(json.dumps(row), flush=True)
            continue
        failure = row["capacity"].get("failure")
        if not failure:
            # A successful preflight has no authority to publish a recipe.
            print(json.dumps(dict(stage="preflight", backend=backend, worker=row)), flush=True)
            continue
        sys.path.insert(0, str(args.packet.resolve() / "tools"))
        from qualify import ARM, save

        for key in ARM:
            if key.split("-")[0] != backend:
                continue
            reason = "host capacity telemetry unavailable: " + failure
            summary = dict(key=key, wheel=candidate["wheel_sha256"], stop="resource", reason=reason)
            request = json.loads((args.packet / "plans/born.json").read_bytes())[key]
            save(args.out, key, summary, dict(worker=row, failed_stage="before allocation",
                                              first_failure=reason, request=request, journal=[]))
            print(key, reason, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        import NRSS_XRD as x

        _, _, action, packet, backend = sys.argv
        if action == "preflight":
            row = dict(interpreter=sys.executable, origin=x.__file__, version=x.__version__,
                       gpu=os.environ["CUDA_VISIBLE_DEVICES"], capacity=measurements())
        else:
            sys.path.insert(0, str(Path(packet) / "tools"))
            import oracles as ORACLES
            row = readback(backend)
        print(json.dumps(row, allow_nan=False))
    else:
        main()
