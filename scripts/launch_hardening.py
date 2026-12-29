"""Inspect or run each isolated Glados qualification shard for one installed wheel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(path, mode):
    entry = json.loads(path.read_bytes())
    command = [entry["interpreter"], "-B", "-m", "NRSS_XRD.qualification_runner",
               "status" if mode == "inspect" else mode, str(path)]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    identity = entry["environment_identity"]
    environment.update(identity["environment"], PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    command = ["taskset", "-c", ",".join(map(str, identity["affinity"])), *command]
    if mode == "inspect":
        return dict(backend=identity["backend"], physical_device=identity.get("pci"), command=command,
                    registries=sorted({str(path.parent/item["registry"]) for item in entry["activations"]}))
    with (path.parent/f"launcher-{mode}.log").open("a") as log:
        completed = subprocess.run(command, env=environment, cwd=path.parent, stdout=log, stderr=subprocess.STDOUT)
    return completed.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("index", "inspect", "resume", "audit", "undo"))
    parser.add_argument("index", type=Path)
    parser.add_argument("manifest", nargs="*", type=Path)
    args = parser.parse_args()
    if args.mode == "index":
        paths = [p.resolve(strict=True) for p in args.manifest]
        if not paths or len(set(paths)) != len(paths):
            parser.error("supply every distinct frozen shard")
        entries = [json.loads(p.read_bytes()) for p in paths]
        devices = [item["environment_identity"].get("pci") for item in entries]
        visible = [device for device in devices if device is not None]
        if len(set(visible)) != len(visible):
            parser.error("use one shard per physical CUDA device")
        groups = {tuple(item[k] for k in ("revision", "tree", "wheel_sha256", "implementation")) for item in entries}
        if len(groups) != 1:
            parser.error("qualification shards must use one unchanged build")
        physical = {}
        for entry in entries:
            for point in entry["workflows"].values():
                if "physical_descriptor" not in point:
                    continue
                key = point["family"]
                seen = physical.setdefault(key, point["physical_inputs_sha256"])
                if point["physical_inputs_sha256"] != seen:
                    parser.error(f"{key} CPU and CUDA shards must resolve the same physical inputs")
        revision, tree, wheel, implementation = groups.pop()
        index = dict(revision=revision, tree=tree, wheel_sha256=wheel, implementation=implementation,
                     manifests=[dict(path=str(p), sha256=sha(p)) for p in paths])
        with args.index.open("x") as stream:
            json.dump(index, stream, indent=2)
            stream.write("\n")
        return 0
    index = json.loads(args.index.read_bytes())
    paths = [Path(row["path"]) for row in index["manifests"]]
    if any(sha(p) != row["sha256"] for p, row in zip(paths, index["manifests"], strict=True)):
        raise ValueError("one campaign shard changed after indexing")
    with ThreadPoolExecutor(max_workers=len(paths)) as pool:
        results = list(pool.map(lambda path: run(path, args.mode), paths))
    print(json.dumps(dict(zip(map(str, paths), results, strict=True)), indent=2))
    return 0 if args.mode == "inspect" or not any(results) else 1


if __name__ == "__main__":
    sys.exit(main())
