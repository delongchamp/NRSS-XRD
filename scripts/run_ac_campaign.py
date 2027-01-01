"""Freeze, resume and audit the private corrected-cell campaign."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from launch_hardening import sha
from sp2_science import verify_science


SCRIPTS = Path(__file__).resolve().parent


def configure(config):
    mandatory = Path(config["mandatory"])
    pinned = json.loads(mandatory.read_bytes())
    science = Path(config["release_science"])
    accepted = json.loads(science.read_bytes())
    if accepted["scientific_acceptance"] != "passed" or accepted["wheel_sha256"] != sha(Path(config["wheel"])):
        raise ValueError("install and verify the exact candidate before freezing timing")
    if "sp2" in config:
        revision = subprocess.check_output(["git", "-C", config["source"], "rev-parse", "HEAD"], text=True).strip()
        verify_science(science, Path(config["sp2"]), revision, accepted["wheel_sha256"])
    primary = {}
    guard = {}
    for shard in config["shards"]:
        for path in shard["contenders"]:
            nominee = json.loads(Path(path).read_bytes())
            name = nominee["nominee"]
            if "compact_guard_for" in nominee:
                parent = nominee["compact_guard_for"]
                if parent in guard:
                    raise ValueError("duplicate compact comparison")
                guard[parent] = shard["manifest"]
            else:
                if name in primary or name in pinned and pinned[name]["backend"] != shard["backend"]:
                    raise ValueError("duplicate contender or changed backend")
                primary[name] = shard["manifest"]
    missing = pinned.keys()-primary.keys()
    expected = {key: primary.get(key) for key, row in pinned.items() if row["compact_guard"]}
    if missing or guard != expected:
        raise ValueError("freeze all pinned contests plus their four local compact comparisons")
    devices = [s["device"] for s in config["shards"] if s["backend"] == "cupy"]
    cores = [s["cpu"] for s in config["shards"]]
    if len(set(devices)) != len(devices) or len(set(cores)) != len(cores):
        raise ValueError("isolate each measured GPU and CPU core")
    return mandatory


def shard_command(shard):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    if shard["backend"] == "cupy":
        env.update(CUDA_VISIBLE_DEVICES=shard["device"], CUPY_CACHE_DIR=shard["cupy_cache"])
    return ["taskset", "-c", str(shard["cpu"]), shard["interpreter"], "-B"], env


def freeze(config, mandatory):
    for shard in config["shards"]:
        manifest = Path(shard["manifest"])
        if manifest.exists():
            frozen = json.loads(manifest.read_bytes())
            if frozen["wheel_sha256"] != sha(Path(config["wheel"])):
                raise ValueError("a frozen shard belongs to another build")
            continue
        options, env = shard_command(shard)
        command = [*options, str(SCRIPTS/"run_fc_qualification.py"), "freeze", str(manifest),
                   "--backend", shard["backend"], "--mandatory", str(mandatory)]
        for key in ("packet", "fc", "wheel", "source", "hardening", "release_science", "sp2"):
            if key in config:
                command.extend(("--"+key.replace("_", "-"), config[key]))
        if shard["backend"] == "cupy":
            command.extend(("--trace-library", config["trace_library"]))
        for nominee in shard["contenders"]:
            command.extend(("--contender", nominee))
        subprocess.run(command, env=env, check=True)
    index = Path(config["index"])
    paths = [Path(shard["manifest"]).resolve() for shard in config["shards"]]
    if not index.exists():
        subprocess.run([sys.executable, "-B", str(SCRIPTS/"launch_hardening.py"), "index", str(index),
                        *map(str, paths)], check=True)
    current = json.loads(index.read_bytes())
    if current["manifests"] != [dict(path=str(path), sha256=sha(path)) for path in paths]:
        raise ValueError("campaign index does not bind the frozen shard set")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("mode", choices=("run", "audit", "inspect", "undo"), default="run", nargs="?")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    index = freeze(config, configure(config))
    launcher = [sys.executable, "-B", str(SCRIPTS/"launch_hardening.py")]
    modes = ("resume", "audit") if args.mode == "run" else (args.mode,)
    for mode in modes:
        subprocess.run([*launcher, mode, str(index)], check=True)


if __name__ == "__main__":
    main()
