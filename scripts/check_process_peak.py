"""Measure Linux process-tree resident memory and retain the sampled timeline."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def tree(pid):
    pending = [pid]
    rss = {}
    while pending:
        current = pending.pop()
        proc = Path("/proc") / str(current)
        try:
            pending.extend(int(child) for child in (proc / "task" / str(current) / "children").read_text().split())
            values = (proc / "status").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        rss[current] = next((1024*int(line.split()[1]) for line in values if line.startswith("VmRSS:")), 0)
    return rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval-ms", type=float, default=10)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    if args.interval_ms <= 0:
        parser.error("use a positive sampling interval")
    start = time.monotonic()
    high = dict(bytes=0)
    count = 0
    with args.output.with_suffix(".jsonl").open("x") as timeline:
        with subprocess.Popen(args.command) as child:
            while child.poll() is None:
                residents = tree(child.pid)
                point = dict(seconds=time.monotonic()-start, bytes=sum(residents.values()), rss=residents)
                if point["bytes"] > high["bytes"]:
                    high = point
                timeline.write(json.dumps(point)+"\n")
                count += 1
                time.sleep(args.interval_ms/1000)
    with args.output.open("x") as summary:
        json.dump(dict(command=args.command, exit=child.returncode, period_ms=args.interval_ms,
                       samples=count, sampled_tree_peak=high,
                       definition="Simultaneous sum of per-process RSS, including shared pages in each process."),
                  summary, indent=2)
        summary.write("\n")
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
