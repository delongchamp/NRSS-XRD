"""Host headroom for one Linux worker. No changes to the host or sandbox.

A configured budget limits total worker RSS. OS, controller and address-space
remainders independently constrain new work. Apply the fraction in policy only.
"""
import os
from pathlib import Path
import re

ENV = "NRSS_XRD_HOST_BUDGET_MIB"
MIB = 1 << 20
FIELDS = ("memory.max", "memory.high", "memory.current")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def budget_bytes():
    """Return the explicit per-worker RSS budget, in bytes, or None for auto."""
    value = os.environ.get(ENV)
    if value is None:
        return None
    need(re.fullmatch(r"[1-9][0-9]{0,12}", value) is not None,
         ENV + " must be a positive integer in MiB")
    cap = int(value) * MIB
    need(cap < 2**63, "host budget out of range")
    return cap


def _value(s):
    need(re.fullmatch(r"[0-9]+", s) is not None, "invalid memory counter")
    return int(s)


def _readable(path):
    # Permission errors on visible controls must not turn into permission to run.
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


def _limits(proc, root, cap, *, portable=False):
    """Honor readable v2 bounds. A fully hidden map requires a supplied budget."""
    controller = root / "cgroup.controllers"
    if not _readable(controller):
        need(not any(_readable(root / f) for f in FIELDS), "partial memory controller")
        # Recognize alternate cgroup mounts and v1 memory rather than ignoring them.
        mountinfo = proc / "self/mountinfo"
        if _readable(mountinfo):
            for line in mountinfo.read_text().splitlines():
                parts = line.partition(" - ")[2].split()
                if parts and (parts[0] == "cgroup2" or (
                        parts[0] == "cgroup" and "memory" in parts[-1].split(","))):
                    raise ValueError("unmapped visible memory controller")
        need(cap is not None or portable, "no visible memory controller and no " + ENV)
        return "unseen", []

    rows = (proc / "self/cgroup").read_text().splitlines()
    paths = [s[3:] for s in rows if s.startswith("0::")]
    need(len(paths) == 1 and paths[0].startswith("/") and ".." not in Path(paths[0]).parts,
         "unmapped cgroup membership")
    need(not any("memory" in s.partition(":")[2].partition(":")[0].split(",") for s in rows),
         "unmapped v1 memory controller")
    rel = paths[0].lstrip("/")
    here = root / rel
    need(here.resolve() == here and here.is_dir(), "unmapped cgroup directory")
    need(str(os.getpid()) in (here / "cgroup.procs").read_text().splitlines(),
         "cgroup membership changed")
    bounds = []
    while True:
        present = [_readable(here / name) for name in FIELDS]
        if any(present):
            need(all(present), "incomplete memory controls")
            current = _value((here / "memory.current").read_text().strip())
            for name in FIELDS[:2]:
                txt = (here / name).read_text().strip()
                if txt != "max":
                    bounds.append(max(0, _value(txt) - current))
        elif here != root:
            enabled = (here.parent / "cgroup.subtree_control").read_text().split()
            need("memory" not in enabled, "missing enabled memory controller")
        if here == root:
            break
        here = here.parent
    return "visible-v2", bounds


def snapshot(remaining=None, proc=Path("/proc"), root=Path("/sys/fs/cgroup"), *, portable=False):
    """Report current independent constraints without treating a cap as free RAM."""
    proc = Path(proc)
    lines = (proc / "meminfo").read_text().splitlines()
    line, = [s for s in lines if s.startswith("MemAvailable:")]
    _, kib, unit = line.split()
    need(unit == "kB", "unexpected MemAvailable units")
    free = _value(kib) * 1024
    cap = budget_bytes()
    source, bounds = _limits(proc, Path(root).resolve(), cap, portable=portable)
    observed = [free, *bounds]
    if remaining is not None:
        need(type(remaining) is int and remaining >= 0, "invalid address-space remainder")
        observed.append(remaining)
    return dict(cap=cap, controller=source, os_available=free,
                controller_remainders=bounds, address_remaining=remaining,
                available=min(observed))


def available(remaining=None, proc=Path("/proc"), root=Path("/sys/fs/cgroup")):
    """Raw live headroom, in bytes. The total cap enters policy as its own field."""
    return snapshot(remaining, proc, root)["available"]


def host_row(initial, free, current, extra):
    """Build the same host record for runtime admission and measured peak replay."""
    row = dict(initial=initial, free=free, current=current, extra=extra)
    cap = budget_bytes()
    if cap is not None:
        row["cap"] = cap
    return row
