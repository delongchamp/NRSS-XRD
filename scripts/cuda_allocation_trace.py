"""Trace CUDA allocator lifetimes and reconcile them against device snapshots."""

import argparse
from ctypes import CDLL
import csv
import json
from pathlib import Path
import runpy


class DeviceTrace:
    """Capture CUDA driver events and native CuPy pool lifetimes for a workload."""

    def __init__(self, library, output):
        self.probe = CDLL(str(library))
        self.output = Path(output)
        self.output.mkdir()
        self.measurements = {}

    def __enter__(self):
        from cupy.cuda import MemoryHook

        class Lifetime(MemoryHook):
            name = "qualification-pool-lifetime"

            def __init__(self):
                self.live = {}
                self.peak = 0
                self.total = 0
                self.releases = 0
                self.raw = {}
                self.errors = []

            def alloc_postprocess(self, *, device_id, mem_size, mem_ptr):
                if mem_ptr:
                    self.raw[f"{device_id}:{mem_ptr}"] = mem_size

            def malloc_postprocess(self, *, device_id, size, mem_size, mem_ptr, pmem_id):
                if pmem_id:
                    key = (device_id, pmem_id)
                    if key in self.live:
                        self.errors.append("existing pool object identifier")
                    self.live[key] = mem_size
                    self.total += mem_size
                    self.peak = max(self.peak, self.total)

            def free_postprocess(self, *, device_id, mem_size, mem_ptr, pmem_id):
                key = (device_id, pmem_id)
                if key not in self.live or self.live[key] != mem_size:
                    self.errors.append("pool released an unobserved allocation")
                self.total -= self.live.pop(key, 0)
                self.releases += 1

        result = self.probe.capture_begin(str(self.output/"device.csv").encode())
        if result:
            raise RuntimeError(f"CUPTI activity setup failed with {result}")
        self.hook = Lifetime()
        self.hook.__enter__()
        return self

    def mark(self, label):
        import cupy

        result = self.probe.capture_marker(label.encode())
        if result:
            raise RuntimeError(f"CUPTI activity marker failed with {result}")
        pool = cupy.get_default_memory_pool()
        free, limit = cupy.cuda.runtime.memGetInfo()
        self.measurements[label] = dict(
            device_used_bytes=limit-free, pool_live_bytes=pool.used_bytes(), pool_reserved_bytes=pool.total_bytes(),
        )

    def __exit__(self, typ, value, trace):
        self.hook.__exit__(typ, value, trace)
        code = self.probe.capture_end()
        if code:
            raise RuntimeError(f"CUPTI activity flush failed with {code}")
        record = _device_peaks(self.output/"device.csv", self.hook.raw)
        locations = record["markers"]
        if "baseline" in locations and "baseline" in self.measurements:
            baseline = self.measurements["baseline"]["device_used_bytes"] - locations["baseline"]["known_device_bytes"]
            difference = {
                name: values["device_used_bytes"]-(baseline+locations[name]["known_device_bytes"])
                for name, values in self.measurements.items()
            }
            record.update(context_baseline_bytes=baseline, absolute_cuda_total_bytes=baseline+record["known_device_peak_bytes"],
                          snapshot_residual_bytes=difference)
        record.update(
            measurements=self.measurements, cupy_live_peak_bytes=self.hook.peak,
            cupy_frees=self.hook.releases, pool_hook_errors=self.hook.errors,
        )
        record["trace_complete_at_markers"] = (
            not record["invalid_or_dropped"] and not self.hook.errors
            and all(v == 0 for v in record.get("snapshot_residual_bytes", {"missing": 1}).values())
        )
        (self.output/"peaks.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")


def _device_peaks(path, pool_addresses):
    active, markers, faults, observations = {}, {}, [], []
    high = reserved_peak = known = reserved = 0
    sizes, kinds = {}, {}
    for row in csv.reader(path.open()):
        if row[0] == "# marker":
            observations.append((int(row[1]), None, row[2]))
        elif row[0] == "# dropped":
            if row[1:] != ["0", "0"]:
                faults.append(row)
        elif row[0] == "ns":
            continue
        elif row[0].startswith("#"):
            faults.append(row)
        else:
            timestamp = int(row[0])
            if timestamp == 0:
                faults.append(["missing timestamp", *row[:-1]])
            observations.append((timestamp, row, None))
    for _, row, marker in sorted(observations, key=lambda item: item[0]):
        if marker is not None:
            markers[marker] = {"known_device_bytes": known, "pool_reserved_trace_bytes": reserved}
            continue
        operation, kind, address, size, _, device, context, _, asynchronous = map(int, row[1:10])
        kinds[str(kind)] = kinds.get(str(kind), 0) + 1
        if kind not in (3, 5, 6):
            continue
        key = (context, address)
        if operation == 1:
            if key in active:
                faults.append(["overlapping address", *row[:-1]])
                continue
            pool = pool_addresses.get(f"{device}:{address}") == size and not asynchronous
            active[key] = size, pool
            sizes[str(size)] = sizes.get(str(size), 0) + 1
            known += size
            reserved += size if pool else 0
        elif operation == 2:
            if key not in active:
                faults.append(["unmatched release", *row[:-1]])
                continue
            length, pool = active.pop(key)
            known -= length
            reserved -= length if pool else 0
        high = max(high, known)
        reserved_peak = max(reserved_peak, reserved)
    return {
        "known_device_peak_bytes": high, "pool_reserved_driver_peak_bytes": reserved_peak,
        "allocation_counts_by_bytes": sizes, "allocation_event_counts_by_kind": kinds,
        "markers": markers, "invalid_or_dropped": faults, "device_bytes_at_end": known,
    }


def controls(trace):
    import cupy as cp

    runtime = cp.cuda.runtime
    pool = cp.get_default_memory_pool()
    mib = 2**20
    # Load the elementwise paths before defining the steady-state context.
    cp.ones(64).sum().item()
    pool.free_all_blocks()
    trace.mark("baseline")
    short = runtime.malloc(32*mib)
    runtime.memset(short, 0, 32*mib)
    runtime.free(short)
    trace.mark("after short allocation")
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    arrays = []
    for stream in streams:
        with stream:
            arrays.append(cp.ones(16*mib//8))
    raw = runtime.malloc(24*mib)
    runtime.memset(raw, 0, 24*mib)
    for stream in streams:
        stream.synchronize()
    trace.mark("overlap")
    runtime.free(raw)
    arrays.clear()
    trace.mark("cached")
    pool.free_all_blocks()
    trace.mark("released")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", type=Path, help="Python file defining run(trace)")
    args = parser.parse_args()
    with DeviceTrace(args.library.resolve(), args.output) as trace:
        if args.workload is None:
            controls(trace)
        else:
            fixture = runpy.run_path(str(args.workload))
            fixture["run"](trace)


if __name__ == "__main__":
    main()
