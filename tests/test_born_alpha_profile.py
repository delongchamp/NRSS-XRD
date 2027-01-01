"""Verify the private selector through the installed Born power entry point."""

import json
import sys

import numpy as np
import pytest

from NRSS_XRD import CoherenceConvergenceError, CoherenceDomain
from NRSS_XRD import _born_dispatch as dispatch
from NRSS_XRD import _born_policy as policy


def power(backend="numpy", method="auto", factor=1, tolerance=1e-11, lags=257, q=None, envelope="gaussian"):
    if q is None:
        q = [[.2, .1, 0.], [-.2, -.1, 0.]]
    domain = CoherenceDomain((.29, .36, .41), envelope=envelope)
    fields = [[0, 1, 0], [1, 0, 0], [.8j, .6, 0]]
    return domain.born_power(
        np.diag([8., 5., 7.]), [[0., 0., 0.]], q, [factor*np.eye(3)],
        k_in=[0, 0, 1], k_out=np.tile([.6, 0, .8], (len(q), 1)), fields=fields,
        reference="uniform", method=method, backend=backend, rtol=tolerance, max_lags=lags,
    )


def test_private_binding_disable_and_replacement(tmp_path, monkeypatch):
    from NRSS_XRD import __version__

    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert dispatch._profile() == (None, "inactive")
    target = policy.private_path(tmp_path)
    target.parent.mkdir(parents=True)
    package = tmp_path / "NRSS_XRD"
    package.mkdir()
    (package / "__init__.py").write_text("example payload")
    monkeypatch.setattr("NRSS_XRD.__file__", str(package / "__init__.py"))
    record = policy.profile("1"*64, [])
    binding = dict(prefix=str(tmp_path), version=__version__, payload=policy.payload_digest(package),
                   wheel=record["wheel"], profile=record)
    binding["checksum"] = policy.digest(binding)
    target.write_text(json.dumps(binding))
    assert dispatch._profile() == (record, "unqualified")
    monkeypatch.setenv("NRSS_XRD_BORN_AUTO", "0")
    assert dispatch._profile() == (None, "disabled")
    monkeypatch.delenv("NRSS_XRD_BORN_AUTO")
    target.write_text('{"checksum":"invalid"}')
    assert dispatch._profile() == (None, "invalid-profile")
    target.unlink()
    assert dispatch._profile() == (None, "inactive")


def test_stale_private_hint_cannot_override_portable_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    baseline = power()
    target = policy.private_path(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_text('{"version":"0.1.0a16","checksum":"stale"}')

    def forbidden():
        pytest.fail("portable calculation consulted the private profile")

    monkeypatch.setattr(dispatch, "_profile", forbidden)
    answer = power()
    assert answer[3]["born_policy"]["source"] == "portable"
    np.testing.assert_array_equal(answer[0], baseline[0])
    np.testing.assert_allclose(power(factor=1.001)[0], 1.001**2*baseline[0], atol=1e-12, rtol=1e-11)
    assert power(method="gaussian_pair")[3]["born_policy"]["source"] == "explicit"
    assert power(envelope="box")[3]["executed"] == "box_pair"


def test_pressure_and_tail_fail_closed(tmp_path):
    initial = 5*2**30
    row = dict(initial=initial, free=initial, current=2**30, extra=3*2**30)
    for difference in (-1, 0, 1):
        assert policy.headroom(row | {"extra": row["extra"] + difference}) == -difference
    assert policy.headroom(row | {"cap": 2**30-1}) < 0
    assert policy.headroom(row | {"free": 1}) < 0
    with pytest.raises(ValueError, match="initial headroom"):
        policy.headroom(row | {"initial": 0})

    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    worker = cgroup / "worker"
    worker.mkdir(parents=True)
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/worker\n")
    (proc / "meminfo").write_text("MemAvailable: 6000 kB\n")
    (cgroup / "cgroup.controllers").write_text("memory\n")
    for path, maximum, high, current in ((worker, 1000, 800, 600), (cgroup, 1900, 1600, 1450)):
        for name, value in (("max", maximum), ("high", high), ("current", current)):
            (path / f"memory.{name}").write_text(str(value))
    assert policy.host_available(proc=proc, cgroup=cgroup) == 150
    assert policy.host_available(job_remaining=120, proc=proc, cgroup=cgroup) == 120
    (cgroup / "memory.current").unlink()
    with pytest.raises(OSError):
        policy.host_available(proc=proc, cgroup=cgroup)
    with pytest.raises(CoherenceConvergenceError):
        power(lags=1)
