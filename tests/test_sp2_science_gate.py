"""Keep the timing entry point closed to label-only and stale SP2 receipts."""

import json
from pathlib import Path
from runpy import run_path

import pytest


def test_sp2_science_refuses_unbound_evidence(tmp_path):
    scripts = Path(__file__).resolve().parents[1]/"scripts"
    gate = run_path(str(scripts/"sp2_science.py"))
    verify = gate["verify_science"]
    packet = tmp_path/"packet"
    packet.mkdir()
    checksum = packet/"SHA256SUMS"
    checksum.write_text("tracked inputs")
    receipt = tmp_path/"science.json"
    identity = dict(commit="1"*40, wheel_sha256="2"*64)
    label = dict(scientific_acceptance="passed", **identity)

    def check():
        return verify(receipt, packet, identity["commit"], identity["wheel_sha256"])

    receipt.write_text(json.dumps(label))
    with pytest.raises(ValueError, match="exact SP2 candidate"):
        check()

    original = dict(label, format="SP2-installed-science-v1", packet_sha256=gate["sha"](checksum))
    receipt.write_text(json.dumps(original | dict(wheel_sha256="3"*64)))
    with pytest.raises(ValueError, match="exact SP2 candidate"):
        check()

    receipt.write_text(json.dumps(original))
    checksum.write_text("changed inputs")
    with pytest.raises(ValueError, match="exact SP2 candidate"):
        check()
