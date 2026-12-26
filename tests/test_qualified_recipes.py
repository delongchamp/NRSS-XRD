"""Isolated certificate, concurrency and exact previous-generation controls."""

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from NRSS_XRD.qualification import selected_layered_recipe
from NRSS_XRD.qualified_recipes import (_canonical, _hash, _journal, _publish, publish_qualified_recipe,
                                         recover_qualified_recipes, restore_qualified_recipe)

SCOPE = "1" * 64
CERTIFICATE = dict(verified_gates="passed",plan_digest="2"*64,evidence_digest="3"*64)


def test_rollback_and_fail_closed(tmp_path):
    active = tmp_path / "active.json"
    calls = []
    def failure(stage):
        assert selected_layered_recipe(stage,SCOPE) == "compact"
        assert selected_layered_recipe(active,SCOPE) == "direct"
        calls.append(stage)
        if len(calls) == 2:
            raise RuntimeError("interrupted generation check")
        return {"observed_recipe":"compact"}
    with pytest.raises(RuntimeError):
        publish_qualified_recipe(active,scope=SCOPE,recipe="compact",certificate=CERTIFICATE,verify=failure)
    assert not active.exists() and not _journal(active).exists()

    def replay(stage):
        assert selected_layered_recipe(stage,"8"*64) == "direct"
        return {"observed_recipe":selected_layered_recipe(stage,SCOPE)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish_qualified_recipe,active,scope=SCOPE,recipe="compact",
                               certificate=CERTIFICATE,verify=replay) for _ in range(2)]
    results = []
    for f in futures:
        if isinstance(f.exception(),ValueError):
            assert "scope differs" in str(f.exception())
        else:
            results.append(f.result())
    assert len(results) == 1
    assert selected_layered_recipe(active,SCOPE) == "compact"
    proof = tmp_path / ("proof-" + results[0]["proof_sha256"] + ".json")
    original = proof.read_bytes()
    proof.write_bytes(original + b" ")
    assert selected_layered_recipe(active,SCOPE) == "direct"
    proof.write_bytes(original)
    raw = active.read_bytes()
    wrong = json.loads(raw)
    wrong["implementation"] = "0" * 64
    active.write_bytes(_canonical(wrong))
    assert selected_layered_recipe(active,SCOPE) == "direct"
    active.write_bytes(raw)
    restore_qualified_recipe(active,SCOPE)
    assert not active.exists()
    _publish(_journal(active), _canonical({"before":None,"after":_hash(raw)}))
    _publish(active,raw)
    assert selected_layered_recipe(active,SCOPE) == "direct"
    assert recover_qualified_recipes(active)
    assert not active.exists() and not _journal(active).exists()


def test_reject_example_certificate(tmp_path):
    with pytest.raises(ValueError,match="proof"):
        publish_qualified_recipe(tmp_path/"active.json",scope=SCOPE,recipe="compact",
                                 certificate={"verified_gates":"passed"},verify=lambda _: {})


def test_raw_evidence_and_reverse_selective_restore(tmp_path):
    from NRSS_XRD.qualification import stable_digest

    registry = tmp_path/"active.json"
    first, unrelated, last = ("5"*64, "6"*64, "7"*64)
    saved = {}
    for scope in (first, unrelated, last):
        plan = dict(scope=scope, candidate="compact")
        data = _canonical(dict(plan=plan, record=dict(plan=stable_digest(plan))))
        cert = dict(verified_gates="passed", plan_digest=stable_digest(plan), evidence_digest=_hash(data))
        saved[scope] = publish_qualified_recipe(
            registry, scope=scope, recipe="compact", certificate=cert,
            verify=lambda p: dict(observed_recipe=selected_layered_recipe(p, scope)), evidence=data,
        )
        if scope == first:
            raw = tmp_path/f"evidence-{_hash(data)}.json"
            original = raw.read_bytes()
            assert selected_layered_recipe(registry, first) == "compact"
            raw.write_bytes(original+b" ")
            assert selected_layered_recipe(registry, first) == "direct"
            raw.write_bytes(original)
    assert all(selected_layered_recipe(registry, scope) == "compact" for scope in saved)
    for scope in (last, first):
        restore_qualified_recipe(registry, scope, expected_proof=saved[scope]["proof_sha256"])
    assert selected_layered_recipe(registry, unrelated) == "compact"
    assert not set(json.loads(registry.read_bytes())["active"]) & {first, last}
