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


def test_compact_guard_loss_and_tamper_cannot_publish(tmp_path, monkeypatch):
    from NRSS_XRD import qualification
    from NRSS_XRD.qualification_runner import SESSION_SEEDS, paired_order
    from NRSS_XRD.qualified_recipes import read_workflow_recipe

    monkeypatch.setattr(qualification, "installed_wheel_digest", lambda: "a"*64)
    rules = dict(precision="complex128", ceilings={"exact": {"power_peak": 1e-9}},
                 peak_byte_ratio_max=1.1, all_lower_min=.98, primary_median_min=1.05,
                 primary_lower_strict=1.02, held_out_median_min=1.)
    identities = dict(scope=SCOPE, runtime="runtime", build="a"*64, workload="workload",
                      boundary="ordered host arrays", baseline="direct", candidate="spectral_batch")
    roles = dict(primary="primary", held_out="held_out", sentinel="sentinel")
    parent = dict(identities, family="ET", variant="joint", backend="numpy", point_id="parent",
                  compact_guard_point_id="guard", order_seeds=list(SESSION_SEEDS), cases=roles,
                  precision="complex128", contract="exact", harmonic=False, explicit_sampling=False,
                  memory_cap={"host_rss": 2**31}, policy=qualification.stable_digest(rules))
    guard = {key: value for key, value in parent.items() if key != "compact_guard_point_id"}
    guard.update(point_id="guard", guard_for="parent", baseline="compact")

    def proof(plan, ratio):
        def cases(seed):
            return {label: dict(warmups=[3, 3], skips=[], failures=[], fallbacks=[],
                                errors={"power_peak": 0.}, peaks={"host_rss": [10, 10]},
                                pairs=[dict(id=f"numpy/ET/{SCOPE}/{plan['point_id']}/{seed}/{label}/{index}",
                                            order=order, observed=[plan["baseline"], plan["candidate"]],
                                            wall_ms=[ratio, 1.])
                                       for index, order in enumerate(paired_order(seed, label))])
                    for label in roles}

        record = {key: plan[key] for key in identities}
        record.update(plan=qualification.stable_digest(plan), executed_backend="numpy",
                      sessions=[dict(id=str(seed), seed=seed, cases=cases(seed)) for seed in SESSION_SEEDS])
        return _canonical(dict(plan=plan, record=record, frozen_policy=rules))

    active = tmp_path/"active.json"
    parent_bytes = proof(parent, 1.5)
    cert = dict(verified_gates="passed", plan_digest=qualification.stable_digest(parent),
                evidence_digest=_hash(parent_bytes))

    def select(path):
        return read_workflow_recipe(path, SCOPE, allowed={"spectral_batch"}, default="direct")

    def install(guard_bytes):
        return publish_qualified_recipe(active, scope=SCOPE, recipe="spectral_batch", certificate=cert,
                                        verify=lambda p: {"observed_recipe": select(p)},
                                        evidence=parent_bytes, guard_evidence=guard_bytes)

    with pytest.raises(ValueError, match="compact guard failed"):
        install(proof(guard, .9))
    assert not active.exists()
    accepted = proof(guard, 1.4)
    install(accepted)
    assert select(active) == "spectral_batch"
    path = active.parent/f"guard-{_hash(accepted)}.json"
    path.write_bytes(proof(guard, .9))
    assert select(active) == "direct"
    path.write_bytes(accepted)
    assert select(active) == "spectral_batch"
    restore_qualified_recipe(active, SCOPE)
    assert not active.exists()
