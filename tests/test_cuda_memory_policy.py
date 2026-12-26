from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from NRSS_XRD.qualification import stable_digest
from NRSS_XRD.qualification_policy import score_scope
from NRSS_XRD.qualification_runner import SESSION_SEEDS, paired_order


def test_budget_changes_only_cuda_memory_gates():
    checker = Path(__file__).resolve().parents[1]/"scripts/recheck_cuda_budget.py"
    spec = spec_from_file_location("independent_cuda_check", checker)
    independent = module_from_spec(spec)
    spec.loader.exec_module(independent)
    limits = dict(power_peak=1e-10)
    rules = dict(precision="complex128", ceilings={"exact": limits}, min_sessions=2, warmups_each=3, pairs=16,
                 peak_byte_ratio_max=1.1, all_lower_min=.98, primary_median_min=1.1, primary_lower_strict=1.05,
                 held_out_median_min=1., bootstrap=dict(seed=3370,draws=3000,sorted_index_zero_based=74))
    identities = dict(scope="scope", runtime="runtime", build="build", workload="workload",
                      boundary="boundary", baseline="compact", candidate="compact_batch")
    labels = [identities["baseline"], identities["candidate"]]
    device = "GPU-12345678-0000-0000-0000-000000000000"
    budget = dict(format="cuda-initial-free-v1",device_uuid=device,initially_free_bytes=1000,
                  initially_allocated_bytes=20,driver_reserved_bytes=10,device_total_bytes=1030,
                  budget_bytes=800,default_budget=True)
    tuning = dict(ray_block=32,trial_workspace_bytes=320)
    roles = {"test": "primary", "guard": "held_out", "alternate": "sentinel"}
    plan = dict(**identities, policy=stable_digest(rules), family="I", backend="cupy", precision="complex128",
                contract="exact", harmonic=False, explicit_sampling=False, cases=roles, order_seeds=list(SESSION_SEEDS),
                memory_cap=dict(host_rss=2*2**30,cuda_live=800,cuda_reserved=800,cuda_total=800),
                cuda_memory_budget=budget,cuda_tuning=tuning,cuda_provisional_envelope=
                dict(budget=budget,peak_bytes=800,required_free_bytes=800,tuning=tuning))

    def accounting(usage):
        return dict(device_uuid=device,initial=dict(total=1030,reserved=10,free=1000,used=20),
                    final=dict(total=1030,reserved=10,free=1000-usage,used=20+usage),
                    initial_compute_residency_mib={"1": 0},final_compute_residency_mib={"1": 0, "2": 0},
                    execution_baseline_bytes=40,completed_device_used_bytes=20+usage,device_peak_bytes=20+usage,
                    measurement_method="retained-device-growth",lifetime_allocations=1,lifetime_releases=0,
                    physical_samples=3,
                    preexisting_subtracted_bytes=20,measured_peak_increment_bytes=usage-20)

    def case(seed, label):
        return dict(skips=[],failures=[],fallbacks=[],warmups=[3,3],errors=dict(power_peak=0),
                    peaks=dict(host_rss=[100,105],cuda_live=[20,160],cuda_reserved=[50,200],cuda_total=[100,300]),
                    cuda_accounting=[accounting(100),accounting(300)],
                    pairs=[dict(id=f"{seed}/{label}/{index}",order=order,observed=labels,
                                event_ms=[2,1],wall_ms=[2,1],synchronized=True)
                           for index,order in enumerate(paired_order(seed,label))])

    record = dict(**identities,plan=stable_digest(plan),executed_backend="cupy",
                  sessions=[dict(id=str(seed),seed=seed,cases={key: case(seed,key) for key in roles})
                            for seed in SESSION_SEEDS])
    result = score_scope(plan,record,rules)
    assert result["decision"] == "numeric_pass"
    assert result == independent.evaluate(plan,record,rules)

    legacy = {key:value for key,value in plan.items() if not key.startswith("cuda_")}
    assert score_scope(legacy,dict(record,plan=stable_digest(legacy)),rules)["decision"] == "retain"

    for gate, evidence, challenger in (
        ("peaks", "host_rss", [100,111]),
        ("peaks", "cuda_total", [100,801]),
        ("errors", "power_peak", .01),
        ("cuda_accounting", 1, dict(accounting(300),preexisting_subtracted_bytes=0)),
        ("cuda_accounting", 1, dict(accounting(300),final_compute_residency_mib={"1": 1, "2": 0})),
        ("cuda_accounting", 1, dict(accounting(300),lifetime_releases=1)),
    ):
        faulty = deepcopy(record)
        faulty["sessions"][0]["cases"]["test"][gate][evidence] = challenger
        assert score_scope(plan,faulty,rules)["decision"] == independent.evaluate(plan,faulty,rules)["decision"] == "retain"
