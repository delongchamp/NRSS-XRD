Born execution and timing
=========================

Use ``backend="numpy"`` for the CPU reference and ``backend="cupy"`` for CUDA. With CuPy, preparing a plan puts the site data, sampled optical responses and fixed reciprocal coordinates on the GPU. Panel solves stage the active rays for each scan. Use ``return_xarray=False`` to keep numerical output on the executing backend. ``to_xarray`` materializes a host dataset when needed for display or export.

``backend_options`` selects precision, workspace size, a device ordinal and phase caching. The default ``contraction="auto"`` uses the direct ``einsum`` contraction unless a local registry matches a verified scope. ``contraction="einsum"`` and ``contraction="matmul"`` choose an implementation explicitly. Both compute signed amplitudes with the same geometry, displacement factors and optical response. The captured provenance records the selected contraction and matching scope identifier.

From a clean checkout, run ``scripts/check_born_performance.py`` with the build packet and a fresh output directory. Choose the backend explicitly. The script checks signed amplitudes against a separately computed reference, measures prepared, fresh-plan and host-dataset scopes, records paired AB/BA timings over two new processes and separates host allocations from reserved device memory. The packet policy evaluates the prepared-native scope. A passing decision checks a staged registry through the public solver before atomic publication in the output directory. Inspect ``decision.json`` and ``activation.json`` for the result.

To use a published recipe, construct ``Diffraction`` with ``backend_options={"recipe_registry": "/path/to/recipe-registry.json"}``. Eligibility requires the same package implementation, local hardware and software, thread environment, CPU affinity, precision, workspace, cache policy and exact verified tensor inputs in a plain ``at_q`` experiment. Prepare a fresh plan to capture a registry change. Stop passing the registry for a direct default, or use ``NRSS_XRD.qualification.restore_contractions(path)`` to restore the prior registry version under its local lock. Keep the timing notebook for inspecting performance only.

Frozen Glados workflow qualification
------------------------------------

Use the continuation checkout's ``scripts/run_fc_qualification.py`` with the wheel installed in the interpreter that will execute the campaign. Store the manifest and its output in a new private job directory. Pin physical CPU affinity and a single visible CUDA device for each CUDA campaign. Build the CUDA allocation trace library before submitting a CUDA manifest. The manifest freezes the wheel bytes, the interpreter, case inputs, policy and command graph.

.. code-block:: bash

   "$PY" /absolute/source/scripts/run_fc_qualification.py freeze /absolute/job/manifest.json \
       --backend cupy --packet /absolute/v11 --fc /absolute/fc \
       --wheel /absolute/nrss_xrd-version.whl --source /absolute/source \
       --trace-library /absolute/cup_resident.so --screen-all \
       --qualify-family B --qualify-family M --qualify-family R --qualify-family H \
       --qualify-family I --qualify-family W
   "$PY" -m NRSS_XRD.qualification_runner resume /absolute/job/manifest.json
   "$PY" -m NRSS_XRD.qualification_runner audit /absolute/job/manifest.json
   "$PY" -m NRSS_XRD.qualification_runner status /absolute/job/manifest.json

The same commands accept ``--backend numpy`` with the CUDA trace argument omitted. ``resume`` verifies completed attempts and runs outstanding stages in new interpreters. The runner retains samples and resource peaks in each attempt. ``audit`` verifies current stage receipts without writing and returns a nonzero status for incomplete work. ``status`` lists the same states. The stage ledger identifies which families have complete paired qualification and which have public screens.

Pass ``--release-science /absolute/release-science.json`` only for a scientifically accepted wheel. The receipt declares ``wheel_sha256`` and ``scientific_acceptance`` and its bytes are part of the frozen manifest. A passing decision is checked by the independent policy and the exact public entry point before a private generation is published and reopened. Use the resulting build-scoped path as the recipe registry for the qualified point. ``undo`` restores this campaign's prior private generations in reverse order.

.. code-block:: bash

   "$PY" -m NRSS_XRD.qualification_runner undo /absolute/job/manifest.json

CUDA memory budgets
-------------------

For CUDA pixel integration, use ``scripts/screen_cuda_budgets.py`` to measure the exact ray-block and workspace sweep on one physical device. Add ``--qualify-family I --cuda-budget-screen /absolute/screen/frontier.json`` to a new CUDA freeze. The default cap is 80% of NVML's free VRAM before the campaign creates its CUDA context. The screen flag ``--budget-bytes`` and freeze flag ``--cuda-budget-bytes`` accept the same explicit positive byte limit up to the initial free VRAM. The frozen contract, tuning, wheel and screen are part of the manifest.

The budget applies to each measured CUDA live, reserved and total peak. Total is device high-water usage less residency present before the measuring process created its context. The total includes the request's context, outputs and non-pool allocations within that one measurement. The host RAM, numerical, statistical and transaction gates continue to apply.

A budget-qualified pixel recipe matches one verified physical request and GPU. The automatic route checks then-current CUDA free memory against its measured incremental peak and applies the frozen ray block and workspace. Insufficient free memory or CUDA allocation exhaustion uses the verified compact route. A fresh request is needed to see an activation or an undo.

Cold peak measurements include allocator activity from the first public call. If CUPTI shows only retained device growth, with no asynchronous allocation, releases, dropped records or decrease between physical samples, the synchronized completion counter gives the total peak including driver page residency. A trace with releases must have independently reconciled lifetime and physical counters.

Finite optical response sequences fix the propagation stack, laboratory polarization, motif and angular population. ``PreparedAzimuth.run_response_sequence`` takes a base site contrast, a set of tensor edits and one real coefficient row per response. Its power axes are edit, ray, analyzer and incident state. The direct route solves individual edits. The exact angular Gram route forms coherent amplitudes per grain before averaging their powers. A continuous angular density uses independently resolved quadrature.

Hardening campaign
------------------

The hardening manifests identify each contender by installed backend,
workflow family, physical scope, contract and nominee. Supply the hardening
packet root with ``--hardening`` for O1, O2 and O3. The same wheel can be
installed under separate isolated CPU and CUDA interpreters. Keep each
physical CUDA device visible independently. Use ``--contender`` with a
JSON object containing ``family``, ``nominee`` and optional ``order`` and
``tuning_screen`` for distinct predeclared workload points. The scorer
writes raw proof and two decisions before the optional activation stage
runs. The activation stage checks the exact proof again and executes the
public lookup from a new interpreter.

A CUDA screen accepts explicit workflow and UUID flags. The v2 policy
records the initial NVML snapshot and defaults to 80% of initially free
VRAM. Cold total charge includes the context and nonpool use. Runtime
admission also checks enough free bytes for the measured incremental
demand. Live, reserved and total peaks are independently bounded. Host
RSS limits follow the same absolute and relative gates as NumPy.

Run and inspect the private campaign with::

    /absolute/environment/bin/python -m NRSS_XRD.qualification_runner resume /absolute/job/manifest.json
    /absolute/environment/bin/python -m NRSS_XRD.qualification_runner status /absolute/job/manifest.json
    /absolute/environment/bin/python -m NRSS_XRD.qualification_runner audit /absolute/job/manifest.json
    /absolute/environment/bin/python -m NRSS_XRD.qualification_runner undo /absolute/job/manifest.json

Use ``recipe="auto"`` and the explicit generated ``recipe_registry`` path
on compatible public calls. Direct calls and auto without a registry
have safe installed reference routes.

Use ``scripts/launch_hardening.py index`` with the frozen manifest paths to
bind the shards to one Git tree and wheel. Use its ``resume``, ``audit``
and ``undo`` commands with that index. ``inspect`` prints the pinned
interpreter, affinity and private registry paths for user calls.

Private Born profiles
---------------------

A verified private installation can try a qualified implementation for an
unforced Born request when its output contract, work shape, backend and live
memory match the profile. An absent, invalid or inapplicable profile keeps the
original resolver. Explicit methods and caller registries retain control. Set
``NRSS_XRD_BORN_AUTO=0`` to disable the private profile. Provenance reports the
executed route and any allocation retry to the original solver.

On Linux, set ``NRSS_XRD_HOST_BUDGET_MIB`` to the worker's total resident-memory
allocation in MiB. OS free memory, readable cgroup limits and finite process
address-space headroom constrain additional allocations separately. This
explicit cap also lets an eligible worker use its allocation when the cgroup
hierarchy is hidden. CUDA checks its own pre-context device budget and current
free memory. The Glados profile applies to a single numerical worker pinned
to one CPU with numerical thread counts set to one. Both the candidate and
the compatible fallback must fit before the profile can select the candidate.

From the prepared recovery environment, run
``bash scripts/run_born_recovery.sh /absolute/path/to/recovery-packet`` to
perform the matched comparisons, profile publication and verified readback
with the supplied recovery tools.
