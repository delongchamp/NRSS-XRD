Born execution and timing
=========================

Use ``backend="numpy"`` for the CPU reference and ``backend="cupy"`` for CUDA. With CuPy, preparing a plan puts the site data, sampled optical responses and fixed reciprocal coordinates on the GPU. Panel solves stage the active rays for each scan. Use ``return_xarray=False`` to keep numerical output on the executing backend. ``to_xarray`` materializes a host dataset when needed for display or export.

``backend_options`` selects precision, workspace size, a device ordinal and phase caching. The default ``contraction="auto"`` uses the direct ``einsum`` contraction unless a local registry matches a verified scope. ``contraction="einsum"`` and ``contraction="matmul"`` choose an implementation explicitly. Both compute signed amplitudes with the same geometry, displacement factors and optical response. The captured provenance records the selected contraction and matching scope identifier.

Automatic Born solvers
----------------------

Bulk Gaussian auto evaluates real-space and reciprocal-space tail
certificates separately under the requested lag and tolerance limits.
It admits each eligible route against live memory, then compares work
estimated from the certified radii, motif, response channels and tiles.
On CUDA, auto can also select the Hermitian real-space exponential
implementation for separable work and the nine-node harmonic reduction
for fixed-axis tracked Bragg rolls. Short rolls use explicit rotation.
The signed harmonic calculation checks for cancellation before using the
result. These defaults work without any calibration or registry.

Use ``gaussian_pair`` to force real summation. On a general cell
``gaussian_fast`` forces the reciprocal sum. On an exactly separable
cell the explicit fast method keeps its original Hermitian real sum.
Ordinary auto can use the reciprocal sum in both cases. Exponential
methods are ``exponential_pair`` and ``exponential_fast``.
An explicit caller registry keeps its certified method and baseline
fallback. Set ``NRSS_XRD_BORN_AUTO=0`` to restore legacy automatic
selection for diagnosis. Method overrides and physical checks continue
to apply. An allocation failure can retry once on a separately certified
route that still fits. Numerical errors are reported with their certificate
or residual. Diagnostics give the requested, selected and executed methods,
actual algorithms, tail bounds, tile sizes, live headroom and retry details.
The ordered scan diagnostics appear under ``provenance["coherence"]``.

``workspace_bytes`` bounds numerical scratch. On Linux,
``NRSS_XRD_HOST_BUDGET_MIB`` bounds total worker RSS, including input,
conversion and output storage. Available RAM, readable scheduler and
controller limits, and finite process address space can reduce the budget.
CUDA checks separate device headroom and any active pool limit. Ordinary
CUDA calls use 80% of free memory in the current CUDA context. An assigned
worker with a verified pre-context baseline can supply it in bytes as
``NRSS_XRD_CUDA_INITIAL_FREE_BYTES`` with the device UUID in
``CUDA_VISIBLE_DEVICES``. The worker then charges subsequent residency once
against 80% of that baseline. Set ``NRSS_XRD_CUDA_BUDGET_MIB`` to supply a
device budget within observed capacity. Pool, context and non-pool
residency already contribute to device usage.

The runnable ``examples/born_gaussian.py`` uses public defaults to evaluate
a long-width Gaussian around the central and first reciprocal orders.

Local and historical qualification
----------------------------------

For maintainer qualification, run ``scripts/check_born_performance.py`` with its study inputs and a fresh output directory. Choose the backend explicitly. The script checks signed amplitudes against a separately computed reference, measures prepared, fresh-plan and host-dataset scopes, records paired AB/BA timings over two new processes and separates host allocations from reserved device memory. The packet policy evaluates the prepared-native scope. A passing decision checks a staged registry through the public solver before atomic publication in the output directory. Inspect ``decision.json`` and ``activation.json`` for the result.

To use a published recipe, construct ``Diffraction`` with ``backend_options={"recipe_registry": "/path/to/recipe-registry.json"}``. Eligibility requires the same package implementation, local hardware and software, thread environment, CPU affinity, precision, workspace, cache policy and exact verified tensor inputs in a plain ``at_q`` experiment. Prepare a fresh plan to capture a registry change. Stop passing the registry for a direct default, or use ``NRSS_XRD.qualification.restore_contractions(path)`` to restore the prior registry version under its local lock. Lesson 16 compares preparation, native execution and host conversion on a small CPU case.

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

Continuous in-plane Born powder
-------------------------------

Select the physical tolerance on ``Texture.powder_2d``. The default method
considers converged direct angular integration, analytical Fourier–Bessel
amplitudes and split motif/lattice power spectra within their verified
applicability. Explicit methods are ``direct``, ``fourier_bessel`` and
``split_fft``. Double precision is used. Anisotropic displacement factors
use the direct integrator. Optical tensor frames, finite-q corrections,
partial occupancy and analyzer projections remain part of the calculation.
A material update or changed rays invalidates dependent motif modes. A
compatible repeat-count update can reuse split-grid cell modes.

The constructor's default array backend is NumPy. For continuous spin,
``backend="auto"`` also considers CUDA, using live capacity and projected
work. Explicit ``backend="cupy"`` keeps execution on CUDA. If an automatic
CUDA request cannot fit, the solver can restart from its captured host
inputs and recompute on NumPy. An explicit method stays fixed after a
backend change. Numerical failures raise with the unresolved angular widths.

``workspace_bytes`` bounds scratch, while the separate host and CUDA
allowances above cover live pressure. A tighter allowance can reduce the
number of rays in a tile. The solver preserves a complete angular rule for
each ray. Automatic method selection estimates the work for each pole and
scan from angular support, active rays, repeat axes and cached motif modes.
A near tie favors smaller estimated scratch. The ``powder_2d`` entry in
result provenance records the requested and executed routes, numerical
kernels, grid widths, comparison ratios, cache use, estimates and any
recovered attempt. Setting ``NRSS_XRD_BORN_AUTO=0`` selects the portable
direct route for an automatic method. Explicit method requests continue
to be honored.

The portable estimates work without an installation profile. An optional
verified calibration selected by ``NRSS_XRD_POWDER_PROFILE`` is bound to
the installed implementation and numerical runtime. A changed or unreadable
profile uses the portable estimates. Profiles affect performance estimates
only. The same convergence and resource checks apply.
