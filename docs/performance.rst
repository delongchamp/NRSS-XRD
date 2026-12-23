Born execution and timing
=========================

Use ``backend="numpy"`` for the CPU reference and ``backend="cupy"`` for CUDA. With CuPy, preparing a plan puts the site data, sampled optical responses and fixed reciprocal coordinates on the GPU. Panel solves stage the active rays for each scan. Use ``return_xarray=False`` to keep numerical output on the executing backend. ``to_xarray`` materializes a host dataset when needed for display or export.

``backend_options`` selects precision, workspace size, a device ordinal and phase caching. ``contraction="einsum"`` is the direct default. ``contraction="matmul"`` explicitly selects a matrix multiplication for the complex coefficient sum. Both compute signed amplitudes with the same geometry, displacement factors and optical response. The captured provenance records the selected contraction.

From a clean checkout, run ``scripts/check_born_performance.py`` with the build packet and a fresh output directory. Choose the backend explicitly. The script checks signed amplitudes against a separately computed reference, measures prepared, fresh-plan and host-dataset scopes, records paired AB/BA timings over two new processes and separates host allocations from reserved device memory. The packet policy evaluates the prepared-native scope. Inspect the plan, measured records and decision in the output directory before applying a local recipe.
