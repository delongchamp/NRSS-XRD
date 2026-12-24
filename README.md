# NRSS-XRD

NRSS-XRD is a standalone Python project for tensor X-ray diffraction. It uses the object lifecycle of NRSS as a design reference at revision `609a68281037654c9b5c1d959d4a22ff17b1b631`. Development targets Python 3.12–3.14.

## Local installation

From a clean source checkout, install and run the CPU tests with `uv sync --locked` and `uv run --locked pytest -m 'not gpu and not notebook'`. For CUDA 13, use `uv sync --locked --extra gpu` to add CuPy and run the device tests with `uv run --locked pytest -m gpu`. Select the intended CUDA device with `CUDA_VISIBLE_DEVICES`.

The bootstrap target is `python -c 'import NRSS_XRD; print(NRSS_XRD.__version__)'` after installing the wheel.

## Signed amplitudes

Run `python examples/signed_dimer.py` for a two-site example. Create a `Crystal` from positions in Å, bind each stable site label to a `Material`, and select an `Experiment`. `Experiment.at_q` accepts signed vectors in angular Å⁻¹. `Experiment.structure_factors` accepts the signed Miller indices of a periodic crystal.

`validate_all()` checks current inputs. `prepare()` returns a snapshot with a `run()` method. `Diffraction.run()` returns a labelled xarray Dataset and retains its result until you edit the settings or release the runtime. Set `Energies` to an ordered list in eV. The integer `scan` dimension preserves repeated energies. Use `select_energy` for a unique energy grid.

Use `run(return_xarray=False)` for a `DiffractionResult` with native arrays in `.native` and a host copy via `.to_xarray()`. By default `release_runtime()` detaches the result and keeps the captured host plan. Use `preserve_cache=False` to discard that plan as well.

`to_netcdf(path)` and `read_netcdf(path)` round-trip complex data as paired real and imaginary variables. `write_run_config(path)` and `read_run_config(path)` store and verify run metadata. The diffraction phase is `exp(-i q·r)`, with `q = k_out - k_in`. Tabulated electron factors enter as `f1 - i f2` in this convention.

## Tracked Friedel pairs

`Experiment.track_bragg([1, 0, 0], roll_zero_uvw=[0, 0, 1])` now returns the equal-population (100) and (−100) intensity in `I_raw`. Inspect both unweighted powers in `I_signed`. Set `friedel_weight=0.75` for a 75:25 population or `friedel_weight=None` for G7 signed arrays. Pairing affects tracked scans only. See [migration and output shapes](docs/tracked.rst) and tutorials 03 and 06.

## Crystallographic and optical files

`Crystal.from_cif` expands explicit or declared symmetry and records the parent label, operations, disorder group and source SHA-256. Use `x_hkl` and `z_uvw` together to define orthogonal Cartesian axes for site tensors. `select_reflections` returns signed indices, geometric coverage and scalar absence diagnostics.

See the [optical archive and site inputs](docs/optical_inputs.rst), [analytic validation](docs/validation.rst) and [API reference](docs/api.rst).

For a periodic azimuth density, call `PreparedAzimuth.average` with the
density bandwidth or minimum feature width. The positional quadrature is
checked independently of sampled optics. `PreparedAzimuth.run` retains the
finite population contract. `layered_pixel_integral` integrates over the
physical grazing-exit footprint. Lesson 10 covers convergence diagnostics,
a shared lattice moment cache and tensor edits. [Layered workflow](docs/layered.rst)
