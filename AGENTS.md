# Working on NRSS-XRD

Use Python 3.12–3.14 and the checked-in uv lockfile.

```bash
uv sync --locked
uv run --locked pytest -m 'not gpu and not notebook'
uv sync --locked --extra gpu
uv run --no-sync pytest -m gpu
uv sync --locked --extra docs --extra tutorials --extra md
uv run --no-sync sphinx-build -W --keep-going -b html docs /tmp/nrss-xrd-html
uv run --no-sync python scripts/run_tutorials.py /tmp/nrss-xrd-lessons
uv run --no-sync python scripts/run_tutorials.py --check /tmp/nrss-xrd-check
uv run --no-sync python scripts/run_tutorials.py --refresh --lesson 02 /tmp/nrss-xrd-refresh
```

Use separate empty output directories for each notebook run. CUDA checks
require an allocated CUDA device. See [validation](docs/validation.rst)
for independent numerical controls and [tutorials](docs/tutorials.rst)
for editing and sharing notebooks. Git and the sdist carry the executed
lessons. Installed wheels and `tutorials.copy()` provide clean copies.

- Define sample and instrument geometry in `crystal.py`, `experiments.py`,
  `detector.py` and `texture.py`. Optical inputs and frame assignment live in
  `optics.py`, `optical_archive.py` and `assignments.py`.
- Start at `diffraction.py`, `layered_scattering.py` and `layered_scan.py`
  for preparation and dispatch. Device work uses `backends.py`. Preserve
  native array residency through the solver and explicitly convert results
  at the publication boundary in `results.py`.
- Keep public imports and signatures aligned with `NRSS_XRD.__all__` and
  [the API index](docs/api.rst). Keep independent analytic or explicit-sum
  controls in `tests/`. Document units, licenses and provenance for
  fixtures in `src/NRSS_XRD/data` and `tests`.
- Keep geometry and response fingerprints tied to their actual inputs,
  including ordered scan slots and the settings that define a route.
  Prepared results capture their inputs. Verify reuse and invalidation
  separately, and keep qualified recipe lookups scoped to their evidence.
- Cell vectors are columns in Å. Use Cartesian angular Å⁻¹ and
  `q = k_out - k_in` in `exp(-i q·r)`. The time convention is
  `exp(-i ωt)`, with passive `n = 1 - δ + iβ` and tabulated electron
  factors `f1 - i f2`. Document frame changes and preserve validity masks,
  observed probability mass and repeated energies on the integer scan axis.
