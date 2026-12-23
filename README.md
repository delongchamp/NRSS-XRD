# NRSS-XRD

NRSS-XRD is a standalone Python project for tensor X-ray diffraction. It uses the object lifecycle of NRSS as a design reference at revision `609a68281037654c9b5c1d959d4a22ff17b1b631`. Development targets Python 3.12–3.14.

## Local installation

From a clean source checkout, install and run the CPU tests with `uv sync --locked` and `uv run --locked pytest -m 'not gpu and not notebook'`. For CUDA 13, use `uv sync --locked --extra gpu` to add CuPy and run the device tests with `uv run --locked pytest -m gpu`. Select the intended CUDA device with `CUDA_VISIBLE_DEVICES`.

The bootstrap target is `python -c 'import NRSS_XRD; print(NRSS_XRD.__version__)'` after installing the wheel.
