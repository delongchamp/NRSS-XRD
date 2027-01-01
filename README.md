# NRSS-XRD

Why does a reflection disappear from a diffraction pattern? NRSS-XRD predicts
complex X-ray diffraction amplitudes and polarization-resolved powers from
atomic positions, site optical tensors and the measurement geometry.

## Predict a missing reflection

From a clean checkout, install the locked CPU environment with `uv sync --locked`.
Run the following in `uv run python` with Python 3.12–3.14.

```python
import numpy as np
from NRSS_XRD import Crystal, Diffraction, Experiment, Material, OpticalConstants

cell = [[8., 1.8, 0.7], [0., 6., 1.1], [0., 0., 5.]]
crystal = Crystal([[0., 0., 0.], [0.5, 0., 0.]], cell=cell, fractional=True)
scatterer = Material(1, "unit scatterer", OpticalConstants.constant(1.))
experiment = Experiment.structure_factors([[1, 0, 0], [2, 0, 0]], f0_mode="as_tabulated")
model = Diffraction(crystal, {1: scatterer}, dict.fromkeys(crystal.site_ids, 1),
                    {"Energies": [2500.]}, experiment=experiment)
power = model.run().I_raw.isel(scan=0)
np.testing.assert_allclose(power, [0., 4.], atol=1e-14)
print(power.values.round(12))  # [0. 4.] in electrons squared
```

![Two unit scatterers separated by half the direct a vector. Their amplitudes cancel at order 1 and add at order 2, yielding 0 and 4 electrons squared.](docs/images/missing-reflection.png)

[Lesson 01](src/NRSS_XRD/data/tutorials/01-missing-reflections.ipynb) works through
the phases and predicts what happens when one site loses occupancy.

## Choose the measurement

| To calculate | Start with |
| --- | --- |
| Signed factors at Miller indices or Cartesian q | `Experiment.structure_factors` or `Experiment.at_q` |
| Tracked peak spectra and Friedel populations | `Experiment.track_bragg` and the [tracked guide](docs/tracked.rst) |
| Fixed pixels and a solid-angle weighted ROI | `Experiment.fixed_panel` and `reduce_panel` |
| Powder sectors or a matched aperture | `Experiment.powder` and the [texture guide](docs/texture.rst) |
| Fixed-stack grazing films and ordered scans | `LayeredScattering` or `prepare_layered_scan` and the [layered guide](docs/layered.rst) |

## Open the tutorials

Browse the [21 lessons](docs/tutorials.rst) or copy clean notebooks to a
writable directory.

```bash
uv sync --locked --extra tutorials --extra md
uv run --no-sync python -c 'from NRSS_XRD import tutorials; tutorials.copy("nrss-xrd-lessons")'
```

The `tutorials` extra installs the libraries and execution tools. Use a
notebook frontend such as JupyterLab or VS Code to open the copied notebooks.
Lessons 08 and 19 also need the `md` extra. Start with the
[P3HT backbone tilt tutorial](src/NRSS_XRD/data/tutorials/18-p3ht-backbone-tilt.ipynb)
to go from a CIF and optical table to signed amplitudes and a spectrum.
Follow the linked chloride, N2200 snapshot, pgBTTT ensemble or layered film
lessons for those measurements. The bundled examples and their relative assets run offline on CPU. Lesson 21
computes a finite-domain grazing-exit strip for two detector pitches.
The [materials input guide](docs/materials_workflows.rst) describes how to
run the same lessons with independently supplied source files.
The [result guide](docs/results.rst) describes dimensions, units and masks.
See [AGENTS.md](AGENTS.md) for locked test, documentation and tutorial commands.
