Tutorials
=========

Start with an experiment question. Each lesson runs in an independent CPU
kernel. Lessons 08 and 19 use the molecular extra. Use the bundled
examples offline or supply local data for the materials workflows.

Copy clean notebooks from a locked checkout.

.. code-block:: bash

   uv sync --locked --extra tutorials --extra md
   uv run --no-sync python -c 'from NRSS_XRD import tutorials; tutorials.copy("nrss-xrd-lessons")'

Open the resulting directory in a notebook frontend such as JupyterLab or
VS Code. The tutorials extra provides plotting and kernel dependencies.

First experiments
-----------------

* `01 Why does one reflection disappear? <../src/NRSS_XRD/data/tutorials/01-missing-reflections.ipynb>`_
* `02 Which 50–50 average does a diffraction peak measure? <../src/NRSS_XRD/data/tutorials/02-friedel-pairs.ipynb>`_
* `03 What does sulfur-edge diffraction tell us about tilt? <../src/NRSS_XRD/data/tutorials/03-sulfur-edge-and-tilt.ipynb>`_
* `04 Why do a pixel and a tracked peak disagree? <../src/NRSS_XRD/data/tutorials/04-fixed-panel-and-moving-peaks.ipynb>`_

Orientation and integration
---------------------------

* `05 What remains free when a pole is fixed? <../src/NRSS_XRD/data/tutorials/05-poles-and-roll.ipynb>`_
* `06 How does a powder remember a distance? <../src/NRSS_XRD/data/tutorials/06-debye-powder-average.ipynb>`_
* `07 When do a sector and a panel measure the same power? <../src/NRSS_XRD/data/tutorials/07-powder-sectors-and-apertures.ipynb>`_

Structure and disorder
----------------------

* `08 How does the integration window affect an ion-position inference? <../src/NRSS_XRD/data/tutorials/08-pgbttt-ion-positions.ipynb>`_
* `09 Can equal ion loading produce different diffuse scattering? <../src/NRSS_XRD/data/tutorials/09-correlated-disorder.ipynb>`_
* `10 What changes when a crystallite ends one cell later? <../src/NRSS_XRD/data/tutorials/10-finite-crystal-cuts.ipynb>`_
* `11 Can a peak width identify a coherence model? <../src/NRSS_XRD/data/tutorials/11-coherence-windows.ipynb>`_

Films, measurement and computation
----------------------------------

* `12 Which feature comes from the optical fields? <../src/NRSS_XRD/data/tutorials/12-yoneda-enhancement.ipynb>`_
* `13 How can 257 angles miss an angular variation? <../src/NRSS_XRD/data/tutorials/13-azimuth-convergence.ipynb>`_
* `14 What changes during an ordered energy scan? <../src/NRSS_XRD/data/tutorials/14-layered-energy-scans.ipynb>`_
* `15 Can a window imitate a spectral change? <../src/NRSS_XRD/data/tutorials/15-detector-response-and-peak-area.ipynb>`_
* `16 What can I reuse after an optical edit? <../src/NRSS_XRD/data/tutorials/16-prepared-calculations.ipynb>`_

From measured optical inputs to diffraction
-------------------------------------------

* `17 What survives a Friedel average of chloride-loaded P3HT? <../src/NRSS_XRD/data/tutorials/17-p3ht-chloride.ipynb>`_
* `18 What does sulfur-edge diffraction tell us about P3HT backbone tilt? <../src/NRSS_XRD/data/tutorials/18-p3ht-backbone-tilt.ipynb>`_
* `19 Can an MD snapshot predict the reversal of N2200 anisotropy? <../src/NRSS_XRD/data/tutorials/19-n2200-from-md.ipynb>`_
* `20 Why can the predicted pgBTTT signal change sign twice? <../src/NRSS_XRD/data/tutorials/20-pgbttt-ensemble.ipynb>`_
* `21 What determines a grazing-exit peak? <../src/NRSS_XRD/data/tutorials/21-p3ht-dwba.ipynb>`_

Start with 18 for your own CIF and forward factors. See
:doc:`materials_workflows` for input formats and the CPU film model. The bundled cases
typically take tens of seconds per lesson on a single CPU thread. Keep the
relative ``assets/`` tree with a copied or moved notebook.

Execution and publication
-------------------------

From a checkout, use a fresh empty destination for every command.

.. code-block:: bash

   uv run --no-sync python scripts/run_tutorials.py /tmp/nrss-xrd-lessons
   uv run --no-sync python scripts/run_tutorials.py --check /tmp/nrss-xrd-check
   uv run --no-sync python scripts/run_tutorials.py --refresh --lesson 02 /tmp/nrss-xrd-refresh

Omit the selector to run every lesson. Repeat ``--lesson`` for multiple
selections. The runner places clean copies in ``input/`` and executed copies
with their declared assets in individual lesson directories. Optional ``--html`` requires nbconvert
in the same environment.

The checkout and source distribution contain the canonical executed notebooks.
Wheels and ``tutorials.copy()`` provide the same authored cells with empty
outputs. Use ``--refresh`` to update selected canonical files after successful
execution. The ``--check`` mode checks the saved content fingerprint, checks
sibling links, fingerprints declared assets and runs clean copies
without editing the source. Review
numeric checks and figures before committing refreshed output. For a dense
figure whose embedded raster is dropped in GitHub previews, tag the figure
cell ``dense-png`` and publish the PNG.

.. autofunction:: NRSS_XRD.tutorials.list

.. autofunction:: NRSS_XRD.tutorials.copy
