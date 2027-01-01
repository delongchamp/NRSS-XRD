Materials workflow inputs
=========================

Start with :doc:`tutorials` and lesson 18 for a structure-to-spectrum example.
The five lessons run small offline examples with synthetic input files. The
local commands below use independently supplied materials data. Keep the
input and output trees separate from the checkout.

Input conventions
-----------------

Read a CIF with its declared operators and unique setting. The example
uses reciprocal (100) for Cartesian x and direct [001] for z. Use
``Crystal.from_file`` for GRO snapshots with the molecular extra installed.
The GRO format uses nm, and the reader returns Å with direct cell vectors
in columns. Check species against the topology or atom names.
Compute the scattering vector as :math:`q=2\pi hA^{-1}` for row indices and
use :math:`\exp(-iq\cdot r)` for the site phases.

The notebook CSV has ``energy_eV`` and paired columns for each named axis
such as ``x_f1,x_f2,y_f1,y_f2,z_f1,z_f2``. Use strictly increasing energies,
electron units and nonnegative absorptive f2. The complex factor is
:math:`f_1-i f_2`. An anomalous correction requires a matching elastic
factor before use as a total. The source tilt donor uses 16 plus the
sulfur real correction. No additional finite-q correction is applied in
the paper-style projection. Interpolation stops at the input limits.
CIF parent labels specify which tensors are rotated. Rerun the signed
projection and inspect the raw pre-edge reference after replacing a file.

Local material calculations
---------------------------

From a checkout with the tutorial and molecular extras installed, run the
case-specific selector with a local donor root and a new output directory.

.. code-block:: bash

   uv run --no-sync python scripts/regenerate_materials_tutorials.py 18 /path/to/inputs /path/to/results-18

Use each selector with these relative files, preserving table headers.

* **17** uses ``P3HT_McNeill/P3HT_Dudenko.cif`` and
  ``pgBTTT_GIRXRD/inputs/Cl-_f1_f2.xlsx`` (sheet Cl-, energy and total forward
  f1 and f2 in A:C). The reconstruction adds the Gemmi ionic IT92
  q-dependent difference to the tabulated Cl proxy. The host uses neutral
  IT92, Cromer–Liberman corrections and an assumed isotropic 0.08 Å² host
  displacement. The output includes signed and shared-reference slab-corrected
  powers. Use both positive and negative orders in an asymmetric-site check.
  `Dudenko et al. (2012) <https://api.crossref.org/works/10.1002/anie.201205075>`__ and
  `Meli et al. data <https://datadryad.org/dataset/doi:10.5061/dryad.b8gtht7q0>`__.
* **18** uses ``P3HT_Tilt_Controls/coordinates/Kayunkid.cif`` and the
  corresponding ``rigid_20.cif``, ``adjusted_20.cif``, ``rigid_30.cif`` and
  ``adjusted_30.cif``. The ``data`` subdirectory contains
  ``P3HT_forward_factors.csv`` (energy, pairs for x/y/z then C/H total
  factors) and the named ``principal`` responses in ``p3ht.h5``. Supply
  ``P3HT_Dudenko.cif``, ``S_P3HT_Fig5_anomalous.csv`` and
  ``Fig7_calculated_spot_checks.csv`` under ``P3HT_McNeill``.
  The latter has energy and the digitized calculated values for 0°, 30°
  and 40° with unreadable entries missing. Keep Figure 6/7 observations on
  their independent original scales before deriving ratios.
  `Kayunkid et al. SI deposit record <https://api.figshare.com/v2/articles/2762989>`__ and
  `Freychet et al. (2022), Figures 5–7 <https://api.crossref.org/works/10.1039/D2MH00244B>`__.
* **19** uses one each of ``N2200/paper/*_anti.gro`` and
  ``N2200/paper/*_syn.gro``. In ``N2200/calc/optics.csv``, give energy,
  the sulfur anomalous and absorptive pairs along u/v/w, then C/H/N/O
  total pairs. In ``N2200/calc/points.csv``, give energy and parallel/
  perpendicular values in that order for the two reflections. The local
  generator computes all four signed tensors in blocks. The sector and
  observed-data scales are set independently by each reflection's
  pre-edge mean. Use actual observed energies for residuals.
  `Freychet et al. (2021), Figures 2–3 <https://pubmed.ncbi.nlm.nih.gov/33844538/>`__
  and `Karunasena et al. data <https://api.datacite.org/dois/10.5281/zenodo.14047170>`__.
* **20** uses both single-sheet XLSX tables and all P1 CIFs under
  ``pgBTTT_GIRXRD/inputs``. ``tables/factors.csv`` specifies ion, request_eV,
  table_eV, f1, f2, excel_row, workbook and sheet. The row selections are
  validated against the workbook. ``tables/structures.csv`` gives ion, state,
  seed, tilt_degrees, file, atoms and sha256 for each CIF. The exact source
  conventions use six states named end025 through end150. The exports preserve
  repeated donor energies and normalize after averaging across seeds.
  `Meli et al. data <https://datadryad.org/dataset/doi:10.5061/dryad.b8gtht7q0>`__.

P3HT film feasibility
---------------------

Use the local Dudenko CIF and the same total forward factor table as lesson
18. The GPU extra supplies CuPy. On an allocated CUDA device use

.. code-block:: bash

   uv run --no-sync python scripts/regenerate_p3ht_dwba.py /path/to/inputs /path/to/feasibility
   uv run --no-sync python scripts/regenerate_p3ht_dwba.py --controls /path/to/inputs /path/to/controls
   uv run --no-sync python scripts/regenerate_p3ht_dwba.py --convergence /path/to/inputs /path/to/convergence

The controls also read the independent optics and sulfur angular trace
under ``P3HT_Yoneda_test``. The feasibility run compares CuPy and NumPy
over small critical-angle and wide-angle patches at both pitches. The
controls check matched vacuum, Beer–Lambert, a deterministic film and the
reciprocal probe. The lesson runs an offline synthetic CPU calculation.
Detector-scale random-phase convergence and the production cube remain open.

The P3HT geometry assumes a smooth 100 nm film with the full crystal
number density on Si and a 30° optical tilt. A cosh fiber of concentration
24 has antipodal a* poles for edge-on and b* poles for face-on. The
coherence box lengths are 9, 1.7 and 3 nm as full lattice-face separations.
The solver subtracts the uniform cell reference once and uses independent
intensity averages over depths and poses. A change to the structure,
response, stack, geometry or sampling requires recomputation.
