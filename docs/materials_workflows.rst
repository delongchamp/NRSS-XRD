Materials workflow inputs
=========================

Start with :doc:`tutorials` and lesson 18 for a structure-to-spectrum example.
Lessons 17–21 bundle independent synthetic fixtures in their relative
``assets/`` directories. The code cells read these files and calculate new
results on CPU. Figures and observations that depend on source data require
the corresponding local inputs.

Read a CIF with its declared operators and setting. Lessons 17, 18 and 21
align x with reciprocal (100) and z with [001]. The GRO format uses nm
and the MD reader returns Å, with direct cell vectors in columns.
Compute :math:`q=2\pi hA^{-1}` for a row of indices and use
:math:`\exp(-iq\cdot r)` for each site. Give energies in eV, factors in
electrons and nonnegative absorptive terms. Site amplitudes use
:math:`f_1-i f_2`. If the table contains real anomalous corrections, add
the elastic baseline specified in the lesson before passing total factors.

Run with local source inputs
----------------------------

Use Python 3.12 and the ``tutorials`` extra. Install ``md`` as well for lesson
19. Copy the notebooks as described in :doc:`tutorials`, then replace the
entire ``assets/NN/`` directory for the selected case in your working copy.
Keep the relative names, column schemas and pre-edge and scan conventions
shown in the notebook. Set the corresponding values in ``settings.json``
or in the structured manifest for 18. Hash each staged input, including
settings and any linked figure, into ``manifest.json``. Lessons 17 and
19–21 use a JSON mapping from relative path to SHA-256. Lesson 18 nests
this mapping under ``sha256`` and includes a description in ``label``.

A copied lesson is a writable working document. Start its kernel in the
notebook directory or run it with the tutorial environment's command-line
executor. Use a fresh output basename.

.. code-block:: bash

   jupyter execute --timeout=600 --output='{notebook_name}-executed' 18-p3ht-backbone-tilt.ipynb

* **17** uses ``cell.cif`` from model 2 of Dudenko et al., SI section 5.
  Export the fractional sites and listed symmetry, using unit occupancies
  and no source displacements. ``chloride.xlsx`` is the single worksheet
  ``Cl-`` with energy, total forward f1 and f2 in A:C. The Meli et al.
  pgBTTT donor supplies the illustrative chloride correction. The loaded
  P3HT model is an independent calculation. For the source motif, specify
  100 expanded sites, S1/C1/C2/C3/C4 as ring parents and .8 ion per cell.
  The notebook adds the ionic IT92 finite-q correction and an assumed
  isotropic host displacement.
  `Structure <https://api.crossref.org/works/10.1002/anie.201205075>`__ ·
  `Meli et al. data <https://datadryad.org/dataset/doi:10.5061/dryad.b8gtht7q0>`__.
* **18** reads ``coordinates/Kayunkid.cif`` from the SI SHELX listing,
  ``coordinates/Dudenko.cif``, and the independently checked geometry
  endpoints ``rigid_20.cif``, ``adjusted_20.cif``, ``rigid_30.cif`` and
  ``adjusted_30.cif`` in the same directory. Preserve the parent site order,
  pivot, space-group operations and 25-site asymmetry assumed in the torsion
  section. The ``data/`` directory contains ``S_P3HT_Fig5_anomalous.csv``
  with anomalous and absorptive pairs for x/y/z and
  ``P3HT_forward_factors.csv`` with the matching total pairs for S x/y/z
  and C/H. Digitize the calculated 0°, 30° and 40° markers on the left scale
  of Figure 7 for ``Fig7_calculated_spot_checks.csv``, preserving unreadable
  entries as missing. For ``experiment.csv`` use the right scale of Figure
  7 for parallel observations and the Figure 6 scale for perpendicular observations. Preserve their
  independent original scales and mark the graphical precision. Use the
  named principal responses in ``p3ht.h5`` and matching ``sites.yaml`` for
  the archive round trip. In ``torsion_increments.csv`` use an explicit
  target tilt and the six ordered bond increments in degrees.
  `Kayunkid et al. SI <https://acs.figshare.com/articles/2762989>`__ ·
  `Freychet et al. (2022), Figures 5–7 <https://api.crossref.org/works/10.1039/D2MH00244B>`__.
* **19** uses the raw Karunasena snapshots ``Form_1_Alpha_PR20ns_anti.gro``
  and ``Form_1_Alpha_PR20ns_syn.gro`` (stage them as ``anti.gro`` and
  ``syn.gro``). The source cells have 71,190 sites each. The paper (100)
  and (001) orders map to signed 003 and 10 0 0 in those snapshots.
  ``optics.csv`` uses ``E_eV``, sulfur anomalous and absorptive pairs
  along u/v/w from Figure 3 and tabulated C/H/N/O total factors, with
  shape-preserving interpolation in the reconstruction. The source
  configuration samples every fifth row. In ``points.csv`` place the
  Figure 2 parallel and perpendicular symbols for each order on the
  corresponding scale in the notebook. The graphics supply approximate
  energies and powers, including overlaps.
  `Freychet et al. (2021), Figures 2–3 <https://pubmed.ncbi.nlm.nih.gov/33844538/>`__ ·
  `Karunasena et al. data <https://zenodo.org/records/14047170>`__.
* **20** uses the two single-sheet XLSX workbooks and fully expanded P1
  CIFs below ``inputs/``. ``tables/factors.csv`` specifies ion, request_eV,
  table_eV, f1, f2, excel_row, workbook and sheet. Keep repeated selections.
  ``tables/structures.csv`` gives ion, state, seed, tilt_degrees, file,
  atoms and sha256 for every snapshot. The source case uses 24 chloride
  and 23 perchlorate seeds for each state end025 through end150. The
  notebook applies the inclusive sulfur projection crop, rewraps sites,
  rotates them and records the retained K omissions. The worked ensemble
  compares three estimators on common inputs. `Meli et al. data
  <https://datadryad.org/dataset/doi:10.5061/dryad.b8gtht7q0>`__.
* **21** uses ``P3HT_Dudenko.cif`` and the ``P3HT_forward_factors.csv``
  layout from 18, with the Dudenko structure from 17. The demonstrated
  source settings are 100 atoms per motif, 5 × 2 × 4 whole cells,
  64 spins per pole, 32 Gauss depth nodes, and refinement enabled.
  The source lesson runs in about two minutes on one CPU thread.
  `Dudenko et al. <https://api.crossref.org/works/10.1002/anie.201205075>`__ ·
  `Freychet et al. (2022), Figure 5 <https://api.crossref.org/works/10.1039/D2MH00244B>`__.

When source artwork is available, stage the matching figure in the
relative path referenced by the notebook, with the source coordinates,
view and units in its caption. A large public notebook can keep the
analyses unchanged while substituting synthetic coordinates, optics and
observations. Update the data description and captions when changing inputs.

Finite P3HT film
----------------

Lesson 21 uses ideal edge-on and face-on fibers, a finite smooth 100 nm
film on silicon, and a fixed complete-cell termination. The reciprocal
field probe compares the film and matching vacuum stack. The diffraction
then performs a joint depth and spin average and integrates a shared set
of rays into 75 µm and 172 µm detector rows. Integrated row powers retain
the accepted solid angle. Cell-normalized row means divide by that angle.
The 2 × 6 common-grid rule has checks against finer vertical sampling
and independent per-pixel integration for the source configuration.

The historical replay scripts in ``scripts/`` provide independent
comparisons, including a separate random-registration film model.
The tutorial uses its own public calls. Detector-scale random-registration
convergence and a larger multi-view sweep remain separate research work.
