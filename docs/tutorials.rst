Installed tutorials
===================

Use ``pip install NRSS-XRD[tutorials,md]`` for the full CPU teaching environment. NumPy is selected by default. Copy the lessons into your own writable directory before executing them. The default examples generate their small fixtures locally.

.. code-block:: python

   from NRSS_XRD import tutorials

   print(tutorials.list())
   tutorials.copy("nrss-xrd-lessons")

The lessons cover the first signed structure factor, sulfur optics, pole and texture, signed scalar and Debye interference, thin-film panels, pgBTTT ensembles, coherence, layered fields, timing, and finite-repeat azimuth sampling. Set ``NRSS_XRD_BUILD_PACKET`` to the extracted build packet to include the supplied P3HT spectra and CIF. Set ``NRSS_XRD_PGBTTT_MODELS`` to the generated full q-profile archive to inspect the two sets of seeds. The training examples label their synthetic inputs and link to the maintained replay commands for exact packet fixtures.

Lesson 13 compares a statistical coherence length with whole-repeat sizing.
It includes a connected P3HT image choice, a bulk Gaussian map and a fixed
film scan across the critical angle.

Friedel pair exercises
----------------------

Start with lesson 03. Compare the signed intensities 4 and 0 with the equal-grain mean 2 and the mirror-cell result 1. Vary the population separately from the two site occupancies. Lesson 01 retains the signed sulfur tensors while averaging projected signals. Lessons 02 and 04 distinguish pole populations from fixed pixels. Lesson 05 combines the raw powers across signs and snapshots. Lesson 06 varies the side correlation and plots its scattering between Bragg orders. Lesson 07 demonstrates coherent paths within a grain and incoherent addition across reversed grain orientations. See :doc:`tracked` for the signed compatibility setting.

From the source checkout, ``scripts/run_tutorials.py`` runs the installed notebooks in fresh kernels. Each lesson writes labeled numerical products in its working directory. Add ``--html`` with nbconvert installed to save HTML too. Set ``NRSS_XRD_TUTORIAL_CUDA=1`` on a CUDA device to include CuPy in the layered, prepared-execution and split-sampling lessons.

.. autofunction:: NRSS_XRD.tutorials.list

.. autofunction:: NRSS_XRD.tutorials.copy

Lesson 10 compares a supplied population with an independently refined
continuous azimuth average. It includes a capped example, a shared lattice
moment cache and a balanced sulfur tensor edit.

Lesson 11 exports signed poles, integrates a polarized ring and compares
its explicit rays against the same fixed-panel samples. Lesson 12 works
through an ordered layered energy scan, rectangular footprint dose,
fixed and moving aperture sums and a bin-integrated peak fit.
