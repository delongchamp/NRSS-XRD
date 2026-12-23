Installed tutorials
===================

Use ``pip install NRSS-XRD[tutorials,md,comparison]`` for the full CPU teaching environment. NumPy is selected by default. Copy the lessons into your own writable directory before executing them. The default examples generate their small fixtures locally.

.. code-block:: python

   from NRSS_XRD import tutorials

   print(tutorials.list())
   tutorials.copy("nrss-xrd-lessons")

The lessons cover the first signed structure factor, sulfur optics, pole and texture, external scalar comparison, thin-film panels, pgBTTT ensembles, coherence, layered fields, and timing. Set ``NRSS_XRD_BUILD_PACKET`` to the extracted build packet to include the supplied P3HT spectra and CIF. Set ``NRSS_XRD_X12_RETURN`` to the extracted comparison return to read the supplied CIF and vendor files. Set ``NRSS_XRD_PGBTTT_MODELS`` to the generated full q-profile archive to inspect the two sets of seeds. The training examples label their synthetic inputs and link to the maintained replay commands for exact packet fixtures.

From the source checkout, ``scripts/run_tutorials.py`` runs the installed notebooks in fresh kernels. Each lesson writes labeled numerical products in its working directory. Add ``--html`` with nbconvert installed to save HTML too. Set ``NRSS_XRD_TUTORIAL_CUDA=1`` on a CUDA device to include CuPy in the layered and prepared-execution lessons.

.. autofunction:: NRSS_XRD.tutorials.list

.. autofunction:: NRSS_XRD.tutorials.copy
