NRSS-XRD
========

Predict resonant X-ray diffraction from atom positions, site optical tensors
and experimental geometry. Start with :doc:`tutorials` or run the signed
two-site example in ``examples/signed_dimer.py``.

User guides
-----------

.. toctree::
   :maxdepth: 2

   tutorials
   materials_workflows
   results
   optical_inputs
   tracked
   texture
   molecular

Method reference
----------------

.. toctree::
   :maxdepth: 2

   layered
   coherence
   performance
   api

Validation and maintenance
--------------------------

.. toctree::
   :maxdepth: 2

   validation

NRSS migration
--------------

Use atom positions and a material registry in place of a voxel grid. Site-local
tensors and crystal poses describe orientation. The ``Energies`` property
keeps scan order and duplicate values. ``EAngleRotation`` uses start, step
and end in degrees and retains individual fields. Specify the observable
through ``Experiment`` and get labeled results with the run lifecycle.
