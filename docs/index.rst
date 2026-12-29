NRSS-XRD
========

NRSS-XRD computes signed X-ray diffraction amplitudes from atomic structures and optical responses. It uses ångströms and electronvolts internally. Install the wheel with uv pip install and add the gpu extra for CUDA 13 systems with a compatible driver.

.. toctree::
   :maxdepth: 2

   optical_inputs
   validation
   tracked
   texture
   molecular
   layered
   coherence
   performance
   tutorials
   api

Quick start
-----------

Run examples/signed_dimer.py in the checkout or source distribution. A Diffraction object owns the state for one experiment. The geometry, site assignments and native spectra are separate inputs. Prepare a captured plan with prepare(), run it with run() and release the last result with release_runtime(). Set preserve_cache=False to release the captured plan too.

NRSS migration
--------------

Use atom positions and a material registry in place of a voxel grid. Site-local tensors and crystal poses describe orientation. The Energies property keeps scan order and duplicate values. EAngleRotation uses start, step and end in degrees and retains individual fields. Specify the observable through Experiment and get labelled results with the run lifecycle.
