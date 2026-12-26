Molecular frames, ensembles and coherence
=========================================

Install ``NRSS-XRD[md]`` for molecular readers and topology-backed trajectories. The smaller ``chemistry`` extra reads standalone molecular structures through ASE. ``read_molecular_frames`` yields immutable frame snapshots with positions in Å, time in ps when available, and the simulation box as Cartesian columns. ``Crystal.from_file`` reads a selected frame when the rest of the trajectory metadata is unnecessary.

An XYZ file without a box describes a finite set of sites. An indexed reflection calculation requires a valid cell. GRO and topology-backed GROMACS coordinates are converted by their readers. Supply ``elements`` explicitly if the topology has no element identities. Set ``unwrap=True`` with a bonded topology to unwrap each frame by fragments. Unwrapping preserves the simulation box and makes fragments whole at each frame. Continuous trajectories across frame boundaries require a separate image-tracking model.

.. code-block:: python

   from NRSS_XRD import read_molecular_frames

   for snapshot in read_molecular_frames(
       "simulation.xtc", topology="bonded.pdb", frame_slice=slice(0, 10, 2), unwrap=True
   ):
       print(snapshot.index, snapshot.time_ps, snapshot.crystal.site_ids[0])

Independent populations
-----------------------

Use ``Ensemble(weights).intensity`` to take a probability-weighted sum after projection and squaring. Pass a Boolean support mask with the same shape as the intensities when some observations are unavailable. The function returns the retained probability mass next to each result. ``Ensemble.gram`` captures a Hermitian coefficient matrix across members sharing the same basis and returns its support. Reweight with :math:`c^\dagger Gc` when the coefficients change. For phase-registered groups use ``coherent_sum`` with one explicit phase per member.

Finite correlations
-------------------

``GaussianCoherence`` models real-space correlations in three principal directions. Set any length to infinity to preserve full coherence in that direction. ``partially_coherent_intensity`` accepts separate beam and specimen matrices. They must be Hermitian positive semidefinite with unit diagonals. Use the reciprocal quadrature for an independent convergence check with fixed scalar factors and a small finite domain. ``binary_occupation_intensity`` models a stationary binary chain with prescribed mean occupancy and valid lag-one correlation.

.. code-block:: python

   import numpy as np
   from NRSS_XRD import GaussianCoherence, partially_coherent_intensity

   positions = np.array([[0., 0., 0.], [4., 1., 0.]])
   factors = np.array([2.0 + 0.2j, 1.5 - 0.3j])
   q = np.array([0.25, 0.1, 0.])
   beam = GaussianCoherence([12., 8., np.inf])
   phased = factors * np.exp(-1j * (positions @ q))
   direct = partially_coherent_intensity(phased, beam=beam.matrix(positions))
   np.testing.assert_allclose(direct, beam.reciprocal_intensity(positions, factors, q))

Historical pgBTTT
-----------------

``scripts/check_pgbttt.py`` checks the supplied immutable packet and regenerates its original and conjugation-only traces. ``scripts/check_pgbttt_models.py`` uses the same cropped coordinates and energy lookups for finite signed amplitudes and three-dimensional Gaussian correlations. It records seed integrals, signed linecuts and a reproducible seed bootstrap. Both scripts write to an explicit directory outside the input packet. Sodium-only selection is preserved to isolate the model changes. The model tables use the requested energies and store the historical selections independently. Charge-state labels identify simulation snapshots. Experimental potentials and scan positions require the original measurements.

``scripts/check_pgbttt_mixtures.py`` finds pairs of disjoint state mixtures with the same normalized common-window spectrum and measures their difference in a held-out q interval. The original spectra retain their raw scales. The mixture weights describe each state's share of the signal at the reference energy. To obtain number weights divide by the corresponding raw state intensities at that energy and normalize again. ``forward_sweep`` batches explicit parameter rows, and ``weighted_residuals`` and ``sensitivity_rank`` compare predictions using the stated uncertainty and parameter scaling.

Signed scalar ensemble spectra
------------------------------

``Ensemble.signed_species_power`` combines independent finite members using one probability mass per member. Pass ordered member positions in Å, one zero-based species index per site, Cartesian q rows in Å⁻¹, and an energy-by-species array of electron factors. The host power axes are sign, q row and energy. The two signs use the same complex spectrum and distinct phases. Average their powers only when the experimental population calls for an equal signed mixture. Ask for the separate member amplitudes with ``return_amplitudes=True`` to audit weak or cancelling terms.

The pgBTTT held-out comparison script reads a CSV with ``energy_eV,q_Ainv,intensity,uncertainty,exposure_s,valid`` columns. It evaluates the chosen ion and state within common q and energy coverage. An explicit calibration scales model power into measured units. The output retains predictions, residuals and validity in a NetCDF dataset. Run the synthetic import and the model-only sensitivity sweep from the same checked model arrays.

.. code-block:: bash

   "$PY" /absolute/source/scripts/check_pgbttt_holdout.py /absolute/models /absolute/holdout
   "$PY" /absolute/source/scripts/check_pgbttt_holdout.py /absolute/models /absolute/comparison \
       --linecut /absolute/linecut.csv --ion cl --state end150 --calibrated-scale "$MODEL_SCALE"
