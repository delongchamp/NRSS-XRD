Tracked scans and calibrated panels
====================================

Use Experiment.track_bragg with signed hkl, an explicit roll_zero_uvw datum and an optional plane_direction in lab XYZ. For each energy the detector arm rotates in the scattering plane. The sample pose aligns the selected signed reciprocal vector to the elastic transfer. The projection of the roll datum is parallel to s at each pose. Lengths use Å and angles use degrees.

For a beam along +z and a scattering plane directed toward +x, incident angle 0 with an x-polarized beam gives π. A +90 degree rotation gives σ. The default outgoing analyzer labels are s and p with s defined by k_in × plane_direction and p by s × k_out. Use ``analyzer_basis="surface"`` for surface-relative axes or pass a real laboratory vector to define the first transverse axis. A parallel reference uses the least-aligned laboratory coordinate axis as its fallback. The result includes ``analyzer_basis_xyz`` and the canonical ``incoming_basis_xyz``. Use Beam(fields=...) for fixed Cartesian Jones vectors or Beam(coherency=...) for an explicitly averaged polarization. Complex Jones amplitudes refer to pure states or to the basis channels. Inaccessible observations are masked. Indexed F_crystal remains available.

The P3HT comparison command is scripts/check_p3ht.py. It uses the packet directory, built sites.yaml and a new output directory. It records both first- and second-order profiles for 0–40 degrees of optical tilt. This replay uses forward factors and disables the CIF displacements to match the historical controls. The default production experiment applies the CIF displacements and the finite-q correction.

The tracked CSV includes the two projected diagonal entries and a scalar control on the same elastic geometry. The scalar control is diffraction from orientationally averaged f for uniform three-dimensional averaging of each site response. Its amplitude uses the tensor trace divided by three with the π polarization factor applied separately. Incoherent averaging of oriented scattering would calculate intensities for the individual poses first.

DetectorPanel uses a physical reference point in millimetres, detector shape in (v, u), and pitch and pixel center in (u, v). Axes refer to lab XYZ. Its geometry method returns an elastic q vector for each ordered energy and fixed pixel, with exact solid angle and separate illumination, detector response, and ROI masks. Fixed ROI masks preserve the pixel grid. Fixed Born panels default to the scattering plane at each ray, with the least-aligned laboratory axis defining the plane datum at collinear rays. The reciprocal_detector helper tests an explicitly supplied q ray against elastic closure.

Friedel pairs and signed scans
------------------------------

For a tracked peak the default population is 50:50. This is a specimen assumption. One orientation brings the first listed Miller index to the outgoing ray, and the other orientation brings its negative there. They use the same laboratory incident field. Reverse all three indices to construct a mate. Retain each complex optical response and reverse the spatial phase. Apply the roll distribution about each signed pole, project the tensor into the analyzer channels and then mix the powers.

.. code-block:: python

   # sim has a unit cell, materials, a beam and the requested reference energy.
   sim.experiment = Experiment.track_bragg(
       [[1, 0, 0], [2, 0, 0]], roll_zero_uvw=[0, 0, 1],
       normalize_at_eV=2477.6,
   )
   ds = sim.run()
   first_order = ds.I_raw.isel(reflection=0)
   opposite_only = ds.I_signed.sel(friedel_sign=-1)
   # Change the relative populations or request single-crystal rows.
   biased = Experiment.track_bragg([1, 0, 0], roll_zero_uvw=[0, 0, 1], friedel_weight=0.75)
   one = Experiment.track_bragg([1, 0, 0], roll_zero_uvw=[0, 0, 1], friedel_weight=None)

With ``friedel_weight=w``, the listed orientation has mass w and the opposite has mass 1-w. A negative first index reverses that convention. A list containing a duplicate or both mates emits a warning and keeps the first representative once. There is no extra multiplicity. Distinct orders and distinct pairs of equal d-spacing remain separate. The same w and conditional roll weights apply to each requested order. For unrelated pole families choose consistent representatives, or set up separate measurements with appropriate populations.

**Migration from G7.** Set ``friedel_weight=None`` to preserve the original signed output and cost, including explicit lists with both signs. Pairing evaluates two poses per unique pair, even at w=0 or 1. This keeps both signed diagnostics accessible. Labels and signal semantics change in paired mode.

* ``I_raw`` and ``I_analyzed`` are weighted powers. ``I_norm`` divides the mixed power by the mixed reference. Inaccessible observations and nonpositive reference denominators are masked.
* ``I_signed`` and ``I_analyzed_signed`` store unweighted powers. The ``friedel_sign`` axis follows ``reflection``, and its labels are +1 and -1 relative to the listed h, k, l. ``friedel_probability`` records the two masses. The run configuration records the representative indices, mode, roll datum and weight.
* Complex amplitudes, Jones quantities, crystal q and rotation matrices retain both signs. Lab q, the outgoing ray, analyzer basis, d-spacing and validity are common. No phase is assigned to the intensity mixture. For multi-roll runs ``I_from_mean_f`` mixes the two per-sign diagnostics after the separate amplitude averages over roll.
* ``structure_factors`` and ``at_q`` preserve the exact requested indices and wavevectors. A fixed detector or DWBA solver uses the supplied grain population. Put both orientations in that population if appropriate. A 2D spin around the film normal preserves a preferred polarity. An already complete distribution needs no extra sign average.

Lesson 03 demonstrates a bright and dark pair, a mirror cell and unequal up and down grain populations. Lesson 06 shows the additional variance of random or correlated occupations.
