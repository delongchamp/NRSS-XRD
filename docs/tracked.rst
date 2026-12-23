Tracked scans and calibrated panels
====================================

Use Experiment.track_bragg with signed hkl, an explicit roll_zero_uvw datum and an optional plane_direction in lab XYZ. For each energy the detector arm rotates in the scattering plane. The sample pose aligns the selected signed reciprocal vector to the elastic transfer. The projection of the roll datum is parallel to s at each pose. Lengths use Å and angles use degrees.

For a beam along +z and a scattering plane directed toward +x, incident angle 0 with an x-polarized beam gives π. A +90 degree rotation gives σ. Outgoing analyzer labels are s and p with s defined by k_in × plane_direction and p by s × k_out. Use Beam(fields=...) for fixed Cartesian Jones vectors or Beam(coherency=...) for an explicitly averaged polarization. Complex Jones amplitudes refer to pure states or to the basis channels. Inaccessible observations are masked. Indexed F_crystal remains available.

The P3HT comparison command is scripts/check_p3ht.py. It uses the packet directory, built sites.yaml and a new output directory. It records both first- and second-order profiles for 0–40 degrees of optical tilt. This replay uses forward factors and disables the CIF displacements to match the historical controls. The default production experiment applies the CIF displacements and the finite-q correction.

The tracked CSV includes the two projected diagonal entries and a scalar control on the same elastic geometry. The scalar control is diffraction from orientationally averaged f for uniform three-dimensional averaging of each site response. Its amplitude uses the tensor trace divided by three with the π polarization factor applied separately. Incoherent averaging of oriented scattering would calculate intensities for the individual poses first.

DetectorPanel uses a physical reference point in millimetres, detector shape in (v, u), and pitch and pixel center in (u, v). Axes refer to lab XYZ. Its geometry method returns an elastic q vector for each ordered energy and fixed pixel, with exact solid angle and a separate validity mask. Fixed ROI masks preserve the pixel grid. The reciprocal_detector helper tests an explicitly supplied q ray against elastic closure.
