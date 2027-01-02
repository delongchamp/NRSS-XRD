Texture, finite domains and reduction
======================================

Texture rotations map the crystal into the specimen. A fixed-panel experiment can also set a separate specimen-to-lab rotation. Beam fields stay in the lab. Texture accepts positive weighted rotations or scalar-first quaternions. The valid mask removes support by probability mass. Solved intensities retain the missing mass in the coverage coordinate.

Use Texture.spin or Texture.powder_2d for a declared specimen axis. Texture.fiber binds a signed crystal direction to a specimen direction and uses an explicit transverse datum. Texture.powder_3d integrates the two azimuths and the cosine of the polar angle. For inverse pole data, supply signed Cartesian directions for the film normal and below each its conditional azimuth samples. Give histogram weights as solid-angle probability masses. joint_tilt_directions uses the reciprocal metric and requires the branch for every paired tilt. Use Texture.pole_vectors to inspect forward pole directions and compare their sample-normal projections with inverse-pole inputs.

For tracked observations, roll_angles_deg gives a conditional population about each signed reflection pole in the tracked geometry. Intensity is averaged over the poses before normalization. I_from_mean_f gives diffraction from orientationally averaged f. I_raw gives the incoherent average of oriented scattering. The optional harmonic method uses nine evaluations for larger E1 roll grids. A shorter grid or a numerical cancellation failure uses explicit roll values. The mean Jones variables and the moment coordinates describe the reported conditional population.

FiniteDomain gives an exact complex repeat transform with the supplied origin and frame. Coherent translated copies multiply the motif amplitude before projection. PeakProfile gives separate isolated normalized peak envelopes in reciprocal volume. Finite bin ranges leave tails outside the reported area. The synthetic isotropic scalar reference is powder_debye.

Experiment.fixed_panel evaluates the same physical pixels across the ordered energy schedule. Outputs include signed center and corner q in lab angular Å⁻¹, a validity mask and raw analyzer-resolved intensities. Use reduce_panel once to apply solid angle, relative exposure, footprint, attenuation, PSF, detector efficiency and background. Retain the signal and the background-inclusive ROI result. The reduction reports weighted intensity in electron² sr. The calibration needed for measured counts is experiment specific.

For a point spread function, solve the full panel and pass the desired reporting ROI to reduce_panel. A cropped solve can be used when its support includes every illuminated input in the nonzero PSF footprint of the reporting pixels. An incomplete footprint raises an error. Detector masking and efficiency apply after the PSF, so modeled light can spread from a dead pixel into an active one. Beamstop shadows supply zero input. The physical panel edge uses zero padding, so a kernel can lose signal there. The result reports solid-angle coverage and PSF support coverage separately.

EnergySchedule.average_intensity integrates precomputed node intensities with explicit retained support mass. Use the flattened energy nodes to evaluate the geometry at each energy, then reshape the leading dimension to scan and node. straight_path_absorption gives a separate uniform-film reflection or transmission depth average. Use it only for the Born path model. The runnable panel example is examples/panel_texture.py.

The Dudenko control in scripts/check_p3ht_film.py uses the packet's reconstructed chloride dispersion and film attenuation for a 100 nm film at 0.8 and 1.6 degrees. It compares the direction of tracked changes with those in the packet's area-integrated panel, and checks the 020 and 002 visibility limits. The second sulfur response is an illustrative constant site factor. Quantitative TFSI predictions require measured data.
Polarized sectors
-----------------

Use ``Texture.pole_figure`` with the column-vector cell and signed indices.
The default preserves pole polarity. ``kind="uvw"`` selects the direct metric.
The result includes bin masses, solid angles, densities in multiples of random
distribution and missing probability. ``inverse_pole_vectors`` returns the
normal in each grain's crystal frame, and ``grain_preview`` exports a sample
of input rotations and weights. ``fold=True`` combines opposite hemispheres
for display and uses a random density of 1/(2π) per steradian.

``Experiment.powder`` accepts increasing radial edges in angular Å⁻¹ and
azimuth edges in radians, measured about the incident beam. Provide the
transverse azimuth reference and the texture in the Diffraction constructor.
The integral uses outgoing solid angle in vacuum. ``I_analyzed_integral``
has units electron² sr per coherent domain. ``I_analyzed`` is its solid-angle
mean. ``geometric_coverage`` describes the admitted part of the requested
bin and ``texture_coverage`` gives the independent probability of valid
grain poses. Empty support produces NaN. ``Experiment.powder_rays`` samples
differential power on an explicit list of directions. Both methods retain
each analyzer and chronological energy slot.

Finite-object power includes the complete complex phase sum. Use the same
domain and texture in both a powder request and a fixed panel. Resolved
bin integrals require independent refinement of radial and azimuth orders
and grain sampling. Lesson 07 exercises these APIs on an oblique example.
``PeakProfile.lab_bin_mass`` integrates isolated reciprocal envelopes over
finite Cartesian bins in the target frame, including clipped tails. The
Gaussian integral conditions on laboratory coordinates to resolve narrow
intersections with oblique bin edges. Each Cauchy term retains its rotated
principal axes. A subdivision limit raises RuntimeError with the affected
bin index and bounds.

Set ``lines=IsolatedLines(profile, support_Ainv, cells_per_domain=N)`` for
an intensity model of signed isolated orders. Optional ``total_cells``
sets the fixed material amount for independent domains. Each signed
reflection is counted once. The ideal reciprocal-volume weight is the
number of cells times the reciprocal unit-cell volume times the projected
squared motif factor at the order. The normalized 3D profile converts
that weight to differential electron² at an outgoing ray. A sector
integrates this quantity with ``q dq dphi / k**2`` and a panel uses
its planar solid-angle Jacobian. The omitted volume bound is per line.
The explicit finite-domain route resolves coherent overlap.

``PanelAperture`` defines a shared physical readout area with detector masks
and optional fractional pixel edges in local millimeters. Pass the same
aperture to ``Experiment.powder`` and the isolated-line
``Experiment.fixed_panel``. Powder bins use separate radial and azimuth
orders with intersection boundaries split analytically. Refine both
orders and the planar quadrature order for narrow peaks. Compare each
signed contribution and the total covered solid angle at matched physical
acceptance. Panel integrals retain per-order totals across the live mask.

Continuous out-of-plane powder
------------------------------

:class:`NRSS_XRD.LayeredPowder` uses a fixed laboratory beam and detector
rays with one ordered coherent region group per photon energy. An
:class:`NRSS_XRD.OOPRule` defines signed crystal poles and an independent
left rotation about the specimen surface normal. The continuous rule
uses solid-angle measure in ``cos(beta)`` and azimuth. The crystal datum
fixes the parent rotation gauge. Pole tilts rotate motif positions,
contrast tensors and finite repeats about the laboratory region origin.
The inner spin preserves depth only after choosing a parent pole.

Use :class:`NRSS_XRD.OOPConvergence` to request a Gaussian tilt distribution
with independently shaped conditional azimuth. Each row gives tilt width
in degrees and cosine and sine coefficients for the second azimuth
harmonic. The solver checks beta, azimuth, spin and a combined challenge
against the requested tolerance. It raises
:class:`NRSS_XRD.OOPConvergenceError` when the supplied grid cannot resolve
the requested output. Finite rule weights give a discrete population.

Pass laboratory Jones fields or coherency matrices. The result power axes
are distribution, ordered energy, ray, analyzer and incident state,
in electron². The cold request evaluates the full angular rule.
:meth:`NRSS_XRD.LayeredPowder.prepare_continuous` retains a basis for
texture edits at fixed polarization, or for varying both texture and
polarization if fields are omitted. Edits pass through the angular
checks on each call. A changed stack, energy, geometry or motif needs a
new request. Release prepared objects when finished. Independent grains
add in power. Circular and mixed states retain the polarized cross terms
of the complex Jones response.

:meth:`NRSS_XRD.PreparedAzimuth.run_populations` evaluates several finite
weight rows on shared substrate-normal spin nodes. Streaming and dense
reductions preserve the normalized measure of each row independently.
Check continuum accuracy for each density on independent angular grids.

Continuous in-plane specimen spin
---------------------------------

``Texture.powder_2d(n_spin, axis=...)`` uses exactly the supplied node
count. Omit the count to integrate uniform spin about a fixed specimen
axis. The default axis is the film normal ``(0, 0, 1)``. At grazing
incidence the beam and specimen axes differ. The beam, rays and analyzers
stay fixed in the laboratory. Each outer pose rotates with the entire
finite domain. The result averages powers at a common spin angle.

.. code-block:: python

   outer = xrd.Texture.from_inverse_poles(
       [b_star, -b_star], roll_deg=[0.0], crystal_datum=chain,
   )
   spin = xrd.Texture.powder_2d(base=outer, rtol=1e-8)
   job = xrd.Diffraction(
       crystal, materials, sites, {"Energies": [2465.0, 2477.6, 2465.0]},
       experiment=exposure, beam=beam, texture=spin, backend="auto",
   )
   data = job.run()[["I_analyzed", "I_raw", "valid"]]

Use a finite Born ``Experiment.powder_rays``, ``Experiment.fixed_panel`` or
``Experiment.powder``. ``base`` preserves signed poses, weights and valid
coverage. The default outer pose is identity. For one nonidentity pose use
``base_rotation``. The requested spin applies within each outer pole and
its validity mask. Refine the outer pole sampling and the detector aperture
quadrature separately. A finely spaced q trace can still show angular
aliasing when evaluated at a fixed small number of spin nodes.

Native analyzer and incident axes retain the original coordinate labels,
including duplicate energy slots on ``scan``. The finite domain keeps the
existing power normalization. Use its cell count only when a comparison
explicitly calls for power per cell. The repository's
``examples/continuous_powder.py`` executes both forms on the same rays.
