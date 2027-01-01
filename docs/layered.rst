Layered grazing diffraction
===========================

``LayerStack`` represents a lossless ambient, finite films in order of increasing depth, and a semi-infinite substrate. Laboratory Z points out of the sample. Bulk permittivity may be isotropic or uniaxial with its axis normal to the surface. Supply optical constants independently of the atomic response. The ``index_decrement`` quantity represents :math:`\delta+i\beta`, which the solver converts to :math:`n=1-\delta+i\beta` under the :math:`e^{-i\omega t}` convention. Elevations are in degrees measured from the surface. The solver uses the limiting propagation constant when the lossless normal wave number is exactly zero.

``LayeredScattering`` evaluates both incident and reciprocal exit fields. The Jones matrix uses outgoing surface s/p and incident surface s/p. Its four complex paths use a common laboratory origin and add coherently. Group regions in a tuple to keep interfering sites in distinct layers. Site positions must fit their assigned layers. ``ScatteringRegion.from_crystal`` can place compact finite repeats with a rigid rotation and translation. For a discrete contrast you supply the reduced electron contrast after subtracting the background represented by the bulk optical model. Use an explicit ``UniformCell`` to subtract a homogeneous parallelepiped analytically.

Use ``population`` or ``layered_panel`` to average independent grains or center depths after summing each grain's coherent paths and forming its intensity. ``layered_panel`` uses the physical panel rays, masks exits at or below the surface and reports specular reflectivity separately. Its outputs retain analyzed intensity, ``analyzer_basis_xyz`` and the incident field labels. The DWBA result already includes attenuation through the layer fields. Use ``straight_path_absorption`` when evaluating a separate Born model.

The default outgoing axes are the surface azimuthal s axis and :math:`\hat{k}_{out}\times s`. At normal exit the first axis is laboratory +y. Use ``analyzer_basis="scattering_plane"`` for a channel-by-channel comparison with the default Born panel, or supply the same laboratory reference vector to both solvers. The solvers project the reference transverse to each outgoing ray and report both resulting axes. Complex Jones amplitudes are rotated before each grain's intensity is averaged.

.. code-block:: python

   import numpy as np
   from NRSS_XRD import Beam, Crystal, FiniteDomain, Layer, LayerStack
   from NRSS_XRD import LayeredScattering, OpticalConstants, ScatteringRegion

   film = OpticalConstants(None, 4.2e-5 + 2e-6j, scope="bulk", quantity="index_decrement")
   stack = LayerStack(Layer("air"), [Layer("film", film, thickness_nm=80)], Layer("substrate"))
   crystal = Crystal([[0, 0, 0], [2, 0, 1]])
   repeat = FiniteDomain((3, 1, 1), np.diag([6., 4., 5.]))
   contrast = [1.4 + 0.1j, -0.8]
   grain = ScatteringRegion.from_crystal("film", crystal, contrast, domain=repeat, origin_A=[0, 0, -300])
   beam = Beam.grazing(1.6, "p")
   exit_elevation = np.deg2rad(np.array([0.45, 0.55, 0.70]))
   exit_rays = np.column_stack([np.cos(exit_elevation), np.zeros(3), np.sin(exit_elevation)])
   solver = LayeredScattering(stack, 2477.6, beam.k_in, exit_rays)
   paths = solver.jones(grain, return_paths=True)
   np.testing.assert_allclose(paths, solver.jones_momentum(grain), atol=1e-13)
   intensity = solver.intensity(paths.sum(axis=(-2, -1)), fields=beam.fields([0.]))
   print(intensity.sum(axis=1))
   scattering_plane = solver.intensity(paths.sum(axis=(-2, -1)), fields=beam.fields([0.]),
                                       analyzer_basis="scattering_plane")
   np.testing.assert_allclose(scattering_plane.sum(axis=1), intensity.sum(axis=1))

``scripts/check_layer_fields.py`` compares the sulfur and chlorine point-probe traces with the packet. ``scripts/check_p3ht_dwba.py`` compares Born, absorption and DWBA on the same finite Dudenko P3HT motifs and laboratory rays. Its sulfur factors and bulk optics are reconstructed inputs. The elastic factors are evaluated at (100). The analytical background accompanies each of the four lamellar repeats. Two tilt offsets and three depth centers form discrete populations in a 100 nm film. Run with ``--background-order 8`` for the discrete cell convergence control, or use ``--rolls 32 --panel-only`` to refine the angular rule while retaining analytical compensation. Pass the refined archive to ``--reference`` to compare the full panel and the 12°–20° exit window. ``scripts/check_p3ht_020.py`` covers a separate wide-angle kinematic geometry with finite repeats, sampled optics and explicit detector acceptance.

Exact incident phase reuse
--------------------------

``LayeredScattering`` and ``layered_panel`` accept the explicit trial option
``recipe="incident_reuse"``. For atoms in finite passive films, the trial
projects the incident s and p paths through each site's contrast tensor once
per ray block. It propagates the reciprocal paths from their respective film
interfaces and then contracts the exit polarization. The result retains the
same laboratory origin, signed phase, all four complex paths and independent
population weights as the sitewise reference.

The default is ``recipe="direct"``. Half spaces, over-budget workspaces and
allocation failures use sitewise evaluation. ``trial_workspace_bytes`` sets
the admission estimate for the trial. It defaults to 256 MiB. The native
solver's ``last_recipe`` identifies the most recent Jones route, including
any fallback. Crystal regions retain their immutable motif and repeat definition. The placed
site arrays are expanded on demand by ``materialize(max_bytes=...)``.

A qualified local Jones scope can be read using ``recipe="auto"`` with a
``recipe_registry`` on ``LayeredScattering``. A match requires the same
stack and response, sites, ray list and incident direction, output path
axes, workspace budget, backend, build and runtime. A missing or stale
entry uses the sitewise solver. Panels accept the same registry for exact Jones tiles. Their attributes
report the mix of actually executed routes. Full-panel qualification
requires timings at the full public panel boundary.

Finite repeats and azimuth sampling
-----------------------------------

``recipe="compact"`` evaluates exact coherent finite sums for each path,
including the complex normal momentum of oblique translations. It keeps
only the motif and the domain definition resident. Compare against
``recipe="translations"`` for bounded explicit repeats or ``recipe="direct"``
for the expanded sitewise reference. ``return_paths=True`` preserves both
incident and reciprocal path axes.

A prepared azimuth calculation models independent grains spinning about
lab Z from the motif's declared pose, with a fixed laboratory incident
field and a fixed detector. Use explicit azimuth nodes and nonnegative
weights. Each grain's finite domain and each motif site rotate with it.
Average the powers of distinct prepared poses using their population
fractions. A coherent sum of sites belongs in the motif itself.

.. code-block:: python

   with solver.prepare_azimuth(grain, optical_u=[-.04, 0, .04],
                               optical_v=np.linspace(.004, .015, 9),
                               optical_spins=49, coordinates="normal") as prepared:
       spins = 2*np.pi*(np.arange(129)+0.3)/129
       exact = prepared.run(spins, fields=beam.fields([0.]))
       sampled = prepared.run(spins, fields=beam.fields([0.]),
                              recipe="sparse", tolerance=1e-6)
       print(sampled.diagnostics)

Detector nodes are components of a forward outgoing unit vector.
``coordinates="normal"`` interpolates the depth-dependent part in each
exit polarization's complex normal momentum. Prepare a new table after
changing optics, energy, beam, rays, motif or the sampling grid. Domain
and population weights can change between runs. Grouped ``elastic_terms``
apply neutral-atom factors at the exact external momentum, relative to the
contrast supplied at ``elastic_reference_Ainv``.

``recipe="harmonic"`` reduces the power of the same optical interpolant
using signed, weighted discrete path-pair moments. This identity preserves
the intended angular quadrature. Optical interpolation and the quadrature
still require independent convergence checks. The sparse and harmonic
methods need an explicit tolerance. An out-of-support tile, a workspace
failure or a failed check uses exact evaluation and reports the reason.
Complex path requests also use exact evaluation. The prepared operation's
``recipe="auto"`` selects exact evaluation. Use the explicit methods to
measure table setup, edited solves and actual fallback costs.

Continuous azimuth and pixel observables
----------------------------------------

Use :meth:`NRSS_XRD.PreparedAzimuth.run` for known grain angles and population
weights. The solver retains nonuniform angles and averages intensities with
the field and detector fixed in lab XYZ. Use
:meth:`NRSS_XRD.PreparedAzimuth.average` for a smooth powder or a documented
periodic density. The callable receives radians about lab +Z. Declare a
finite Fourier bandwidth or the narrowest angular feature. For long coherent
domains, inspect the independent positional and optical checks in the
diagnostics. An unresolved grid raises
:class:`NRSS_XRD.AzimuthConvergenceError`. The ``max_nodes`` argument caps
the quadrature at each level. The diagnostics report empirical checks.

.. list-table::
   :header-rows: 1

   * - Request
     - Public method
   * - Known discrete grains
     - ``run(angles, weights=masses)``
   * - Smooth powder
     - ``average()`` or ``average(density, density_bandwidth=order)``
   * - Longer coherence or a narrow density
     - ``average(..., max_nodes=cap)`` with the observed positional history
   * - Small cuts or changed optical support
     - Direct evaluation
   * - Repeated tensor edits at fixed propagation
     - ``with_response(contrast)`` with an explicit ``LatticeMomentCache``
   * - Full fixed-grain centers
     - ``layered_panel``
   * - Integrated pixels or a clipped ROI
     - ``layered_pixel_integral`` with an explicit error budget

The sampled recipes check the chosen interpolant at the supplied positions.
For continuous averages the positional grids are checked first. Spin order
and each outgoing direction axis are changed independently at the accepted
positions. Exact evaluation is the fallback for optical failures. Sampling
results retain the power axes (ray, analyzer, incident state).

A cache belongs to the caller. It stores complex128 lattice path-pair
moments for a specific geometry, domain, angular grid and weights, optical
propagation, polarization projection, device and amplitude support. A new
response receives its own optical table and can use the same cached lattice
moments. For a pure surface s or p input and surface analyzers, the exact
projection leaves four propagation paths per output stream. Mixed coherency
or a rotated analyzer retains the full path system. Use ``cache.info()`` to
inspect the hit count and owned bytes. Use ``cache.release()`` to release its
arrays and ``prepared.release()`` to release an optical table.

The integral routine reports an upper-half-space area fraction and exact
clipped solid angle, plus integrated power in electron² sr. Its
``I_raw`` is the solid-angle mean. The ROI reducer applies the clipped
solid angle once and rejects unresolved active pixels. A nonzero
angular beamstop requires its own geometric integration rule.

The reviewed 257-position example used a shifted finite population whose
same-grid optical agreement was about one part in a billion. As a continuous
average its worst power residual was +0.47 of the independently resolved
channel peak at ``|q|`` = 0.39843 Å⁻¹. Lesson 13 includes a lightweight replay
and the command for the full fixture. For local exact selection use
``recipe="auto"`` and the verified build registry, if one exists. A missing
certificate, incompatible runtime or out-of-scope workload resolves to the
direct route. Registry changes are local to the candidate build job.
Bandwidth and divergence
------------------------

``IlluminationSchedule`` combines an ``EnergySchedule`` with incident tangent
angles in radians. Supply explicit joint energy and angle weights, or use the
Gaussian constructor for independent standard deviations. Its shortest-arc
rotation transports Jones vectors and coherencies to each incident direction.
``dose`` builds a chronological ledger of incident and intercepted weights
for a centered uniform rectangular footprint, with an explicit absorption
fraction and mass for absolute dose.

``prepare_layered_scan`` resolves the active nodes and an energy-dependent
population of ``ScatteringRegion`` objects on one physical panel.
Inspect ``preflight`` for native energies, weights and donor coverage before
calling ``run(backend="numpy")`` or ``run(backend="cupy")``. Choose
``missing="mask"`` to retain partial support and the missing node mass.
When ``pixel_integral=True``, an unresolved contributing footprint raises
an error. The labeled result preserves per-node geometry, individual
analyzer powers, solid-angle integrals and combined powers in chronological
scan order. Node averaging runs on the host after native scattering.

Pass ``propagation="born"`` for vacuum plane waves or
``propagation="straight"`` for coherent Beer attenuation in an isotropic
reflection stack. The latter applies half the summed incident and exit
optical path in the amplitude exponent at each occupied site. Groups of
regions keep their complex phase until projection. DWBA already includes
attenuation and reflection in its fields.

Supply ``dose_options`` to attach the chronological dose ledger. The model
integral uses illumination probabilities. The exposure integral multiplies
each physical footprint integral by intercepted illumination at the same
node. Intercepted illumination already includes the node probability.
``DetectorResponse`` adds fluorescence to source footprints, distributes
their signal through an optional PSF, applies node-specific efficiency and
throughput, accumulates the weighted nodes, and adds scan readout
background. A PSF uses zero outside the physical panel. Source pixels may
be outside the reporting ROI and at inactive readout locations. Absolute
counts require photon and reduced-power detector calibrations.

``reduce_peak_profile`` consumes a physical signed linecut as an array of
bin-integrated values. Fixed and predicted-center apertures return clipped
observed areas. A local Gaussian with affine background returns a separate
model area, centroid, FWHM, height and uncertainty. The fitted status checks
sampling across the observed peak core. Positive rescaling of all measured
bin integrals and their associated standard deviations preserves centroid,
FWHM and fit status. Report truncation and overlap flags with the estimated
areas. Lesson 14 shows the preflight,
ordered scan and peak fit from an installed wheel.
``reduce_scan_peak`` reduces one chosen scan and channel of the measured
detector response along panel columns. Supply physical signed bin edges
for the linecut and opt into the independent-bin approximation explicitly
when passing variance for bins correlated by detector response or rebinning.

``PreparedAzimuth.prepare_quadrature`` freezes the accepted weights and
shifted audit for a direct continuous average. Its ``run`` method repeats
the accepted angular grid with the original inputs. Prepare a fresh
quadrature for a new optical response, field, density or domain.

``PreparedAzimuthQuadrature.revalidate_response`` tests a proposed optical
edit on the accepted grid and additional independently shifted grids.
Supply the original density for a nonuniform snapshot. An unsafe proposal
triggers full direct refinement within the original cap. Use a new
propagation plan when the stack changes.

Elastic contrast and exact pixel batching
-----------------------------------------

Analytical uniform-cell subtraction
-----------------------------------

Pass ``uniform_cell`` to place the physical, occupied site factors against
a volume-normalized background of the same total electron tensor. Declare
the layer's optical mean separately in its permittivity.

.. code-block:: python

   import numpy as np
   from NRSS_XRD import ScatteringRegion, UniformCell

   # Cartesian coordinates measured from the corner of a local unit cell.
   edges = np.array([[8., 1., 0.], [0., 6., 0.], [0., 0., 5.]])
   cell = UniformCell(edges, center_A=edges.sum(axis=1)/2)
   region = ScatteringRegion(
       "film", [[1., 2., 3.], [4., 2., 3.]], [6., 16.],
       origin_A=[0., 0., -250.], occupancy=[1., .65], uniform_cell=cell,
   )

Each column is a cell edge in Å. The cell center uses the site's local
frame and both rotate with the region. An independently declared finite
domain can use different repeat vectors. For centered coordinates, give
``center_A=(0., 0., 0.)``. Crystal and CIF constructors require the same
explicit choice. Site counts and materialization refer to the physical
sites. Each copy of the uniform cell and each site must fit its assigned
homogeneous layer at every evaluated pose. Each Jones path uses the
actual complex signed vertical momentum and the same lateral origin.
The analytical integral uses the least attenuated corner of each path.

``ScatteringRegion`` and ``ScatteringRegion.from_crystal`` accept optional ``elastic_terms`` and ``elastic_reference_Ainv``. Each element maps to one real weight per site in the motif. The scalar addition is the site weight times the difference between the elastic form factor at the outgoing transfer magnitude and at the reference transfer. The supplied contrast includes its reference response. With ``UniformCell`` the dynamic elastic contribution also enters the same occupied uniform mean. Discrete contrasts instead carry any pre-subtracted background in the point factors. Compensating site weights can carry either sign. The solver combines the resulting amplitudes within each coherent group before forming power.

For a pixel request use ``recipe="compact_batch"`` to group the quadrature rays from separate unresolved footprints in one compact DWBA call. Each pixel keeps its own clipped solid angle, integration weights and convergence checks. ``PreparedLayeredScan.run`` applies this exact method before the node-dependent detector response. Pass ``recipe="auto"`` and a private ``recipe_registry`` to select a verified scope. The fallback for an automatic pixel request uses the existing compact integral path.

Physical momentum apertures
---------------------------

Pass a :class:`NRSS_XRD.RadialAperture` to
:func:`NRSS_XRD.prepare_layered_scan` to select an interval in the magnitude
of angular momentum transfer in Å⁻¹ before detector response. The default
``resolved`` method integrates outgoing intensity over the horizon-clipped
pixel/window intersection in electron² sr. It resolves curved boundaries and
retains the angular measure of pixels with a center below the horizon.
``fractional`` explicitly weights the center density by the intersection
solid angle. ``whole_pixel`` selects by accessible center and uses the
pixel's above-horizon solid angle. These methods converge to different
observables at finite pitch.

A moving window follows each illumination node. Supply both
``reference_energy_eV`` and ``reference_k_in`` to fix detector acceptance.
The window uses the detector coordinate convention with vacuum wavelength
and Cartesian unit rays. The scan separately reports the layer solver's
momentum in its ambient medium. A geometry snapshot contains full,
accepted and lost solid angles in sr, center availability, area residuals
and fractional weights. The aperture owns up to eight immutable cached
snapshots. Call ``release()`` when finished. A new detector, ROI, energy
or incident direction selects a new snapshot according to the aperture
frame.

Physical selection happens before the point-spread function. For an
already integrated readout, :func:`NRSS_XRD.reduce_scan_peak` accepts
``pixel_fraction`` with the explicit
``assume_uniform_within_pixel=True`` option. The reduction reports spectral
and, when calibrated, exposure coverage per bin and aperture. Planned
support follows the detector response from all required donors, including
the blur halo. The exposure fraction uses intercepted calibrated weights;
the spectral fraction uses illumination probability. Both retain missing
mass. Use ``complete_exposure_only=True`` to exclude incomplete bins.
Fit quality and exposure completeness are separate quantities.

Ordered energy and population blocks
------------------------------------

The explicit ``recipe="spectral_batch"`` in
:meth:`NRSS_XRD.PreparedLayeredScan.run` packs common detector rays across
ordered illumination nodes and coherent groups. ``energy_block`` defaults
to four nodes, ``pose_block`` to four groups, and ``ray_block`` to 256 rays.
The block uses complex128 modal solutions and amplitudes, float64 power
and the usual labeled host result. Site tensors, bulk permittivity, exact
depths and momentum are evaluated at the physical energy and incidence
of each slot. Nodes with repeated energies retain their order and weights.
The implementation accepts isotropic and surface-normal uniaxial
propagation layers. Jones paths add coherently within each region group
before projecting a pure or incoherent incident state. Each independent
grain contributes power with its stated probability.

Center and pixel-integrated scans use the native route on compatible ray
footprints. The solver records actual mode shapes, distinct energies, phase
shapes and upload sizes in its provenance. ``broadcast_optics=False``
repeats permittivity staging, and ``tile_order="ray_major"`` changes traversal
through center samples. Changing a layout may split the batch, retaining
its actual geometry. ``population_block`` in the Born panel's backend
options is an explicit pose tile size and defaults to the reference
single-pose route. Both paths retain the input lab analyzer, signed q
and the established output units.

The shipped ``examples/physical_apertures.py`` and
``examples/energy_texture_scan.py`` exercise the configured scan paths
against explicit physical models on either backend. They use illustrative
optical constants. See ``examples/powder_polarimetry.py`` for finite
polarization states and continuous orientation edits.
