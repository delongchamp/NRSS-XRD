Layered grazing diffraction
===========================

``LayerStack`` represents a lossless ambient, finite films in order of increasing depth, and a semi-infinite substrate. Laboratory Z points out of the sample. Bulk permittivity may be isotropic or uniaxial with its axis normal to the surface. Supply optical constants independently of the atomic response. The ``index_decrement`` quantity represents :math:`\delta+i\beta`, which the solver converts to :math:`n=1-\delta+i\beta` under the :math:`e^{-i\omega t}` convention. Elevations are in degrees measured from the surface. The solver uses the limiting propagation constant when the lossless normal wave number is exactly zero.

``LayeredScattering`` evaluates both incident and reciprocal exit fields. The Jones matrix uses outgoing surface s/p and incident surface s/p. Its four complex paths use a common laboratory origin and add coherently. Group regions in a tuple to keep interfering sites in distinct layers. Site positions must fit their assigned layers. ``ScatteringRegion.from_crystal`` can place finite repeats explicitly with a rigid rotation and translation. You supply the reduced electron contrast after subtracting the background represented by the bulk optical model.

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

``scripts/check_layer_fields.py`` compares the sulfur and chlorine point-probe traces with the packet. ``scripts/check_p3ht_dwba.py`` compares Born, absorption and DWBA on the same finite Dudenko P3HT motifs and laboratory rays. Its sulfur factors and bulk optics are reconstructed inputs. The elastic factors are evaluated at (100), and a quadrature of negative contrast supplies the uniform motif background. The domain spans four lamellar repeats. The two tilt offsets and three depth centers are discrete populations in a 100 nm film. The example uses 16 rolls and order 8 per cell axis. Run with ``--rolls 32 --background-order 10 --panel-only`` to produce a finer reference, then pass its archive to ``--reference`` to test the full panel and the 12°–20° exit window. This convergence applies to the supplied fixture. ``scripts/check_p3ht_020.py`` evaluates a separate wide-angle kinematic geometry with finite repeats, sampled optics and explicit detector acceptance.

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
any fallback. Crystal regions retain their immutable motif and repeat
definition in addition to the placed site arrays.

A qualified local Jones scope can be read using ``recipe="auto"`` with a
``recipe_registry`` on ``LayeredScattering``. A match requires the same
stack and response, sites, ray list and incident direction, output path
axes, workspace budget, backend, build and runtime. A missing or stale
entry uses the sitewise solver. Full panel execution uses the explicit
recipe argument and has its own measurement scope.
