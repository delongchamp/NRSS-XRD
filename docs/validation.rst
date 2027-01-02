Analytic validation
===================

The signed scalar amplitude uses the phase :math:`\exp[-2\pi i (hx+ky+lz)]` for fractional coordinates. Lesson 02 compares both reflection signs against a two-site direct sum with complex weights. Independent controls also cover half-translation extinction, symmetry expansion at special sites and the reciprocal metric of a skewed cell.

The three-dimensional Debye average weights each intersite cross term by :math:`\sin(qr)/(qr)`. A complex two-site control resolves the interference at intermediate momenta as well as its value at zero. The fixture requires no downloaded inputs.

Use ``uv run --locked pytest -m 'not gpu'`` for the CPU test suite. The packet replay scripts take extracted input and output paths explicitly. A full replay requires the matching hashed study inputs.

Materials notebooks
-------------------

Use the clean runner in :doc:`tutorials` to verify the saved code, assets
and figures. Each materials lesson includes an independent calculation or
explicit limit at the point where it introduces a new observable. In lesson
21 the equality of strip power at both pitches follows from a common ray set.
The source-input run checks finer vertical quadrature and integrates each
clipped pixel independently. These checks cover the ideal fiber and fixed
whole-cell termination on its specified detector strip.

Local alpha workflow changes
----------------------------

The signed isolated-line mode is explicit. Existing finite objects continue
to add registered site amplitudes coherently. An isolated profile returns an
independent-domain power density with its units, omitted-volume bound and
normalization. A panel aperture can be shared with the outgoing-angle sector
integral. Pass a panel tolerance and maximum order on ``IsolatedLines`` to
request refinement and an explicit unresolved error.

The ordered layered scan can now keep the physical model, intercepted photon
weights and detector counts in one labeled result. Set the propagation and
response explicitly to reproduce a measurement definition. The response acts
on node-wise footprint integrals before summing the exposures. The reducer
retains invalid fit flags and raw areas for incompletely measured windows.
Dynamic elastic corrections use the region's reference q and independently
specified element weights. The default optical contrast is still the supplied
pre-subtracted site tensor.

Alpha scope
-----------

The bulk Born checks cover exact sums, truncation bounds and polarization
under the specified statistical models. Fixed-stack DWBA remains a preview.
The broader SP2 scientific review remains open, including continuous
two-chart integration and general connected terminations. The numerical
tests do not establish experimental agreement or general Maxwell validation.

Continuous in-plane Born controls
---------------------------------

The continuous-spin tests compare analyzer powers against a scalar dimer
with the Bessel J₀ cross term and against independently staggered,
explicit rotations of a skew repeat domain. The controls include a tilted
specimen, signed outer poses, mixed incident polarization, fixed and
rotating tensor frames, incomplete coverage, finite detector bins and
serialization with repeated energy slots. CUDA tests compare the positive
Bessel order ladder against SciPy and execute all three methods on the
device. The tests exercise strict device admission and complete CPU
recovery after a CUDA allocation failure.
