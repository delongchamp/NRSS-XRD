Analytic validation
===================

The signed scalar amplitude uses the phase :math:`\exp[-2\pi i (hx+ky+lz)]` for fractional coordinates. Lesson 03 compares both reflection signs against a two-site direct sum with complex weights. Independent controls also cover half-translation extinction, symmetry expansion at special sites and the reciprocal metric of a skewed cell.

The three-dimensional Debye average weights each intersite cross term by :math:`\sin(qr)/(qr)`. A complex two-site control resolves the interference at intermediate momenta as well as its value at zero. The fixture requires no downloaded inputs.

Use ``uv run --locked pytest -m 'not gpu'`` for the CPU test suite. The packet replay scripts take extracted input and output paths explicitly. A full replay requires the matching hashed study inputs.
