External scalar comparison
==========================

Dans_Diffraction
----------------

Create a CPU comparison environment with uv sync --locked --extra comparison. Run scripts/compare_dans_scalar.py with the packet reference/mcneill path and a new bulk output directory. The script sends the same tabulated optical values, occupancies and isotropic displacements to each solver. It compares both signs of the requested reflections, conjugating the complex result from the positive-phase convention. The CSV records the signed amplitudes, intensities and plane spacings without a fitted scale.

VESTA and RIETAN-FP
--------------------

Open the same CIF in VESTA. Record the version, setting, origin choice and any change of cell basis. For the unique-c P3HT cells record the signed index transform if selecting a standardized setting. In Utilities, select Structure Factors and save the table with the selected radiation, wavelength, scattering table and displacement options. Preserve every reported signed index and d-spacing, and record the complex values or magnitude that the application exposes. Preserve the unmodified listing. Keep values excluded by the program's systematic absence rule identifiable in the comparison.

For Powder Diffraction Pattern, configure the RIETAN-FP executable and template in Preferences. Save the input and report settings for multiplicity, polarization, Lorentz factor, profile, occupancies, displacement and normalization. Record whether the supplied intensity is per order or summed over a family. Use a plane-spacing comparison if the matched scattering table is unavailable. The VESTA and RIETAN-FP exports are separate external qualification records.

.. _VESTA utilities manual: https://www.jp-minerals.org/vesta/en/doc/VESTAch14.html

See the `VESTA utilities manual`_.
