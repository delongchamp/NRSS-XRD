External scalar comparison
==========================

Dans_Diffraction
----------------

Create a CPU comparison environment with uv sync --locked --extra comparison. Run scripts/compare_dans_scalar.py with the packet reference/mcneill path and a new bulk output directory. The script sends the same tabulated optical values, occupancies and isotropic displacements to each solver. It compares both signs of the requested reflections, conjugating the complex result from the positive-phase convention. The CSV records the signed amplitudes, intensities and plane spacings without a fitted scale.

With ``--timings`` the comparison measures paired fresh-CIF and prepared runs that produce host complex amplitudes. The NRSS-XRD route materializes its labeled result, including mask and provenance. The Dans_Diffraction route returns its signed amplitude array. ``--backend cupy`` keeps Dans_Diffraction on its native CPU path while running NRSS-XRD on CUDA. The timings describe the supplied small scalar workloads.

VESTA and RIETAN-FP
--------------------

Open the same CIF in VESTA. Record the version, setting, origin choice and any change of cell basis. For the unique-c P3HT cells record the signed index transform if selecting a standardized setting. In Utilities, select Structure Factors and save the table with the selected radiation, wavelength, scattering table and displacement options. Preserve every reported signed index and d-spacing, and record the complex values or magnitude that the application exposes. Preserve the unmodified listing. Keep values excluded by the program's systematic absence rule identifiable in the comparison.

For Powder Diffraction Pattern, configure the RIETAN-FP executable and template in Preferences. Save the input and report settings for multiplicity, polarization, Lorentz factor, profile, occupancies, displacement and normalization. Record whether the supplied intensity is per order or summed over a family. Use a plane-spacing comparison if the matched scattering table is unavailable. The VESTA and RIETAN-FP exports are separate external qualification records.

The X12 return contains native VESTA 3.5.8 and RIETAN-FP 3.12 exports for five CIFs at 2475.0, 2477.5 and 2484.0 eV. ``read_vesta_factors`` returns signed representatives and their native complex amplitudes. The 0–100 display intensity includes the program's powder factors. ``read_rietan_reflections`` returns one record per indexed powder line with its native sign and integer ``Ical`` on the 0–100000 scale. Each reader preserves the source line number. The returned RIETAN-FP P3HT listings use the unique-b setting. Convert indices from the original unique-c setting by :math:`(h,k,l)\mapsto(-h-k,l,k)`. In geometries with distinct Friedel mates, the listing already gives the signed index.

Run ``scripts/compare_vesta_rietan.py`` with the extracted X12 return and a fresh bulk output directory. It compares the current scalar calculation with the original signed result and with VESTA weights reconstructed from the element-only native exports. It retains missing powder lines and distinguishes systematic absences from algebraically valid orders that lie outside the elastic range. It checks the normalized RIETAN-FP lines with explicit VESTA dispersion and the matching Lorentz-polarization factor. Using the fully polarized factor with these unpolarized listings gives a deliberately large residual.

The returned RIETAN-FP 3.12 automatic dispersion runs show sulfur imaginary corrections between 48.11 and 87.31 electrons at the three requested energies. A cubic interpolation across the abrupt sulfur edge reproduces those values within the recorded precision. Use the explicit shared-dispersion listings for powder intensity parity and the supplied forward factors for the signed scalar amplitude comparison. The automatic runs retain value for geometry and diagnosing the interpolation behavior of this build.

.. _VESTA utilities manual: https://www.jp-minerals.org/vesta/en/doc/VESTAch14.html

See the `VESTA utilities manual`_.
