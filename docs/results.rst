Reading diffraction results
===========================

Select a scan
-------------

A ``scan`` slot records one acquisition in the requested order.
``energy_eV`` is a coordinate. For repeated energies, select the acquisition
with ``isel(scan=...)``. Use :func:`NRSS_XRD.select_energy` for a unique energy.
Geometry supplies ``ray``, ``reflection``, pixel ``v/u`` or
``q_bin/azimuth_bin``. Real fields or coherency matrices give an
``incident`` axis and projected results add ``analyzer``.
Tracked signed powers retain ``friedel_sign``.

Choose the measured quantity
----------------------------

* Signed amplitudes such as ``F_scalar`` and ``F_crystal`` are in electrons.
  Cartesian q is angular Å⁻¹ in its named frame. A complex tensor carries
  Cartesian output and input axes.
* ``I_raw`` and ``I_analyzed`` are powers in e². A fixed pixel reports the
  power density sampled at its ray unless the method integrates the footprint.
  Tracked ``I_raw`` mixes two sign powers by default.
* ``solid_angle_sr`` is a measure in steradians. Use ``reduce_panel``
  to integrate density over a pixel ROI. Already integrated quantities such
  as ``I_line_analyzed_integral`` and ``I_node_analyzed_integral`` are in
  e² sr and are summed over the relevant bins or weighted over nodes.
* A statistical window may report e² per window or e² per expected cell.
  Calibrated ``I_detector`` describes expected counts after exposure,
  signal corrections and readout background. A fit to the detector profile
  estimates a model area, separately from its observed area and missing width.

Retain coverage
---------------

Read the method's validity and support arrays before combining samples.
An unavailable ray or unsupported optical donor can contribute missing
probability mass. Keep these values masked and use a reduction that preserves
an all-missing result, such as ``.sum(..., min_count=1)`` where appropriate.
For a tracked reference ratio, normalize after sign and analyzer reductions
at one uniquely requested energy. A dark or unsupported reference produces
NaN.

Fixed panels, powder rays and tracked scans have different geometry and
polarization contracts. See :doc:`tracked`, :doc:`texture` and :doc:`layered`
for supported combinations. Fixed-stack DWBA describes a preview with fields
from the declared stack. The analytic examples in :doc:`validation` test
calculation conventions independently of experimental agreement.

Save and convert
----------------

A prepared solve returns :class:`NRSS_XRD.DiffractionResult` with backend-native
arrays. Call ``to_xarray()`` to get a labeled host Dataset. Use
``Diffraction.to_netcdf(path)`` and :func:`NRSS_XRD.read_netcdf` for complex
data round trips.
