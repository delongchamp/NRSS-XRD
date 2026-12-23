Crystal and optical inputs
==========================

Coordinates and factors
-----------------------

Crystal.from_arrays accepts Cartesian positions in ångströms or nanometres and optional Cartesian displacement covariances in Å². Cell vectors are columns. With fractional=True, positions are dimensionless fractions of those vectors. Signed reciprocal coordinates use angular Å⁻¹ and the phase exp(−i q·r) where q = k_out − k_in. The time convention is exp(−i ωt), and a passive bulk index uses n = 1 − δ + i β.

CIF imports retain source fractional positions and use validated space-group operations. Each expanded site has a stable label. The expansion audit records equivalent operations on special sites and the source digest. Tensor assignments can give a proper local-to-crystal rotation per site. The calculation applies that rotation before the CIF operation. A tensor on a special position must satisfy the site stabilizer.

OpticalConstants.from_table accepts electron factors stored as f1 and f2. The reduced complex factor is f1 − i f2. With f0_mode="finite_q", a forward-total table receives f0(q) − f0(0) and an anomalous correction receives f0(q). Custom factors enter directly. Use f0_mode="as_tabulated" for an explicitly labelled forward-table comparison.

Archive schema version 2
------------------------

An archive can contain several named variants. Each response lives at /variants/<variant>/responses/<response>. Native values use the strictly increasing energy_eV grid. Dataset valid_intervals_eV stores disjoint closed intervals and valid_nodes masks untrusted rows. The energy_offset_eV attribute maps nominal row energies to calibrated energies. The reader can intersect response and variant windows. Linear interpolation only uses adjacent live donors within a window.

Supported value pairs are f1/f2 or fp/fpp in electrons, and delta/beta or chi_real/chi_imag in dimensionless bulk units. Use one scalar column, parallel/perpendicular, three principal axes or six symmetric elements in xx, xy, xz, yy, yz, zz order. A uniaxial response can carry an orientation vector. Attributes describe scope, representation, frame and normalization. Variant and response selection is explicit when more than one choice is available.

The helper write_archive accepts a nested mapping of variants to named responses. Pass metadata alongside the values and keep raw scans and processing records in the source archive. The copy_archive helper preserves opaque metadata byte for byte. The typed reader also supports the draft v2 P3HT inputs.

Legacy optical views
--------------------

OpticalConstants.from_hdf5 also reads Gann-style and v1 dielectric views. The columns are isotropic, extraordinary and ordinary. The reader preserves the isotropic column, orientation values and orientation attributes as metadata. An unsupported gap, masked node or a tensor that cannot be represented as uniaxial causes the legacy file export to fail. Legacy views use only their declared support interval. A compatible bulk response can export NRSS dictionary rows ordered as delta_par, beta_par, delta_perp, beta_perp.

Site binding
------------

SiteMap maps stable site IDs to positive integer material IDs. Separate site rotations can share a single material response. Diffraction.from_files resolves the versioned YAML sidecar beside the supplied optical archive and CIF. Parent bindings apply to all CIF mates, and scalar defaults can supply sites by element. Bulk index responses require a separate background model.

Shared chemical frame recipes
-----------------------------

Use topology_frame with explicit roles from the topology. An ipso reference can set the bond origin. A backbone chord can set the directed in-plane axis of a ring recipe. Assign one site ID to each role and supply image shifts for periodic crossings. Create a separate role map for a site with different neighbors. Supply the result's local-to-crystal rotation to SiteMap and use arrows to inspect the handedness.

The example examples/thiophene_frame.py prints a synthetic ring recipe and its axis vectors. Pass an optional PNG path to render the axes using Matplotlib from the comparison extra.
