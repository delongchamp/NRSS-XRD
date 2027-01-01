Coherent extent and statistical coherence
=========================================

A deterministic crystallite has a motif, a repeat count and a choice of
periodic images for its finite cut. Use `FiniteDomain.from_lengths` to
convert lengths in ångströms to whole repeats. Pass a count for every axis
without a length. The direct edge sets the default pitch. An axial Miller
direction selects the projected pitch of a full repeat along the reciprocal
normal. For example, the (020) direction selects the b repeat's full
normal pitch, which equals twice d(020).

.. code-block:: python

   from NRSS_XRD import FiniteDomain

   finite = FiniteDomain.from_lengths(
       (100., 10., None), crystal.cell_A, counts=(None, None, 1),
       directions=((1, 0, 0), (0, 2, 0), "c"),
   )

The returned provenance gives requested lengths, realized size, spacing
between repeat origins and rounding. Supply the origin separately for a
centered repeat lattice. Use `ConnectedTermination` with explicit group
members and integer image translations to choose a finite cut. A relabeling
of an infinite periodic motif preserves each site when its repeat index
moves by the opposite translation. At fixed repeat indices the same
translation changes the surface. Mix separate crystallites by adding
their powers.

A statistical coherence box has a fixed observation volume and a common
lattice registration for all sites. Its three lengths are in nanometres and
may span fractional counts. The widths default to full face separations.
The `phase` tuple sets each lattice-phase coordinate to a fixed value or
a uniform random variable. Every coherent group uses the same draw.

.. code-block:: python

   from NRSS_XRD import CoherenceDomain

   box = CoherenceDomain((10., 1., 3.08))
   moments = box.born(crystal.cell_A, crystal.fractional, q_Ainv, factors,
                      reference="uniform", backend="numpy")

Use the second moment in `per_cell` or the unnormalized `per_window`
according to the specimen population. `mean_amplitude` stores the
expected signed amplitude separately. The uniform-reference option
coherently subtracts the mean density in the observation volume.
For bulk Gaussian and exponential models, the three lengths are the
standard deviations or 1/e decay lengths along the orthonormal axes.
They give a power per periodic cell. The uniform-reference option omits
the reciprocal-origin term for these bulk models. Periodic tails must
meet the numerical floor before the solver returns a power. Automatic
Gaussian selection evaluates two sums of the same bulk Gaussian covariance.
The real sum runs over lattice lags. The reciprocal sum evaluates the site
factors at the requested physical q and removes only the absolute zero
order for a uniform reference. Both return the full scalar or tensor
second moment without a bulk mean amplitude. See :doc:`performance`
for method overrides and resource diagnostics.

.. list-table:: Supported observables
   :header-rows: 1

   * - Model
     - Public calculation
   * - Explicit finite repeats and connected groups
     - Born and planar layered diffraction, finite texture and populations
   * - Sharp common-phase box
     - Born q and reflection queries, fixed-layer DWBA, layered scan and texture
   * - Periodic Gaussian or separable exponential decay
     - Born q and reflection queries

A layered coherence box must fit inside one named homogeneous layer for
each pose. A box that crosses a boundary raises
`UnsupportedCoherenceModelError` with the affected vertex. Project the
full Jones second moment before summing polarized powers. Prepared window
edits reuse ordered pose and depth moments. Create a new preparation for
a changed volume, phase, field basis, material or geometry. Each replay
accepts new pose weights and incident coherencies.

Fixed-layer registry acceleration uses an exact installed recipe and, on
CUDA, its qualified card and live memory envelope. Regular calls can specify
a forced method for numerical comparison. Exhausted convergence and invalid
layer support raise errors at their calculation boundaries.
