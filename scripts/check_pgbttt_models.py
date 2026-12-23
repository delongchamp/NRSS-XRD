"""Compare signed finite and Gaussian pgBTTT intensities on the historical crops."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import runpy

import numpy as np
from scipy.integrate import simpson
from scipy.spatial import cKDTree

from NRSS_XRD import Ensemble, GaussianCoherence, partially_coherent_intensity
from check_pgbttt import checked_audit, rows


def species_basis(y, ids, q, count):
    return np.column_stack([np.exp(-1j * np.outer(q, y[ids == site])).sum(axis=1) for site in range(count)])


def signed_windows(state, q):
    low, high = (0.26, 0.50) if state == "end025" else (0.20, 0.40)
    return (q >= low) & (q <= high)


def histogram_add(hist, separation, flat_species, mass, spacing, xp):
    width = hist.shape[-1]
    center = (width - 1) // 2
    cell = separation / spacing + center
    left = xp.floor(cell).astype(np.int64)
    fraction = cell - left
    target = flat_species * width + left
    size = hist.size
    hist += xp.bincount(target.ravel(), weights=(mass * (1 - fraction)).ravel(), minlength=size).reshape(hist.shape)
    hist += xp.bincount((target + 1).ravel(), weights=(mass * fraction).ravel(), minlength=size).reshape(hist.shape)


def gaussian_histograms(xyz, ids, models, count, spacing, block, xp):
    """Histogram signed projected separations with 3D Gaussian pair weights."""
    extent = int(np.ceil(np.ptp(xyz[:, 1]) / spacing)) + 1
    histograms = xp.zeros((len(models), count**2, 2 * extent + 1))
    xyz, ids = xp.asarray(xyz, dtype=np.float64), xp.asarray(ids)
    for start in range(0, len(ids), block):
        stop = min(start + block, len(ids))
        delta = xyz[start:stop, None] - xyz[None]
        distance2 = (delta**2).sum(axis=-1)
        flat = count * ids[start:stop, None] + ids
        for hist, model in zip(histograms, models, strict=True):
            mass = xp.exp(-0.5 * distance2 / model.lengths_A[0]**2)
            histogram_add(hist, delta[..., 1], flat, mass, spacing, xp)
    return histograms if xp is np else xp.asnumpy(histograms)


def cutoff_histogram(xyz, ids, count, cell_b, spacing):
    """Retain the historical pair cutoff after removing the projected fold."""
    extent = int(np.ceil(np.ptp(xyz[:, 1]) / spacing)) + 1
    hist = np.zeros((count**2, 2 * extent + 1))
    for cutoff, selected in ((10., np.arange(len(ids))), (cell_b, np.flatnonzero(ids >= 4))):
        pairs = cKDTree(xyz[selected]).query_pairs(cutoff, output_type="ndarray")
        left, right = selected[pairs].T
        if cutoff == 10. and len(selected) == len(ids):
            keep = (ids[left] < 4) | (ids[right] < 4)
            left, right = left[keep], right[keep]
        flat = count * ids[left] + ids[right]
        dy = abs(xyz[left, 1] - xyz[right, 1]).astype(float)
        histogram_add(hist, dy, flat, 2 * np.ones(len(dy)), spacing, np)
    return hist


def from_histogram(hist, spacing, q, factors, *, cosine=False):
    width = hist.shape[-1]
    grid = (np.arange(width) - (width - 1)//2) * spacing
    phase = np.exp(-1j * np.outer(q, grid))
    if cosine:
        phase = phase.real
    weights = (factors[:, :, None] * factors[:, None, :].conj()).reshape(len(factors), -1)
    return ((phase @ hist.T) @ weights.T).real


def bootstrap(raw, indices, first, last):
    means = raw[indices].mean(axis=1)
    changes = 100 * (means[:, last] / means[:, first] - 1)
    return np.quantile(changes, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--spacing", type=float, default=0.02, help="Projected histogram spacing in Å")
    parser.add_argument("--block", type=int, default=192)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source) or not np.isfinite(args.spacing) or args.spacing <= 0 or args.block < 1:
        raise ValueError("provide a new output directory outside the packet and positive spacing and block sizes")
    xp = np
    if args.backend == "cupy":
        import cupy as xp
    historical = runpy.run_path(str(checked_audit(source)))
    output.mkdir(parents=True)
    models = [GaussianCoherence(length) for length in (10., 20., 40.)]
    structures = rows(source / "tables/structures.csv")
    factor_rows = rows(source / "tables/factors.csv")
    species_count = len(historical["F"])
    spectra = {}
    for ion in ("cl", "clo4"):
        table = [row for row in factor_rows if row["ion"] == ion]
        factors = np.tile(historical["F"], (len(table), 1))
        factors[:, -1] = [float(row["f1"]) + 1j * float(row["f2"]) for row in table]
        spectra[ion] = np.array([float(row["request_eV"]) for row in table]), factors
    with np.load(source / "audit/results/profiles.npz") as archive:
        q = archive["q_Ainv"]
        archived = {tuple(label): value for label, value in zip(archive["labels"], archive["coefficients"], strict=True)}
    dense = np.linspace(0.2, 0.4, 801)
    probes = np.array([0.230, 0.300])
    pool = defaultdict(list)
    records = []
    probe_tables = defaultdict(list)
    max_gram_error = sample_error = 0.
    for sequence, row in enumerate(structures):
        ion, state, seed = (row[key] for key in ("ion", "state", "seed"))
        xyz, ids, b, omit_k = historical["read_cropped"](row)
        y = xyz[:, 1].astype(float)
        energies, factors = spectra[ion]
        basis = species_basis(y, ids, q, species_count)
        plus, minus = abs(basis @ factors.T)**2, abs(basis.conj() @ factors.T)**2
        finite = (plus + minus) / 2
        if state in ("end025", "end150"):
            dense_basis = species_basis(y, ids, np.r_[probes, dense] if state == "end150" else probes, species_count)
            dense_pm = (abs(dense_basis @ factors.T)**2 + abs(dense_basis.conj() @ factors.T)**2) / 2
            probe_tables[ion, state].append(dense_pm[:2])
            if state == "end150":
                probe_tables[ion, "simpson"].append(simpson(dense_pm[2:], x=dense, axis=0))
        a, similar, real_cross, imag_cross, cl2 = archived[ion, seed, state][..., None]
        cl = factors[:, -1]
        original = a + real_cross * cl.real - imag_cross * cl.imag + cl2 * (cl.real**2 - cl.imag**2)
        conjugate = similar + real_cross * cl.real + imag_cross * cl.imag + cl2 * abs(cl)**2
        counts = np.bincount(ids, minlength=species_count)
        self_term = counts @ abs(factors.T)**2
        cutoff = cutoff_histogram(xyz, ids, species_count, b, args.spacing)
        unfolded = from_histogram(cutoff, args.spacing, q, factors, cosine=True) + self_term
        gaussian = gaussian_histograms(xyz, ids, models, species_count, args.spacing, args.block, xp)
        gaussian_pm = [(from_histogram(hist, args.spacing, q, factors) + from_histogram(hist, args.spacing, -q, factors)) / 2
                       for hist in gaussian]
        if sequence == 0:
            smallest = xyz[:64].astype(float)
            atom_types = ids[:64]
            small_hist = gaussian_histograms(smallest, atom_types, models, species_count, args.spacing, args.block, xp)
            phases = factors[0, atom_types] * np.exp(-1j * q[:, None] * smallest[:, 1])
            for model, hist in zip(models, small_hist, strict=True):
                expected = partially_coherent_intensity(phases, specimen=model.matrix(smallest))
                actual = from_histogram(hist, args.spacing, q, factors[:1])[:, 0]
                error = float(np.max(abs(actual - expected)) / np.max(expected))
                sample_error = max(sample_error, error)
                assert error < 1e-4
        branch = (original, conjugate, conjugate + self_term, unfolded, plus, minus, finite, *gaussian_pm)
        win = signed_windows(state, q)
        gram, coverage = Ensemble(np.ones(win.sum())).gram(basis[win])
        compact = np.einsum("ei,ij,ej->e", factors.conj(), gram, factors).real * win.sum()
        max_gram_error = max(max_gram_error, float(np.max(abs(compact / plus[win].sum(axis=0) - 1))))
        assert coverage == 1 or np.isclose(coverage, 1.)
        records.append(np.stack(branch))
        pool[ion, state].append((seed, len(ids), omit_k, np.stack([values[win].sum(axis=0) for values in branch])))
        if (sequence + 1) % 30 == 0:
            print(f"Processed {sequence + 1} snapshots", flush=True)
    assert max_gram_error < 1e-12
    names = ("original", "conjugate_only", "add_self", "remove_fold", "finite_plus", "finite_minus", "finite_pm", "gaussian_1nm", "gaussian_2nm", "gaussian_4nm")
    reference = {(row["ion"], row["state"], float(row["requested_eV"])): float(row["finite_pm_mean"])
                 for row in rows(source.parents[1] / "reference/poles/snapshot_check.csv")}
    rng = np.random.default_rng(74321)
    with (output / "window.csv").open("w", newline="") as stream, (output / "seed_integrals.csv").open("w", newline="") as seeds:
        writer, seed_writer = csv.writer(stream), csv.writer(seeds)
        writer.writerow(("ion", "state", "branch", "requested_eV", "raw_mean", "normalized"))
        seed_writer.writerow(("ion", "state", "seed", "sites", "K_excluded", "branch", "requested_eV", "raw"))
        for (ion, state), population in sorted(pool.items()):
            energies, _ = spectra[ion]
            data = np.stack([line[-1] for line in population])
            ensemble = Ensemble(np.ones(len(population)))
            mean, _ = ensemble.intensity(data) if np.min(data) >= 0 else (data.mean(axis=0), None)
            normalized = mean / mean[:, :1]
            np.testing.assert_allclose(normalized[names.index("finite_pm")], [reference[ion, state, e] for e in energies], rtol=2e-10)
            at_edge = int(np.argmin(abs(energies - (2827 if ion == "cl" else 2838))))
            indices = rng.integers(len(population), size=(3000, len(population)))
            for index, name in enumerate(names):
                writer.writerows((ion, state, name, e, value, norm) for e, value, norm in zip(energies, mean[index], normalized[index], strict=True))
                for seed, count, k, values in population:
                    seed_writer.writerows((ion, state, seed, count, k, name, e, value) for e, value in zip(energies, values[index], strict=True))
                if state in ("end025", "end150"):
                    ci = bootstrap(data[:, index], indices, 0, at_edge)
                    print(f"{ion} {state} {name} {energies[0]:g}→{energies[at_edge]:g} eV {100*(normalized[index, at_edge]-1):+.5f}% [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    for (ion, state), data in sorted(probe_tables.items()):
        energies, _ = spectra[ion]
        at_edge = int(np.argmin(abs(energies - (2827 if ion == "cl" else 2838))))
        averaged = np.mean(data, axis=0)
        print(f"{ion} {state} {'Simpson 801' if state == 'simpson' else 'q=0.230,0.300'}: {100 * (averaged[..., at_edge] / averaged[..., 0] - 1)}%")
    np.savez_compressed(output / "q_profiles.npz", q_Ainv=q, branches=names, labels=[(row["ion"], row["state"], row["seed"]) for row in structures], intensities=records)
    print(f"Gram max relative residual {max_gram_error:.3g}; Gaussian histogram max sample residual / peak {sample_error:.3g}")


if __name__ == "__main__":
    main()
