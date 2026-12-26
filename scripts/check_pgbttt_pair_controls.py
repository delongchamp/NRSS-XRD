"""Separate pair support, discretization and coherent repeats on matched pgBTTT crops."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.integrate import simpson
from scipy.spatial import cKDTree

from NRSS_XRD import GaussianCoherence, partially_coherent_intensity
from check_pgbttt import checked_audit, rows
from check_pgbttt_models import from_histogram, histogram_add, species_basis


def direct_and_histogram(xyz, species, factors, q, left, right, *, spacing):
    delta = xyz[left, 1] - xyz[right, 1]
    coeff = (factors[:, species[left]] * factors[:, species[right]].conj()).real
    direct = np.zeros((len(q), len(factors)))
    for start in range(0, len(delta), 8192):
        block = slice(start, start+8192)
        direct += 2*np.cos(q[:, None]*delta[block]) @ coeff[:, block].T
    count = factors.shape[1]
    flat = count*species[left]+species[right]
    extent = int(np.ceil(np.max(abs(delta), initial=0.)/spacing)) + 1
    hist = np.zeros((count**2, 2*extent+1))
    histogram_add(hist, abs(delta), flat, np.full(len(delta), 2.), spacing, np)
    self_power = np.bincount(species, minlength=count) @ abs(factors.T)**2
    return direct + self_power, from_histogram(hist, spacing, q, factors, cosine=True) + self_power


def pair_controls(xyz, ids, b, q, factors):
    tree = cKDTree(xyz)
    records = []
    for multiple in (1., 2., 4., np.inf):
        if np.isfinite(multiple):
            left, right = tree.query_pairs(max(10., b)*multiple, output_type="ndarray").T
            r = np.linalg.norm(xyz[left]-xyz[right], axis=1)
            accept = r <= multiple*np.where((ids[left] >= 4) & (ids[right] >= 4), b, 10.)
            left, right = left[accept], right[accept]
        else:
            left, right = np.triu_indices(len(ids), k=1)
        row = {"cutoff_multiplier": None if not np.isfinite(multiple) else multiple, "pairs": len(left)}
        err = []
        for spacing in (.1, .02, .005):
            direct, histogram = direct_and_histogram(xyz, ids, factors, q, left, right, spacing=spacing)
            peak = float(np.max(abs(direct)))
            err.append(float(np.max(abs(histogram-direct))/peak))
        assert err[-1] <= err[0] + 1e-14
        row.update(spacing_peak_errors=err, minimum_raw_power=float(direct.min()),
                   negative_entries=int((direct < 0).sum()), direct_power=direct.tolist())
        records.append(row)
    signed = species_basis(xyz[:, 1], ids, q, factors.shape[1])
    complete = (abs(signed @ factors.T)**2 + abs(signed.conj() @ factors.T)**2)/2
    np.testing.assert_allclose(records[-1]["direct_power"], complete, atol=1e-8, rtol=2e-11)
    return records


def signed_gaussian(xyz, values, q):
    delta = xyz[:, None, :] - xyz[None, :, :]
    distance2 = np.sum(delta*delta, axis=2)
    data = []
    for length in (10., 20., 40.):
        expected, produced = [], []
        for sign in (-1, 1):
            phase = values * np.exp(-1j*sign*q[:, None]*xyz[:, 1])
            actual = partially_coherent_intensity(phase, specimen=GaussianCoherence(length).matrix(xyz))
            predicted = (np.exp(-.5*distance2/length**2)*values[:, None]*values[None, :].conj()
                         * np.exp(-1j*sign*q[:, None, None]*delta[..., 1])).sum(axis=(1, 2)).real
            np.testing.assert_allclose(actual, predicted, atol=1e-7, rtol=2e-12)
            expected.append(predicted)
            produced.append(actual)
        data.append({"length_A": length, "minus": produced[0].tolist(), "plus": produced[1].tolist(),
                     "mean": np.mean(produced, axis=0).tolist(), "max_absolute_residual": float(np.max(abs(
                         np.asarray(produced)-expected,
                     )))})
    return data


def translation_y(row):
    angle = np.deg2rad(float(row["gamma_deg"]))
    azimuth = np.deg2rad(float(row["tilt_degrees"]))
    return float(row["b_A"]) * (np.cos(angle)*np.sin(azimuth)
                                 + np.sin(angle)*np.cos(np.deg2rad(-18.6))*np.cos(azimuth))


def repeat_controls(xyz, values, step):
    results = []
    y = xyz[:, 1]
    first_harmonic = 2*np.pi/abs(step)
    center = 2*first_harmonic
    for copies in (2, 4, 8, 16, 32):
        span = first_harmonic/copies
        q = np.array([center, center+span, center+.37*span])
        motif = np.exp(-1j*q[:, None]*y) @ values
        origins = np.arange(copies)*step
        shape = np.exp(-1j*q[:, None]*origins).sum(axis=1)
        explicit = y[None, :] + origins[:, None]
        for translate in (0., 27.63):
            direct = np.exp(-1j*q[:, None]*(explicit+translate).ravel()) @ np.tile(values, copies)
            expected = motif*shape*np.exp(-1j*q*translate)
            np.testing.assert_allclose(direct, expected, atol=2e-9, rtol=2e-12)
        single = abs(motif)**2
        coherent = abs(motif*shape)**2
        controls = []
        for points in (257, 513, 1025):
            grid = center + np.linspace(-span, span, points)
            law = abs(np.exp(-1j*grid[:, None]*origins).sum(axis=1))**2/copies**2
            half = len(grid)//2
            width = 2*(np.interp(.5, law[half:][::-1], grid[half:][::-1])-center)
            controls.append(dict(nodes=points, shape_fwhm_Ainv=float(width),
                                 normalized_lobe_integral=float(simpson(law, x=grid))))
        results.append({"copies": copies, "q_peak_null_intermediate_Ainv": q.tolist(),
                        "per_domain": coherent.tolist(), "fixed_cells": (coherent*32/copies).tolist(),
                        "independent_copies": (single*copies).tolist(), "width_convergence": controls})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audited = runpy.run_path(str(checked_audit(args.source)))
    structures = rows(args.source / "tables/structures.csv")
    lookup = rows(args.source / "tables/factors.csv")
    q = np.array([.18, .23, .30, .38, .48])
    results = []
    for ion in ("cl", "clo4"):
        for state in ("end025", "end150"):
            row = next(r for r in structures if r["ion"] == ion and r["state"] == state)
            xyz, ids, b, excluded = audited["read_cropped"](row)
            factor_rows = [r for r in lookup if r["ion"] == ion]
            chosen = [factor_rows[0], min(factor_rows, key=lambda r: abs(float(r["request_eV"]) - (2827 if ion == "cl" else 2838)))]
            factors = np.tile(audited["F"], (2, 1))
            factors[:, -1] = [complex(float(r["f1"]), float(r["f2"])) for r in chosen]
            # Use the same declared spatial subset for every cutoff and histogram.
            index = np.linspace(0, len(ids)-1, 513).round().astype(int)
            points, sites = xyz[index].astype(float), ids[index]
            selected = np.linspace(0, len(index)-1, 101).round().astype(int)
            step = translation_y(row)
            records = pair_controls(points, sites, b, q, factors)
            results.append(dict(ion=ion, state=state, seed=row["seed"], atom_indices=index.tolist(), excluded_K=excluded,
                                tilt_degrees=float(row["tilt_degrees"]), factors_eV=chosen, q_Ainv=q.tolist(),
                                cutoffs=records, gaussian=signed_gaussian(points[selected], factors[1, sites[selected]], q),
                                b_translation_y_A=step, repeats=repeat_controls(points, factors[1, sites], step)))
    args.output.mkdir()
    (args.output/"pair_controls.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    for record in results:
        print(record["ion"], record["state"], record["seed"], "hard cutoff minimum", record["cutoffs"][0]["minimum_raw_power"])


if __name__ == "__main__":
    main()
