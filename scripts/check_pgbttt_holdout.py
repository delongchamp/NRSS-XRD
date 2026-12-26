"""Evaluate pgBTTT model identifiability and compare calibrated linecuts on common support."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
import xarray as xr

from NRSS_XRD import disjoint_mixtures, forward_sweep, read_netcdf, sensitivity_rank, weighted_residuals
from NRSS_XRD.results import write_netcdf


COLUMNS = ("energy_eV", "q_Ainv", "intensity", "uncertainty", "exposure_s", "valid")
PARAMETERS = {
    # Each column is the signed change in the declared physical unit.
    "optical_shift_eV": .1, "loading_fraction": .02, "tilt_deg": 1.,
    "size_A": 8., "relative_strain": .002, "hydration_fraction": .03, "ion_displacement_A": .15,
}


def import_linecut(path, provenance):
    """Read count and standard-deviation columns plus exposure and explicit coverage."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: expected ordered fields {COLUMNS}")
        records = list(reader)
    if not records or any(row["valid"] not in ("0", "1") for row in records):
        raise ValueError(f"{path}: require at least one row and valid encoded as 0 or 1")
    e, q, counts, sigma, exposure = np.asarray([[float(row[key]) for key in COLUMNS[:-1]]
                                               for row in records]).T
    valid = np.array([row["valid"] == "1" for row in records])
    if np.any(~np.isfinite(e) | (e <= 0) | ~np.isfinite(q)) or not np.any(valid):
        raise ValueError(f"{path}: require finite coordinates and at least one valid point")
    if any(np.any(~np.isfinite(x[valid])) for x in (counts, sigma, exposure)) or np.any(
        (sigma[valid] <= 0) | (exposure[valid] <= 0) | (counts[valid] < 0)
    ):
        raise ValueError(f"{path}: live rows require nonnegative counts and positive uncertainty and exposure")
    return xr.Dataset(
        {"intensity": ("row", counts, {"units": "count"}), "uncertainty": ("row", sigma, {"units": "count"}),
         "exposure_s": ("row", exposure, {"units": "s"}), "valid": ("row", valid)},
        coords={"energy_eV": ("row", e, {"units": "eV"}), "q_Ainv": ("row", q, {"units": "A^-1"})},
        attrs={"source": str(path.resolve()), "source_sha256": sha256(path.read_bytes()).hexdigest(),
               "provenance": provenance},
    )


def grids(models, ion, branch):
    with np.load(models/"q_profiles.npz") as archive:
        salt, charge, _ = archive["labels"].T
        q = archive["q_Ainv"]
        values = archive["intensities"][:, archive["branches"].tolist().index(branch)]
    e = set()
    with (models/"window.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ion"] == ion:
                e.add(float(row["requested_eV"]))
    states = sorted(set(charge[salt == ion]) - {"end025"})
    profile = np.stack([values[(salt == ion) & (charge == label)].mean(axis=0) for label in states])
    return q, np.array(sorted(e)), profile, states


def _surrogate(q, energy, profile, window, points):
    angle0 = 20.
    dq = q[1]-q[0]

    def predict(parameters):
        rows = []
        for de, load, tilt, size, strain, hydration, position in zip(*parameters.values(), strict=True):
            # A local sensitivity surrogate around loading .25 and size 120 Å.
            # Its nuisance parameters perturb the full q-resolved unnormalized power.
            source = (1-.25-load)*profile[0]+(.25+load)*profile[-1]
            smooth = gaussian_filter1d(source, 2*np.pi/((120+size)*dq), axis=0, mode="nearest")
            sample = points.copy()
            sample[:, 0] *= (1+strain)*np.cos(np.deg2rad(angle0+tilt))/np.cos(np.deg2rad(angle0))
            sample[:, 1] -= de
            raw = RegularGridInterpolator((q, energy), smooth)(sample).reshape(window.sum(), -1)
            q_here = q[window, None]
            attenuation = np.exp(-hydration*(q_here/.3)**2)
            displacement = 1+.05*(np.cos(q_here*(2+position))-np.cos(q_here*2))
            prediction = raw*attenuation*displacement
            rows.append(prediction/prediction[:, 0].sum())
        return np.array(rows)
    return predict


def _sweep(predict):
    names, steps = list(PARAMETERS), np.array(list(PARAMETERS.values()))
    n = len(steps)
    matrix = np.vstack((np.zeros(n), np.diag(steps), -np.diag(steps)))
    order = np.random.default_rng(519813).permutation(len(matrix))

    def evaluate(values, chunk):
        columns = dict(zip(names, values.T, strict=True))
        return np.concatenate([result for _, result in forward_sweep(columns, predict, chunk_size=chunk)])

    serial = evaluate(matrix, 1)
    np.testing.assert_array_equal(serial, evaluate(matrix, 4))
    np.testing.assert_array_equal(serial[order], evaluate(matrix[order], 8))
    return serial[0], (serial[1:n+1]-serial[n+1:])/2


def _round_trip(output, q, energy, intensity):
    qx, ex = np.meshgrid(q, energy, indexing="ij")
    valid = np.ones(qx.shape, dtype=bool)
    valid[1, 2] = False
    count = 60000*intensity
    sigma = np.sqrt(np.maximum(1., count))
    exposure = np.linspace(.5, 2., count.size).reshape(count.shape)
    csv_path = output/"synthetic-measurement.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(zip(ex.ravel(), qx.ravel(), count.ravel(), sigma.ravel(), exposure.ravel(),
                             valid.astype(int).ravel(), strict=True))
    measured = import_linecut(csv_path, "synthetic count model, no experimental observations")
    netcdf = output/"synthetic-measurement.nc"
    write_netcdf(measured, netcdf)
    xr.testing.assert_identical(measured, read_netcdf(netcdf))
    residual = weighted_residuals(count.ravel()/exposure.ravel(), measured.intensity/measured.exposure_s,
                                  measured.uncertainty/measured.exposure_s, valid=measured.valid)
    assert np.nanmax(abs(residual)) == 0 and np.isnan(residual).sum() == 1


def model(models, output):
    rows = {}
    for ion in ("cl", "clo4"):
        q, e, profile, states = grids(models, ion, "original")
        accepted = (q >= .2) & (q <= .4)
        # Declare the held-out q statistic and uncertainty before constructing either mixture.
        low = q[accepted] < .3
        qx, ex = np.meshgrid(q[accepted], e[1:-1], indexing="ij")
        points = np.column_stack((qx.ravel(), ex.ravel()))
        predict = _surrogate(q, e, profile, accepted, points)
        base, change = _sweep(predict)
        uncertainty = np.full(base.shape, 1e-3)
        integrated_singular, integrated_rank = sensitivity_rank(change.sum(axis=1).T / 1e-3)
        shape_singular, shape_rank = sensitivity_rank((change/uncertainty).reshape(len(change), -1).T)
        totals = profile[:, accepted].sum(axis=1)
        weights, match = disjoint_mixtures(totals)
        shape = np.einsum("ms,sqe->mqe", weights, profile[:, accepted]/totals[:, None, :1])
        integrated = weighted_residuals(match[0], match[1], 1.)
        held_out = weighted_residuals(shape[0, low].sum(axis=0), shape[1, low].sum(axis=0), .002)
        assert abs(integrated).max() < 2e-13 and abs(held_out).max() > 1
        if ion == "cl":
            _round_trip(output, q[accepted], e, shape[0])
        row = dict(states=states, intensity_fractions=weights.tolist(), reference_energy_eV=float(e[0]),
                   material_fractions=(weights/totals[:, 0]/(weights/totals[:, 0]).sum(axis=1, keepdims=True)).tolist(),
                   maximum_integrated_residual=float(abs(integrated).max()), held_out_sigma_residual=held_out.tolist(),
                   integrated_singular_values=integrated_singular.tolist(), integrated_rank=integrated_rank,
                   q_resolved_singular_values=shape_singular.tolist(), q_resolved_rank=shape_rank,
                   nuisance_step=PARAMETERS, calibration="surrogate at 120 Å, loading fraction .25 and tilt 20°",
                   held_out_q_Ainv=q[accepted][low].tolist(), integrated_sigma=.001, held_out_sigma=.002)
        rows[ion] = row
        np.savez(output/f"{ion}-sensitivity.npz", q=q[accepted], eV=e, integrated_residual=integrated,
                 q_resolved=shape, reference_normalized=base, increment_scaled_jacobian=change)
        print(ion, "integrated / q-resolved rank", integrated_rank, shape_rank,
              "max held-out residual in standard deviations", abs(held_out).max(), flush=True)
    (output/"holdout.json").write_text(json.dumps(rows, indent=2)+"\n")


def measured(models, output, linecut, ion, state, scale):
    q, e, profile, states = grids(models, ion, "finite_pm")
    ds = import_linecut(linecut, "user-supplied calibrated linecut")
    samples = np.column_stack((ds.q_Ainv, ds.energy_eV))
    predicted = RegularGridInterpolator((q, e), profile[states.index(state)], bounds_error=False,
                                        fill_value=np.nan)(samples)*scale
    common = ds.valid.values & np.isfinite(predicted)
    if not common.any():
        raise ValueError("linecut and model have no common valid q and energy")
    ds["common_support"] = ("row", common)
    ds["predicted_rate"] = ("row", predicted, {"units": "count s^-1"})
    ds["residual_sigma"] = ("row", weighted_residuals(predicted, ds.intensity/ds.exposure_s,
                                                     ds.uncertainty/ds.exposure_s, valid=common))
    ds.attrs.update(model=str(models.resolve()), ion=ion, state=state, calibrated_count_rate_per_model_unit=scale)
    write_netcdf(ds, output/"comparison.nc")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--linecut", type=Path)
    p.add_argument("--ion", choices=("cl", "clo4"))
    p.add_argument("--state")
    p.add_argument("--calibrated-scale", type=float)
    a = p.parse_args()
    a.output.mkdir()
    if a.linecut:
        if not a.ion or not a.state or a.calibrated_scale is None or not np.isfinite(a.calibrated_scale) or a.calibrated_scale <= 0:
            p.error("a linecut comparison requires its ion, explicit model state and positive calibrated scale")
        measured(a.models, a.output, a.linecut, a.ion, a.state, a.calibrated_scale)
    else:
        model(a.models, a.output)


if __name__ == "__main__":
    main()
