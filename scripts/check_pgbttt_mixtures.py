"""Reconstruct disjoint pgBTTT mixtures and verify a q-resolved held-out observable."""

import argparse
from pathlib import Path

import numpy as np

from NRSS_XRD import disjoint_mixtures, sensitivity_rank, weighted_residuals
from check_pgbttt import rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("models", type=Path, help="q_profiles.npz from check_pgbttt_models.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("write the mixture outputs outside the source packet")
    args.output.mkdir(parents=True)
    with np.load(args.models) as archive:
        ilabel, state, _ = archive["labels"].T
        q = archive["q_Ainv"]
        branches = archive["branches"].tolist()
        values = archive["intensities"][:, [branches.index("original"), branches.index("conjugate_only")]]
    window = (q >= 0.2) & (q <= 0.4)
    anchors = q[window] < 0.3
    for ion in ("cl", "clo4"):
        states = sorted(set(state[ilabel == ion]) - {"end025"})
        profiles = np.stack([values[(ilabel == ion) & (state == label)].mean(axis=0) for label in states])
        for index, convention in enumerate(("as_written", "conjugate")):
            profile = profiles[:, index, window]
            totals = profile.sum(axis=1)
            mass, predictions = disjoint_mixtures(totals)
            spectra = totals / totals[:, :1]
            singular, rank = sensitivity_rank(spectra.T, relative_tolerance=1e-10)
            assert rank < len(states)
            held_out = np.einsum("ms,sqe->mqe", mass, profile / totals[:, None, :1])
            low_q = held_out[:, anchors, 0].sum(axis=1)
            gap = np.max(abs(weighted_residuals(predictions[0], predictions[1], 1.)))
            assert gap < 2e-13 and np.ptp(low_q) > 1e-8
            reference = rows(args.source / "audit/examples" / f"{ion}_{convention}_mix.csv")
            expected = np.array([[float(row["fraction_A"]), float(row["fraction_B"])] for row in reference]).T
            assert [row["state"] for row in reference] == states
            match = min(np.max(abs(mass - expected)), np.max(abs(mass - expected[::-1])))
            assert match < 1e-8
            print(f"{ion} {convention} rank {rank}; integrated max difference {gap:.3g}; share below q=0.3 {100*low_q}%; mixture residual {match:.3g}")
            np.savez_compressed(args.output / f"{ion}_{convention}.npz", states=states, q_Ainv=q[window],
                                raw_integrals=totals, weights=mass, integrated=predictions,
                                q_resolved=held_out, singular_values=singular)


if __name__ == "__main__":
    main()
