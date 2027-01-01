"""Run the immutable historical pgBTTT replay and compare each archived row."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


AUDIT_DIGEST = "fdbdd4ef143d35c137cf8b41ec87c6ab74d2bb45b25c22328d91b5d61b815542"


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def checked_audit(source):
    audit = source / "audit/replay.py"
    if hashlib.sha256(audit.read_bytes()).hexdigest() != AUDIT_DIGEST:
        raise ValueError("pgBTTT replay source differs from the pinned packet revision")
    return audit


def compare_csv(current, expected, value_names):
    new_rows, old_rows = rows(current), rows(expected)
    if len(new_rows) != len(old_rows):
        raise ValueError(f"{current.name} has a different row count")
    for actual, reference in zip(new_rows, old_rows, strict=True):
        if any(actual[key] != reference[key] for key in reference if key not in value_names):
            raise ValueError(f"{current.name} differs in labels, site counts or selected energy")
    actual = np.array([[float(row[key]) for key in value_names] for row in new_rows])
    reference = np.array([[float(row[key]) for key in value_names] for row in old_rows])
    np.testing.assert_allclose(actual, reference, rtol=1e-7, atol=2e-7)
    return float(np.max(abs(actual - reference)))


def check_replay(source, output):
    archive = source / "audit/results"
    per_seed = rows(output / "per_seed.csv")
    structures = rows(source / "tables/structures.csv")
    counts = {(row["ion"], row["state"], row["seed"]) for row in per_seed}
    assert len(counts) == len(structures) == 282 and len(per_seed) == 282 * 29
    factors = rows(source / "tables/factors.csv")
    lookups = {(row["ion"], row["request_eV"]): row["table_eV"] for row in factors}
    assert all(row["table_eV"] == lookups[row["ion"], row["request_eV"]] for row in per_seed)
    seeds = {(row["ion"], row["state"], row["seed"]): int(row["K_excluded"]) for row in per_seed}
    pair_columns = tuple(rows(archive / "integrated_pairs.csv")[0])[5:]
    discrepancies = {
        "per_seed": compare_csv(output / "per_seed.csv", archive / "per_seed.csv", ("as_written", "conjugate_only")),
        "mean": compare_csv(output / "mean.csv", archive / "mean.csv", ("as_written_norm", "conjugate_only_norm")),
        "pairs": compare_csv(output / "integrated_pairs.csv", archive / "integrated_pairs.csv", pair_columns),
    }
    with np.load(output / "profiles.npz") as actual, np.load(archive / "profiles.npz") as reference:
        np.testing.assert_array_equal(actual["labels"], reference["labels"])
        np.testing.assert_array_equal(actual["q_Ainv"], reference["q_Ainv"])
        np.testing.assert_allclose(actual["coefficients"], reference["coefficients"], rtol=1e-7, atol=2e-7)
        discrepancies["q_profile_coefficients"] = float(np.max(abs(actual["coefficients"] - reference["coefficients"])))
    for ion in ("cl", "clo4"):
        cell = json.loads((source / "record" / f"{ion}_output_log.json").read_text())[26]
        expected = float(cell["outputs"][0]["text"][0])
        anchor = next(row for row in per_seed if (row["ion"], row["state"], row["seed"]) == (ion, "end025", "seed_01"))
        actual = float(anchor["as_written"])
        np.testing.assert_allclose(actual, expected, rtol=1e-7)
        print(f"{ion} anchor {actual:.9f}, notebook {expected:.9f}, relative residual {actual / expected - 1:.3g}")
    selected = {ion: len({value for (key, _), value in lookups.items() if ion == key}) for ion in ("cl", "clo4")}
    assert selected == {"cl": 29, "clo4": 21}
    assert sum(seeds.values()) == 208 and sum(value > 0 for value in seeds.values()) == 97
    print(f"{len(structures)} structures, {len(per_seed)} seed/energy rows, selected energies {selected}")
    print(f"Excluded {sum(seeds.values())} K atoms from 97 snapshots to preserve the original cation selection")
    print(f"Maximum absolute differences against archived replay {discrepancies}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Immutable bulk/pgBTTT_GIRXRD package root")
    parser.add_argument("output", type=Path, help="Fresh writable output directory outside the packet")
    parser.add_argument("--existing", action="store_true", help="Check an existing fresh replay directory")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source):
        raise ValueError("write the replay outside the immutable pgBTTT packet")
    audit = checked_audit(source)
    subprocess.run([sys.executable, str(source / "verify.py")], check=True)
    if not args.existing:
        subprocess.run([sys.executable, str(audit), "--all", "--profiles", "--output", str(output)], check=True)
    check_replay(source, output)


if __name__ == "__main__":
    main()
