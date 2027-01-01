"""Source-specific pgBTTT workbook, crop and historical pair estimator."""

from collections import Counter
import csv
from hashlib import sha256
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from NRSS_XRD import Ensemble
from NRSS_XRD.conventions import rotation


SPECIES = ("C", "O", "H", "Na", "S", "Cl")
HOST = np.array([6.10024-.08258695j, 8.223615-.267295j, 1-.0000129906j,
                 11.41415-.8743585j, 15.0217-3.236775j])
METHODS = ("nrss_peak", "nrss_window", "notebook_window")


def donor_sheet(path, sheet):
    """Read numeric A:C values from the named one-sheet source XLSX."""
    with ZipFile(path) as xlsx:
        metadata = ET.fromstring(xlsx.read("xl/workbook.xml"))
        if [e.get("name") for e in metadata.findall(".//{*}sheet")] != [sheet]:
            raise ValueError(f"{path.name} must contain a single {sheet!r} sheet")
        rows = []
        with xlsx.open("xl/worksheets/sheet1.xml") as stream:
            for _, node in ET.iterparse(stream):
                if not node.tag.endswith("}row"):
                    continue
                index = int(node.get("r"))
                data = {cell.get("r"): cell.findtext("{*}v") for cell in node.findall("{*}c")}
                if index > 1 and data.get(f"A{index}") is not None:
                    rows.append((index, *(float(data[f"{col}{index}"]) for col in "ABC")))
                node.clear()
    table = np.array(rows)
    if not len(table) or not np.isfinite(table).all() or np.any(table[:, 3] < 0):
        raise ValueError(f"{sheet!r} requires numeric energy, f1 and nonnegative f2")
    return table


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def donors(source, definitions):
    name, = {r["workbook"] for r in definitions}
    sheet, = {r["sheet"] for r in definitions}
    table = donor_sheet(source / "inputs" / name, sheet)
    ids = {int(index): i for i, (index, *_) in enumerate(table)}
    ordered = table[[ids[int(r["excel_row"])] for r in definitions], 1:]
    np.testing.assert_allclose(ordered, [[float(r[k]) for k in ("table_eV", "f1", "f2")] for r in definitions],
                               rtol=2e-12, atol=1e-12)
    # The archived requests are ordered donor rows. Some perchlorate requests
    # share one row, which must retain its request slot in the output.
    request = np.array([float(r["request_eV"]) for r in definitions])
    grid, f1, f2 = ordered.T
    f = np.column_stack((np.broadcast_to(HOST, (len(grid), len(HOST))), f1 - 1j*f2))
    return request, grid, f


def crop(path, definition):
    if sha256(path.read_bytes()).hexdigest() != definition["sha256"]:
        raise ValueError(f"structure digest changed for {path.name}")
    cif = gemmi.read_small_structure(str(path))
    if cif.spacegroup_hm != "P 1":
        raise ValueError("legacy crop expects a fully expanded P1 snapshot")
    abc = np.array([cif.cell.a, cif.cell.b, cif.cell.c])
    if cif.cell.beta != 90:
        raise ValueError("legacy cell metric expects beta = 90 degrees")
    gamma = np.deg2rad(cif.cell.gamma)
    ca = np.cos(np.deg2rad(cif.cell.alpha))
    sg = np.sin(gamma)
    cy = ca / sg
    cell = abc[:, None] * np.array([[1., 0., 0.], [np.cos(gamma), sg, 0.],
                                   [0., cy, np.sqrt(1 - cy**2)]])
    element = np.array([s.element.name for s in cif.sites])
    np.testing.assert_equal(len(element), int(definition["atoms"]))
    np.testing.assert_array_equal([s.occ for s in cif.sites], 1.)
    fractional = np.array([list(s.fract) for s in cif.sites])
    cartesian = ((fractional % 1.) @ cell).astype(np.float32)
    sulfur_x = cartesian[element == "S", 0]
    inside = (cartesian[:, 0] >= sulfur_x.min()) & (cartesian[:, 0] <= sulfur_x.max())
    # The archived float32 crop is rewrapped before the two rotations.
    wrapped = ((cartesian[inside] @ np.linalg.inv(cell)) % 1. @ cell).astype(np.float32)
    turned = (wrapped @ rotation((1, 0, 0), -18.6).T
              @ rotation((0, 0, 1), float(definition["tilt_degrees"])).T).astype(np.float32)
    element = element[inside]
    retained = element != "K"
    return turned[retained], np.array([SPECIES.index(e) for e in element[retained]]), abc[1], int((~retained).sum())


def pair_weights(positions, species, b_A, q):
    """Sum cos(q dy) over real-space cutoffs, once per unordered pair."""
    count = len(SPECIES)
    sums = np.zeros(count**2)
    heavy = species >= 4
    all_sites = np.arange(len(positions))
    for indices, cutoff in ((all_sites, 10.), (all_sites[heavy], b_A)):
        pairs = cKDTree(positions[indices]).query_pairs(cutoff, output_type="ndarray")
        for block in np.array_split(pairs, max(1, (len(pairs) + 99999) // 100000)):
            i, j = indices[block].T
            if cutoff == 10.:
                short_range = ~(heavy[i] & heavy[j])
                i, j = i[short_range], j[short_range]
            dy = abs(positions[i, 1] - positions[j, 1]).astype(float)
            dy[dy > b_A / 2] -= b_A
            weights = np.cos(dy[:, None] * q).sum(axis=1)
            sums += np.bincount(species[i] * count + species[j], weights=weights,
                                minlength=count**2)
    sums = sums.reshape(count, count)
    return sums + sums.T


def direct_pair(positions, species, b_A, q, factors):
    """Small independent direct sum of the historical expression."""
    i, j = np.triu_indices(len(positions), 1)
    delta = positions[i] - positions[j]
    heavy = (species[i] >= 4) & (species[j] >= 4)
    live = np.linalg.norm(delta, axis=1) <= np.where(heavy, b_A, 10.)
    dy = abs(delta[live, 1]).astype(float)
    dy = np.where(dy > b_A / 2, dy - b_A, dy)
    f = 2 * (factors[:, species[i[live]]] * factors[:, species[j[live]]]).real
    return f @ np.cos(dy[:, None] * q).sum(axis=1)


def solve(positions, species, q, factors):
    coordinates = np.column_stack((np.zeros_like(q), q, np.zeros_like(q)))
    power, _, _ = Ensemble([1.]).signed_species_power(
        [positions], [species], coordinates, factors, backend="numpy", recipe="species_broadcast")
    return power.mean(axis=0)


def ensemble(source, output):
    source = (source / "pgBTTT_GIRXRD").resolve()
    structures = rows(source / "tables/structures.csv")
    definitions = rows(source / "tables/factors.csv")
    qbins = np.linspace(.05, 1.50, 100)
    skipped = Counter()
    with (output / "seed_spectra.csv").open("w", newline="") as fs, (output / "means.csv").open("w", newline="") as fm:
        per_seed, per_group = csv.writer(fs), csv.writer(fm)
        fields = ("request_eV", "table_eV", "q_peak_Ainv", *METHODS)
        per_seed.writerow(("ion", "step", "holes_per_repeat", "seed", *fields))
        per_group.writerow(("ion", "step", "holes_per_repeat", "n_seeds", *fields,
                            *(key + "_change_pct" for key in METHODS)))
        for salt, expected in (("cl", 24), ("clo4", 23)):
            select = [r for r in definitions if r["ion"] == salt]
            request, actual, f = donors(source, select)
            np.testing.assert_equal((len(request), len(set(actual))), (29, 29 if salt == "cl" else 21))
            for step in range(1, 7):
                state = f"end{step*25:03d}"
                group = sorted((r for r in structures if r["ion"] == salt and r["state"] == state),
                               key=lambda r: r["seed"])
                np.testing.assert_equal(len(group), expected)
                lo, hi = (.26, .50) if step == 1 else (.20, .40)
                qwin = qbins[(qbins >= lo) & (qbins <= hi)]
                qfine = np.linspace(lo, hi, 1 + round((hi - lo) * 1000))
                peak_profiles = []
                windows = []
                historical = []
                for r in group:
                    path = (source / r["file"]).resolve()
                    if not path.is_relative_to(source / "inputs"):
                        raise ValueError("a structure path lies outside the source input directory")
                    pos, species, b, k = crop(path, r)
                    skipped["atoms"] += k
                    skipped["snapshots"] += bool(k)
                    peak_profiles.append(solve(pos, species, qfine, f))
                    windows.append(solve(pos, species, qwin, f).sum(axis=0))
                    gram = pair_weights(pos, species, b, qwin)
                    historical.append(np.einsum("ei,ij,ej->e", f, gram, f).real)
                    if r is group[0]:
                        use = np.linspace(0, len(pos) - 1, 160, dtype=int)
                        a, s = pos[use], species[use]
                        check = pair_weights(a, s, b, qwin)
                        np.testing.assert_allclose(np.einsum("ei,ij,ej->e", f, check, f).real,
                                                   direct_pair(a, s, b, qwin, f), atol=1e-8, rtol=1e-10)
                        np.testing.assert_allclose(solve(a, s, qwin, f), solve(a, s, qwin, f.conj()),
                                                   atol=1e-8, rtol=1e-10)
                profile = np.asarray(peak_profiles)
                peak = np.argmax(profile[:, :, 0].mean(axis=0))
                intensities = np.stack((profile[:, peak, :], windows, historical), axis=-1)
                for r, curves in zip(group, intensities, strict=True):
                    for e, x, powers in zip(request, actual, curves, strict=True):
                        per_seed.writerow((salt, step, step/6, r["seed"], e, x, qfine[peak], *powers))
                mean = intensities.mean(axis=0)
                for e, x, raw, pct in zip(request, actual, mean, 100 * (mean / mean[0] - 1), strict=True):
                    per_group.writerow((salt, step, step/6, expected, e, x, qfine[peak], *raw, *pct))
                print(salt, state, expected, "seeds; q peak", qfine[peak], flush=True)
    print("Omitted potassium:", dict(skipped), flush=True)
    np.testing.assert_equal([skipped["atoms"], skipped["snapshots"]], [208, 97])
