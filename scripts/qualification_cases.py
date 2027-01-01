"""Exercise the continuation workload families through installed public APIs."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import runpy
from statistics import median
from time import perf_counter

import numpy as np

from NRSS_XRD import (
    Beam, Crystal, DetectorPanel, DetectorResponse, Diffraction, EnergySchedule, Ensemble, Experiment, FiniteDomain,
    IlluminationSchedule, LatticeMomentCache, Layer, LayerStack, LayeredScattering, Material, OpticalConstants, PanelAperture,
    ScatteringRegion, Texture,
    layered_panel, layered_pixel_integral, prepare_layered_scan, reduce_scan_peak,
)
from NRSS_XRD.backends import resolve_backend
from NRSS_XRD.pixel_integral import pixel_integral_scope
from NRSS_XRD.qualification_runner import FAMILIES
from NRSS_XRD.conventions import wavelength_A
from check_layer_fields import data
from check_optical_edits import setup as optical_setup, signals, spin_grid, shaped
from check_p3ht_dwba import fixture, motif, motif_cell, site_response
from check_pgbttt import checked_audit, rows
from check_panel_scaling import measure as panel_full, setup as panel_fixture, PITCHES
from qualify_exact_jones import CASES, _case, _oracle


@dataclass(frozen=True)
class Comparison:
    """Public arms and a separately constructed reference, with measured route labels."""

    names: tuple
    run: object
    oracle: object
    context: dict
    numeric_tolerance: float = 1e-9
    scope: str | None = None
    automatic: object = None
    channels: object = None
    amplitude_audit: object = None
    science_check: object = None
    prepare: object = None
    signed_paths: object = None


def _sample(result, method, name):
    return np.asarray(result), method, name


def _tile_methods(dataset):
    counts = json.loads(dataset.attrs["provenance_json"])["executed_group_tiles"]
    methods = sorted(counts)
    return methods[0] if len(methods) == 1 else methods, counts


def _aligned(crystal, optical, nominal, energies):
    q = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
    tensor = site_response(crystal, nominal, optical, q)
    e = np.array([2460., 2477.6, 2500.])
    shift = (e-nominal)[:, None, None, None]
    amplitude = tensor[None] + shift*np.eye(3)[None, None]*.015
    materials = {i: Material(i, str(site), OpticalConstants(e, amplitude[:, i-1]))
                 for i, site in enumerate(crystal.site_ids, 1)}
    sites = dict(zip(crystal.site_ids, materials, strict=True))
    lines = tensor[None] + (energies-nominal)[:, None, None, None]*np.eye(3)[None, None]*.015
    return materials, sites, lines


def _tensors(packet, backend, family, guard):
    nominal, crystal, optical, _, _, _, _, _ = fixture(packet)
    if guard == 1:
        crystal = Crystal.from_cif(packet/"reference/mcneill/P3HT_Kayunkid.cif", x_hkl=[1, 0, 0], z_uvw=[0, 0, 1])
    e = np.linspace(2471., 2482., 401 if family == "B" and guard == 0 else 9)
    if guard == 2:
        e = np.r_[e[::-1], e[-1]]
    materials, sites, site = _aligned(crystal, optical, nominal, e)
    hkl = [[1, 0, 0], [-1, 0, 0], [2, 0, 0], [-2, 0, 0]]
    hkl = np.array(hkl)
    tracked_hkl = hkl.copy()
    q = 2*np.pi*hkl @ np.linalg.inv(crystal.cell_A)
    settings = {"Energies": e}
    fields = Beam((0, 0, 1), fields=[[1., 0., 0.], [0., 1., 0.]])
    polar = np.arange(37)*360/37 + guard*.47
    rolls = 1+.22*np.cos(np.deg2rad(polar)*17)+.34*np.sin(np.deg2rad(polar)*2)

    def tracked(roll_method, method=backend, registry=None, shifted=False):
        return Diffraction(crystal, materials, sites, settings, beam=fields, backend=method,
                           backend_options={"recipe_registry": registry},
                           experiment=Experiment.track_bragg(tracked_hkl, roll_zero_uvw=[0, 1, 0], roll_angles_deg=polar + (.13 if shifted else 0.),
                                                             roll_weights=rolls, friedel_weight=.72,
                                                             roll_method=roll_method, f0_mode="as_tabulated"))

    if family == "R":
        names = ("explicit", "harmonic")
        reference = tracked("explicit", "numpy").run()

        def observe(plan):
            result = plan.run().to_xarray()
            return _sample(result.I_analyzed_signed.values, result.roll_method_used.item(),
                           {"J_sp_mean": result.J_sp_mean.values,
                            "imaginary_peak": result.roll_prereal_imaginary_peak.item()})

        def automatic(registry, shifted=False):
            return observe(tracked("auto", registry=registry, shifted=shifted).prepare())

        scope = json.loads(tracked("auto", registry=Path("/dev/null")).prepare().metadata_json)["roll_recipe_scope"]
        return Comparison(names, lambda name: observe(tracked(name).prepare()), lambda: reference.I_analyzed_signed.values,
                          dict(energies=e.tolist(), spin=polar.tolist(), weights=rolls.tolist(), tracked_hkl=hkl.tolist()),
                          scope=scope, automatic=automatic, channels=lambda: reference.J_sp_mean.values)

    extra = np.random.default_rng(9927).integers(-4, 5, (260, 3))
    if guard == 1:
        hkl = np.r_[hkl, extra[np.any(extra != 0, axis=1)][:253]]
        q = 2*np.pi*hkl @ np.linalg.inv(crystal.cell_A)
    def born(name, registry=None, reversed_rays=False):
        experiment = Experiment.at_q(q[::-1] if reversed_rays else q, f0_mode="as_tabulated")
        return Diffraction(crystal, materials, sites, settings, experiment=experiment, beam=fields,
                           backend=backend, backend_options={"contraction": name, "recipe_registry": registry}).prepare()

    names = ("einsum", "matmul")
    # The independent sum includes the CIF displacement on each signed ray.
    projected = (q[None, :, :] @ crystal.displacement_A2).transpose(1, 0, 2)
    variance = np.sum(projected*q[:, None, :], axis=-1)
    phase = np.exp(-1j*(q @ crystal.positions_A.T) - .5*variance)*crystal.occupancy[None]
    expected = np.einsum("qs,estv->eqtv", phase, site)

    def observe(plan):
        result = plan.run()
        return _sample(result.to_xarray().F_crystal.values, result.provenance["contraction_selected"],
                       "signed tensor amplitude")

    def oracle():
        reference = tracked("explicit", "numpy").run()
        if guard == 0:
            observed = tracked("explicit").run()
            np.testing.assert_allclose(observed.I_signed, reference.I_signed, rtol=2e-10, atol=2e-10)
        return expected

    scope = json.loads(born("auto", Path("/dev/null")).metadata_json)["recipe_scope"]
    return Comparison(names, lambda name: observe(born(name)), oracle,
                      dict(energies=e.tolist(), signed_q=q.tolist(), tracked_hkl=tracked_hkl.tolist(),
                           max_displacement_variance=float(variance.max())), scope=scope,
                      automatic=lambda registry, shifted=False: observe(born("auto", registry, shifted)))


def _ensemble(packet, backend, guard):
    source = packet/"bulk/pgBTTT_GIRXRD"
    historical = runpy.run_path(str(checked_audit(source)))
    ion = "cl" if guard == 0 else "clo4"
    structures = [row for row in rows(source/"tables/structures.csv") if row["ion"] == ion and row["state"] == "end150"]
    if guard == 2:
        structures = structures[::-1][:7]
    optical = [row for row in rows(source/"tables/factors.csv") if row["ion"] == ion]
    response = np.tile(historical["F"], (len(optical), 1)).astype(complex)
    response[:, -1] = [float(row["f1"])+1j*float(row["f2"]) for row in optical]
    q = np.linspace(.2+guard*.013, .4+guard*.009, 27+guard*6)
    positions, types = [], []
    for row in structures:
        xyz, species, _, _ = historical["read_cropped"](row)
        positions.append(xyz[:, 1].astype(float))
        types.append(species)
    weights = np.ones(len(structures))
    if guard == 2:
        weights[0] = 0
    weights /= weights.sum()
    physical = [np.column_stack((np.zeros_like(y), y, np.zeros_like(y))) for y in positions]
    rays = np.column_stack((np.zeros_like(q), q, np.zeros_like(q)))
    ensemble = Ensemble(weights)

    def run(name, registry=None, shifted=False):
        used = rays[::-1] if shifted else rays
        result, _, actual = ensemble.signed_species_power(physical, types, used, response, recipe=name,
                                                          backend=backend, recipe_registry=registry)
        return _sample(result.transpose(1, 0, 2), actual, "ordered signed powers of the original crops")

    def oracle():
        value = np.zeros((len(q), 2, len(response)))
        for y, k, w in zip(positions, types, weights, strict=True):
            for index, sign in enumerate((1., -1.)):
                amplitude = np.exp(-1j*sign*q[:, None]*y) @ response[:, k].T
                value[:, index] += w*abs(amplitude)**2
        return value

    def amplitude_audit():
        test = np.unique([0, len(q)//2, len(q)-1])
        _, candidate, _ = ensemble.signed_species_power(
            physical, types, rays[test], response, recipe="species_broadcast", backend=backend, return_amplitudes=True,
        )
        expected = np.asarray([[np.exp(-1j*sign*q[test, None]*y) @ response[:, k].T for sign in (1., -1.)]
                               for y,k in zip(positions, types, strict=True)])
        difference = candidate-expected
        peak = abs(expected).max(axis=(0, 2), keepdims=True)
        if np.any((peak == 0.) & (difference != 0.)):
            raise ValueError("species grouping changed a dark amplitude")
        scaled = abs(difference)/np.where(peak > 0., peak, 1.)
        location = np.unravel_index(scaled.argmax(), scaled.shape)
        return float(scaled[location]), dict(index=list(map(int, location)), real=float(difference[location].real),
                                             imaginary=float(difference[location].imag))

    return Comparison(("species_scalar", "species_broadcast"), run, oracle,
                      dict(ion=ion, seeds=[row["seed"] for row in structures], q=q.tolist(), weights=weights.tolist()),
                      scope=ensemble.signed_species_scope(physical, types, rays, response, backend=backend),
                      automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                      amplitude_audit=amplitude_audit)


def _jones(packet, backend, guard):
    case = list(CASES)[guard]
    make = _case(packet, case, backend)
    arms = ("incident_reuse", "compact")
    plans = {name: make(name) for name in arms}

    def run(name):
        calc, region = plans[name]
        answer = calc.backend.to_host(calc.jones(region, return_paths=True))
        return _sample(answer, calc.last_recipe, "path Jones")

    return Comparison(arms, run, lambda: _oracle(make, case)[1], dict(case=case))


def _optical(packet, backend, family, guard):
    rays = (65, 65, 5)[guard]
    repeats = (24, 60, 96)[guard]
    energy = (2477.6, 2476., 2478.2)[guard]
    cache = LatticeMomentCache(16*2**20)
    plan, contrast, edits, pure, mixed = optical_setup(packet, backend, energy, rays, repeats, cache)
    fields = pure if guard == 0 else mixed
    count = 57 if guard < 2 else 129
    angles, weights = spin_grid(count, .291+.137*guard, shaped)
    native = plan.backend
    if family == "S":
        outgoing = plan.plan.k_out[:, 1:]
        lo, hi = outgoing.min(axis=0)-.002, outgoing.max(axis=0)+.002
        axes = [np.linspace(a, b, 9) for a,b in zip(lo, hi, strict=True)]
        sampled = plan.plan.prepare_azimuth(plan.region, optical_u=axes[0], optical_v=axes[1],
                                           optical_spins=33, stencil=8, lattice_cache=cache,
                                           elastic_terms=dict(plan._terms), elastic_reference_Ainv=plan._reference)

        def run(name):
            solver = plan if name == "direct" else sampled
            kwargs = {} if name == "direct" else dict(tolerance=1e-6, check_rays=np.arange(rays))
            result = solver.run(angles, weights=weights, recipe=name, **fields, **kwargs)
            return _sample(native.to_host(result.power), sorted(result.diagnostics["executed_rays"]),
                           result.diagnostics)

        return Comparison(("direct", "sparse"), run, lambda: run("direct")[0],
                          dict(energy_eV=energy, rays=rays, repeats=repeats, angular_nodes=count,
                               admitted_power_error=1e-6), 1e-6)

    if family == "H":
        length = (16, 4, 128)[guard]
        coefficients = np.column_stack([np.ones(length), np.random.default_rng(202644+guard).uniform(-1., 1., (length, 2))])

        def direct():
            answers = []
            for x0, x1, x2 in coefficients:
                edited = plan.with_response(x0*contrast+x1*edits[0]+x2*edits[1])
                try:
                    answers.append(native.to_host(edited.run(angles, weights=weights, **fields).power))
                finally:
                    edited.release()
            return np.array(answers)

        def run(name, registry=None, shifted=False):
            result = plan.run_response_sequence(angles + (.015 if shifted else 0.), contrast, edits, coefficients[:, 1:],
                                                weights=weights, recipe=name, recipe_registry=registry, **fields)
            return _sample(native.to_host(result.power), result.diagnostics["executed"], result.diagnostics)

        scope = plan.response_sequence_scope(angles, contrast, edits, coefficients[:, 1:], weights=weights, **fields)

        def amplitude_audit():
            with native.context():
                xp = native.xp
                inc, rev = plan._channels(plan.plan, fields.get("fields"), fields.get("coherency"), fields["analyzer_basis"])
                basis = plan._response_amplitude_basis(plan.with_response(contrast), contrast, edits, angles,
                                                       dict(weights=weights, **fields), inc, rev)
                worst, location = -1., None
                for index, coeff in enumerate(coefficients):
                    actual = native.to_host(basis @ xp.asarray(coeff))
                    reference = native.to_host(signals(plan, contrast+coeff[1]*edits[0]+coeff[2]*edits[1],
                                                       angles, weights, fields))
                    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(reference))
                    error = np.nan_to_num(actual-reference)
                    peak = np.nanmax(abs(reference), axis=(0, 1))
                    if np.any((peak == 0.) & np.any(error != 0., axis=(0, 1))):
                        raise ValueError("linear response basis changed a dark channel")
                    relative = abs(error)/np.where(peak > 0., peak, 1.)
                    coord = np.unravel_index(relative.argmax(), relative.shape)
                    if relative[coord] > worst:
                        worst = float(relative[coord])
                        location = dict(edit=index, coordinate=list(map(int, coord)),
                                        real=float(error[coord].real), imaginary=float(error[coord].imag))
            return worst, location

        return Comparison(("direct_edits", "angular_gram"), run, direct,
                          dict(energy_eV=energy, rays=rays, repeats=repeats, coefficients=coefficients.tolist()),
                          scope=scope, automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                          amplitude_audit=amplitude_audit)

    from NRSS_XRD import LayeredScattering

    panel = DetectorPanel((13, 17) if guard == 0 else (3, 7), [145., .22*guard, 47.+guard],
                          [.172, .172] if guard != 1 else [.075, .075], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    beam = Beam(plan.plan.k_in, fields=pure["fields"])
    detector_rays = panel.geometry(beam, [energy]).k_out_unit.values.reshape(-1, 3)
    solver = LayeredScattering(plan.plan.stack, energy, beam.k_in, detector_rays, backend=backend, recipe="compact")
    plan = solver.prepare_azimuth(plan.region, elastic_terms=dict(plan._terms), elastic_reference_Ainv=plan._reference)
    options = dict(density_bandwidth=2, positional_tolerance=5e-7, initial_nodes=17, max_nodes=2049, **fields)
    snapshot = plan.prepare_quadrature(shaped, **options)
    edited = contrast+.06*edits[0]-.08*edits[1]

    def run(name):
        if name == "revalidate_response":
            result = snapshot.revalidate_response(edited, texture=shaped)
        else:
            exact = plan.with_response(edited)
            try:
                result = exact.average(shaped, **options)
            finally:
                exact.release()
        return _sample(native.to_host(result.power), name, result.diagnostics)

    def oracle():
        references = []
        exact = plan.with_response(edited)
        try:
            for n, shift in ((257, .743), (509, .391)):
                a, w = spin_grid(n, shift, shaped)
                references.append(native.to_host(exact.run(a, weights=w, **fields).power))
        finally:
            exact.release()
        np.testing.assert_allclose(*references, atol=1e-8*np.max(references[-1]), rtol=2e-7)
        return references[-1]

    return Comparison(("recompute", "revalidate_response"), run, oracle,
                      dict(energy_eV=energy, rays=len(detector_rays), repeats=repeats, pitch_mm=panel.pitch_mm.tolist()), 1e-6)


def _panel(packet, backend, pitch, guard):
    stack, energy, beam, region, panel = panel_fixture(packet, pitch)
    shape = panel.shape
    expect = PITCHES[pitch][2]
    if guard:
        n = 97 if guard == 1 else 33
        off = (shape[0]//2, shape[1]//2-20) if guard == 1 else (0, shape[1]//2)
        region_mask = panel.mask[off[0]:off[0]+n, off[1]:off[1]+n]
        panel = DetectorPanel((n, n), panel.reference_xyz_mm, panel.pitch_mm,
                              reference_pixel=panel.reference_pixel-np.array(off[::-1]),
                              u_hat=panel.u_hat, v_hat=panel.v_hat, mask=region_mask)
        expect = np.count_nonzero(~region_mask)
    beam_fields = beam.fields([0.])
    if guard == 1:
        beam = Beam(beam.k_in, fields=beam_fields[::-1])

    def solved(name, method=backend):
        block = 180 if name == "incident_reuse" else 2049
        if method == "numpy" and guard == 0:
            workers = min(24, len(os.sched_getaffinity(0)))
            dataset, _ = panel_full(packet, pitch, method, "process", workers, block, 1, recipe=name)
            return dataset
        return layered_panel(stack, [energy], beam, panel, [region], recipe=name, backend=method,
                             ray_block=block, analyzer_basis=[0, 1, .2])

    def run(name):
        dataset = solved(name)
        data = dataset.I_analyzed.values[0, dataset.valid.values[0]]
        assert len(data) == expect
        actual = json.loads(dataset.attrs["provenance_json"])["executed_group_tiles"]
        return _sample(data, sorted(actual), actual)

    def oracle():
        from NRSS_XRD import LayeredScattering

        compact = solved("compact")
        mask = compact.valid.values[0]
        expected = compact.I_analyzed.values[0, mask]
        sample = np.linspace(0, len(expected)-1, 17, dtype=int)
        rays = compact.k_out_unit.values[mask][sample]
        independent = LayeredScattering(stack, energy, beam.k_in, rays)
        paths = independent.jones_momentum(region).sum(axis=(-1, -2))
        physical = independent.intensity(paths, fields=beam.fields([0.]), analyzer_basis=[0, 1, .2])
        np.testing.assert_allclose(expected[sample], physical, rtol=5e-9, atol=2e-11)
        return expected

    candidate = "compact_fused" if backend == "cupy" else "incident_reuse"
    return Comparison(("compact", candidate), run, oracle,
                      dict(energy_eV=energy, shape=panel.shape, pitch_um=pitch, live=int(expect), physical_repeats=24,
                           assembly="complete synchronized labeled panel", full_aperture=guard == 0,
                           cpu_affinity=sorted(os.sched_getaffinity(0))))


def _footprint(packet, backend, family, guard, cuda_tuning=None):
    from NRSS_XRD import LayeredScattering

    stack, energy, beam, region, _ = panel_fixture(packet, 172)
    pitch = (.172, .075, .172)[guard]
    z = (1.21, -.016, -.077)[guard]
    panel = DetectorPanel((1, 7), [145., .13*guard, z], [pitch, pitch], u_hat=[0, 1, 0], v_hat=[0, 0, 1])
    options = dict(analyzer_basis=[0, 1, .2])

    def amplitude_audit():
        demo = panel.geometry(beam, [energy]).k_out_unit.values.reshape(-1, 3).copy()
        demo[:, 2] = np.maximum(demo[:, 2], 1e-5)
        demo /= np.linalg.norm(demo, axis=-1)[:, None]
        solver = LayeredScattering(stack, energy, beam.k_in, demo, recipe="compact", backend=backend)
        actual = solver.backend.to_host(solver.jones(region, return_paths=True))
        reference = solver.backend.to_host(solver.jones_momentum(region))
        residual = actual-reference
        peak = abs(reference).max(axis=0)
        if np.any((peak == 0.) & np.any(residual != 0., axis=0)):
            raise ValueError("pixel contraction changed a dark Jones path")
        scaled = abs(residual)/np.where(peak > 0., peak, 1.)
        where = np.unravel_index(scaled.argmax(), scaled.shape)
        return float(scaled[where]), dict(index=list(map(int, where)), real=float(residual[where].real),
                                          imaginary=float(residual[where].imag))

    if family == "W":
        from xarray import DataArray

        e = [energy-1.6, energy, energy+.6, energy]
        base = Beam.grazing(1.6+.06*guard, "p")
        beam = Beam(base.k_in, fields=[base.polarization, [0., 1., 0.]])
        _, crystal, _, _, _, _, _, _ = fixture(packet)
        q0 = 2*np.pi*np.linalg.norm(np.linalg.inv(crystal.cell_A)[0])
        angle = 2*np.arcsin(q0*wavelength_A(energy)/(4*np.pi)) - np.deg2rad(1.6)
        z = 145.*np.tan(angle)+.09*guard
        panel = DetectorPanel((1, 11), [145., .13*guard, z], [.72, pitch],
                              u_hat=[0, 0, 1], v_hat=[0, -1, 0], mask=[[True]+[False]*10])
        light = IlluminationSchedule(beam, EnergySchedule(e, offset_eV=.04*guard),
                                     angular_offsets_rad=np.array([[0., 0.], [.0003, -.0002]]),
                                     weights=[.41, .59], joint_energy_offsets_eV=[-.021, .041])
        bulk = data(packet/"reference/layer/optics.csv")
        sulfur = data(packet/"reference/gi/S_anomalous.csv")
        geometry_in = (region.origin_A.copy(), region.rotation.copy())
        repeat = FiniteDomain((4, 1, 1), crystal.cell_A, origin_A=-1.5*crystal.cell_A[:, 0])
        plane = bulk["delta_plane"]+1j*bulk["beta_plane"]
        normal = bulk["delta_normal"]+1j*bulk["beta_normal"]
        film = np.eye(3)[None]*np.column_stack((plane, plane, normal))[:, None, :]
        silicon = bulk["delta_Si"]+1j*bulk["beta_Si"]
        stack = LayerStack(Layer("air"), [
            Layer("P3HT", OpticalConstants(bulk["E_eV"], film, scope="bulk", quantity="index_decrement"),
                  thickness_nm=100.),
        ], Layer("Si", OpticalConstants(bulk["E_eV"], silicon, scope="bulk", quantity="index_decrement")))
        elastic = {element: (np.asarray(crystal.elements) == element).astype(float) for element in ("C", "H", "S")}

        def donors(node_energy):
            axis = sulfur["energy_eV"]
            if node_energy < axis[0] or node_energy > axis[-1]:
                raise ValueError("fixed sulfur response coverage")
            donor = {name: np.interp(node_energy, axis, sulfur[name]) for name in sulfur.dtype.names[1:]}
            grain, contrast, reference = motif(crystal, node_energy, donor)
            return [ScatteringRegion.from_crystal(
                "P3HT", grain, contrast, domain=repeat, origin_A=geometry_in[0], rotation=geometry_in[1],
                elastic_terms=elastic, elastic_reference_Ainv=reference, uniform_cell=motif_cell(grain),
            )]

        region = donors(energy)[0]
        detector = DetectorResponse(fluorescence=.00024, psf=[[.07, .78, .10]],
                                    efficiency=DataArray([.91, .83], dims="node"), throughput=.90, readout_background=.003,
                                    counts_per_photon_electron2_sr=.02)
        dose = dict(exposure_s=[.65, 1.15, .85, 1.15], beam_height_mm=.11, sample_length_mm=3.2,
                    photon_flux_hz=2.5e6, absorption_fraction=.1)
        edges = np.linalg.norm(panel.geometry(beam, [energy]).q_lab_corners_xyz.values[0, 0], axis=-1)

        def define(shifted):
            exposure = dict(dose)
            if shifted:
                exposure["exposure_s"] = [.61, 1.15, .85, 1.15]
            return prepare_layered_scan(stack, light, panel, donors, detector_response=detector,
                                        dose_options=exposure, pixel_integral=True, **options)

        definition = define(False)
        # The corrected phase bound admits orders 9, 17 and 25. All three
        # are needed to verify two successive post-support comparisons.
        max_order = 25

        def run(name, registry=None, shifted=False):
            definition_used = define(True) if shifted else definition
            tuning = cuda_tuning if name == "compact_batch" and cuda_tuning else {}
            dataset = definition_used.run(backend=backend, recipe=name, max_order=max_order, recipe_registry=registry,
                                          **tuning)
            row = reduce_scan_peak(dataset, edges, scan=1, analyzer=1, incident=0,
                                   fixed_window_Ainv=edges[[2, 7]], predicted_center_Ainv=edges[5],
                                   moving_half_width_Ainv=(edges[7]-edges[2])*.5,
                                   fit_window_Ainv=edges[[1, -1]])
            measured = dataset.I_detector.values[:, 0].copy()
            selected, counts = _tile_methods(dataset)
            return _sample(measured, selected, dict(response=(dataset, row), executed_group_tiles=counts))

        def verify_response(observed):
            measured, _, diagnostic = observed
            dataset, row = diagnostic["response"]
            n = dataset.I_node_analyzed_integral_computed.values[:, :, 0] + .00024
            v = np.nan_to_num(n, nan=0.)
            expected = .78*v+.10*np.pad(v[:, :, :-1], ((0,0),(0,0),(1,0),(0,0),(0,0)))+.07*np.pad(v[:, :, 1:], ((0,0),(0,0),(0,1),(0,0),(0,0)))
            expected *= (np.array([.91, .83])[None, :, None, None, None] * .90 *
                         dataset.intercepted_weight.values[:, :, None, None, None]*.02)
            expected = expected.sum(axis=1)+.003
            np.testing.assert_allclose(measured[:, 1:], expected[:, 1:], rtol=1e-11, atol=1e-12)
            left, right = edges[:-1], edges[1:]
            bounds = row.aperture_bounds_Ainv.values
            fractional = np.maximum(0., np.minimum(right, bounds[:, 1, None])
                                    - np.maximum(left, bounds[:, 0, None]))/(right-left)
            checked_areas = fractional[:, 1:] @ expected[1, 1:, 1, 0]
            np.testing.assert_allclose(row.observed_area.values, checked_areas, atol=1e-12, rtol=1e-11)
            np.testing.assert_allclose(row.covered_width_Ainv.values, fractional[:, 1:] @ (right-left)[1:],
                                       atol=1e-13, rtol=1e-12)
            diagnostic.update(areas=row.observed_area.values.tolist(), independent_areas=checked_areas.tolist(),
                              fit_status=row.attrs["fit_status"], q_Ainv=edges.tolist())

        def oracle():
            reference = run("compact")
            verify_response(reference)
            return reference[0]

        return Comparison(("compact", "compact_batch"), run, oracle,
                          dict(energies_eV=e, ordered_nodes=light.nodes_eV.tolist(), pitch_mm=panel.pitch_mm.tolist(),
                               max_order=max_order,
                               fit_boundary="simulated detector response and observed fixed/moving areas"),
                          scope=definition.pixel_recipe_scope(backend=backend, max_order=max_order),
                          automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                          amplitude_audit=amplitude_audit, science_check=verify_response)

    def run(name, registry=None, shifted=False):
        roi = [[True, False, True, True, True, True, True]] if shifted else None
        tuning = cuda_tuning if name == "compact_batch" and cuda_tuning else {}
        ds = layered_pixel_integral(stack, [energy], beam, panel, [region], recipe=name, backend=backend,
                                    rtol=5e-8, max_order=33, roi=roi, recipe_registry=registry, **options, **tuning)
        assert np.array_equal(ds.pixel_active, ds.valid)
        selected, counts = _tile_methods(ds)
        return _sample(ds.I_pixel_analyzed.values[0], selected,
                       dict(pixel_order=ds.pixel_order.values.tolist(), executed_group_tiles=counts))

    def oracle():
        step_u, step_v = panel.pitch_mm
        geometry = panel.geometry(beam, [energy])
        test, weights = np.polynomial.legendre.leggauss(44)
        answer = []
        for center in geometry.position_xyz_mm.values[0]:
            lo, hi = max(0., center[2]-step_v/2), center[2]+step_v/2
            yl = center[1]+test*step_u/2
            zu = (hi+lo)/2+test*(hi-lo)/2
            y, z = np.meshgrid(yl, zu, indexing="ij")
            xyz = np.column_stack((np.full(y.size, center[0]), y.ravel(), z.ravel()))
            norm = np.linalg.norm(xyz, axis=1)
            solver = LayeredScattering(stack, energy, beam.k_in, xyz/norm[:, None], recipe="compact")
            signal = solver.population([region], fields=beam.fields([0.]), **options)
            omega = weights[:, None]*weights*step_u*(hi-lo)/4*center[0]/norm.reshape(y.shape)**3
            answer.append(np.einsum("r,rce->ce", omega.ravel(), signal))
        return np.array([answer])

    return Comparison(("compact", "compact_batch"), run, oracle, dict(energy_eV=energy, horizon_mm=z, pitch_mm=pitch),
                      2e-7, scope=pixel_integral_scope(stack, [energy], beam, panel, [region], backend=backend,
                                                     rtol=5e-8, max_order=33, **options),
                      automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                      amplitude_audit=amplitude_audit)


def _spectral_comparison(packet, backend, guard, variant):
    from check_spectral_screen import setup
    from NRSS_XRD.spectral_batch import SpectralBatch

    configurations = {
        "joint": ((4,4,5,.172,0.), (7,5,9,.075,.047), (1,1,3,.172,-.051)),
        "small": ((1,1,5,.172,0.), (4,3,7,.075,-.073), (1,1,3,.075,.061)),
    }
    slots, poses, ray_count, pitch, offset = configurations[variant][guard]
    plan = setup(packet, pitch, ray_count, poses, slots, shaped_density=poses > 1, offset=offset)
    options = dict(ray_block=64, energy_block=4, pose_block=4, trial_workspace_bytes=64*2**20)

    def run(name, registry=None, shifted=False):
        used = plan if not shifted else setup(packet, pitch, ray_count, poses, slots,
                                              shaped_density=poses > 1, offset=offset+.019)
        report = used.run(recipe=name, backend=backend, recipe_registry=registry, **options)
        details = json.loads(report.attrs["provenance_json"])
        methods = details["executed_group_tiles"]
        actual = next(iter(methods)) if len(methods) == 1 else list(methods)
        if actual == "spectral_batch" and not details["spectral_batch_trace"]:
            raise ValueError("spectral execution did not evaluate optical nodes")
        return np.asarray(report.I_node_analyzed_integral), actual, dict(
            modes=details["spectral_batch_trace"], executed_group_tiles=methods)

    def oracle():
        report = plan.run(recipe="compact", backend="numpy", **options)
        return np.asarray(report.I_node_analyzed_integral)

    def parity():
        medium = resolve_backend(backend)
        indices = [(slot, row) for slot, row in zip(np.ndindex(plan.illumination.weights.shape), plan.members, strict=True)
                   if row is not None][:2]
        slots, populations = zip(*indices, strict=True)
        indices = np.flatnonzero(np.logical_and.reduce([plan._planned_support[slot] for slot in slots]))[:3]
        rays = next(g.k_out_unit.values for g in plan._geometry if g is not None).reshape(-1, 3)[indices]
        beams = [plan.illumination.beam_at(*slot) for slot in slots]
        energy = [plan.illumination.nodes_eV[slot] for slot in slots]
        worst, location = 0., {}
        with medium.context():
            batch = SpectralBatch(medium, plan.stack, energy, [beam.k_in for beam in beams], populations,
                                  plan.weights, beams, rays, plan.analyzer_basis, pose_block=4, workspace_bytes=2**24)
            _, paths = batch.evaluate(return_paths=True)
            for row, (value, beam, regions) in enumerate(zip(energy, beams, populations, strict=True)):
                scalar = LayeredScattering(plan.stack, value, beam.k_in, rays, recipe="compact")
                for column, region in enumerate(regions):
                    observed = medium.to_host(paths[column][row])
                    expected = scalar.jones_momentum(region)
                    residual = observed-expected
                    index = np.unravel_index(abs(residual).argmax(), residual.shape)
                    error = float(abs(residual[index])/max(abs(expected).max(), 1e-300))
                    if error >= worst:
                        worst = error
                        location = dict(energy_slot=row, grain=column, index=list(map(int, index)),
                                        real=float(residual[index].real), imaginary=float(residual[index].imag))
        return worst, location

    return Comparison(("direct", "spectral_batch"), run, oracle,
                      dict(energy_eV=plan.illumination.nodes_eV.tolist(), rays=ray_count, poses=poses,
                           pitch_mm=pitch, variant=variant, settings=options),
                      scope=plan.spectral_recipe_scope(backend=backend, **options),
                      automatic=lambda registry, shifted=False: run("auto", registry, shifted),
                      amplitude_audit=parity)


def comparison(family, backend, packet, guard, cuda_tuning=None, hardening=None, variant=None, pole_widths=None,
               spin_order=None):
    if family == "ET":
        return _spectral_comparison(packet, backend, guard, variant or "joint")
    if family in ("O1", "O2", "O3"):
        from qualification_oop_cases import make_comparison

        if hardening is None:
            raise ValueError("OOP needs the verified hardening manifests")
        return make_comparison(family, backend, hardening, guard, pole_widths=pole_widths, variant=variant,
                               spin_order=spin_order)
    if family in ("B", "R"):
        return _tensors(packet, backend, family, guard)
    if family == "M":
        return _ensemble(packet, backend, guard)
    if family == "E":
        return _jones(packet, backend, guard)
    if family in ("S", "H", "T"):
        return _optical(packet, backend, family, guard)
    if family in ("P172", "P075"):
        return _panel(packet, backend, int(family[1:]), guard)
    return _footprint(packet, backend, family, guard, cuda_tuning)


def screen(case, backend, samples):
    medium = resolve_backend(backend)
    started = perf_counter()
    expected = np.asarray(case.oracle())
    oracle_seconds = perf_counter()-started
    if case.prepare is not None:
        case.prepare()
    observations, times, routes = [None, None], [[], []], [None, None]
    for pair in range(samples+1):
        for arm in ((0, 1) if pair % 2 == 0 else (1, 0)):
            medium.synchronize()
            if backend == "cupy":
                start_event, end_event = medium.xp.cuda.Event(), medium.xp.cuda.Event()
                start_event.record()
            start = perf_counter()
            signal, observed, diagnostics = case.run(case.names[arm])
            if backend == "cupy":
                end_event.record()
            medium.synchronize()
            wall = (perf_counter()-start)*1000
            event = medium.xp.cuda.get_elapsed_time(start_event, end_event) if backend == "cupy" else None
            if case.science_check is not None:
                case.science_check((signal, observed, diagnostics))
            active = np.isfinite(expected)
            np.testing.assert_array_equal(np.isfinite(signal), active)
            scale = np.max(abs(expected[active]))
            if not scale > 0:
                raise ValueError("physical comparison needs populated expected channels")
            residual = np.max(abs((signal-expected)[active]))/scale
            if residual > case.numeric_tolerance:
                raise ValueError(f"reference disagreement in {case.names[arm]}: {residual}")
            observations[arm] = signal, residual
            routes[arm] = observed, diagnostics
            if pair:
                times[arm].append([wall, event])
    for arm, route in enumerate(routes):
        print(case.names[arm], route[0], median(t[0] for t in times[arm]), observations[arm][1], flush=True)
    selected = all(seen == role or seen == [role] for role, (seen, _) in zip(case.names, routes, strict=True))
    data = dict(expected=expected, baseline=observations[0][0], contender=observations[1][0])
    if case.channels is not None:
        data.update(expected_J=case.channels(), baseline_J=routes[0][1]["J_sp_mean"], contender_J=routes[1][1]["J_sp_mean"])
        routes = [(seen, "signed tracked powers and mean Jones") for seen, _ in routes]
    report = dict(backend=backend, boundary=case.context, public_scope=case.scope, arms=case.names, observed=routes, paired_ms=list(zip(*times)),
                  median_wall_ms=[median(t[0] for t in rows) for rows in times], eligibility_arms_executed=selected,
                  residual=[item[1] for item in observations], tolerance=case.numeric_tolerance,
                  oracle_seconds=oracle_seconds, full_scoring=False)
    return report, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--backend", choices=("numpy", "cupy"), required=True)
    p.add_argument("--guard", choices=(0, 1, 2), type=int, default=0)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--hardening", type=Path)
    a = p.parse_args()
    a.output.mkdir()
    result, data = screen(comparison(a.family, a.backend, a.packet, a.guard, hardening=a.hardening), a.backend, a.samples)
    (a.output/"screen.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(a.output/"arrays.npz", **data)


if __name__ == "__main__":
    main()
