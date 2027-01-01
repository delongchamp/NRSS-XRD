"""Evaluate P3HT film coherence boxes and physical detector pixels on CUDA."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import gemmi
import numpy as np

from NRSS_XRD import Beam, CoherenceDomain, Crystal, Layer, LayerStack, LayeredScattering, OpticalConstants
from NRSS_XRD import DetectorPanel, ScatteringRegion, Texture, layered_pixel_integral
from NRSS_XRD.assignments import orient_site_factors
from NRSS_XRD.conventions import wavelength_A
from NRSS_XRD._tutorial_workflows import depth_average, site_model

from regenerate_materials_tutorials import lamellar_crystal, p3ht_factors


ENERGY = dict(pre=2465., low=2475., high=2477.6, post=2490.)
# Bearing and elevation in degrees. Physical width and height in mm.
VIEWS = dict(grazing=(17.5, .72, .344, 2.752), lamellar=(0., 16., .344, 12.9),
             wide=(81.7, 8., .344, 12.9))
DISTANCE = 145.
PITCH = {172: .172, 75: .075}
THICKNESS_A = 1000.
LENGTHS = (9., 1.7, 3.)
R_E_A = 2.8179403262e-5


def bulk(values):
    return OpticalConstants(None, values, scope="bulk", quantity="index_decrement")


def sample(root, energy):
    source = lamellar_crystal(root / "P3HT_McNeill/P3HT_Dudenko.cif")
    _, optics = p3ht_factors(root / "P3HT_Tilt_Controls/data/P3HT_forward_factors.csv")
    materials, sites = site_model(source, optics, tilt_deg=30., ring_sites=("S1",))
    values = {i: material.optical_constants.at([energy]) for i, material in materials.items()}
    tensor = orient_site_factors(source, sites, values)[0][0]
    crystal = Crystal(source.fractional % 1., cell=source.cell_A, elements=source.elements,
                      occupancy=source.occupancy, fractional=True)
    return crystal, tensor


def texture(crystal, name, polar_order, azimuth_count, roll_count):
    """Antipodal cosh fiber, κ=24, including both polarities and uniform roll."""
    axis = 0 if name == "edge" else 1
    reciprocal = np.linalg.inv(crystal.cell_A)
    pole = reciprocal[axis] / np.linalg.norm(reciprocal[axis])
    side = np.cross((0., 0., 1.), pole)
    azimuth = np.arange(azimuth_count)*2*np.pi/azimuth_count
    directions = np.cos(azimuth[:, None])*side + np.sin(azimuth[:, None])*np.array([0., 0., 1.])
    node, weight = np.polynomial.legendre.leggauss(polar_order)
    cos_beta = np.arcsinh((node + 1)/2 * np.sinh(24.))/24.
    poles = cos_beta[:, None, None]*pole + np.sqrt(1 - cos_beta**2)[:, None, None]*directions
    poles = poles.reshape(-1, 3)
    return Texture.from_inverse_poles(np.concatenate((poles, -poles)),
                                     roll_deg=np.arange(roll_count)*360./roll_count,
                                     crystal_datum=(0., 0., 1.),
                                     weights=np.tile(np.repeat(weight, azimuth_count), 2))


def stack_at(crystal, tensors, energy, grains, *, vacuum=False):
    if vacuum:
        return LayerStack(Layer("air"), [Layer("film", thickness_nm=THICKNESS_A/10)], Layer("Si"))
    factor = R_E_A * wavelength_A(energy)**2 / (2*np.pi)
    mean = np.einsum("a,aij->ij", crystal.occupancy, tensors)
    rotated = grains.rotations @ mean @ grains.rotations.transpose(0, 2, 1)
    density = np.einsum("p,pij->ij", grains.weights, rotated) / np.linalg.det(crystal.cell_A)
    normal = density[2, 2]
    plane = (np.trace(density) - normal)/2
    axial = np.diag([plane, plane, normal])
    np.testing.assert_allclose(density, axial, atol=2e-13, rtol=1e-10)
    np.testing.assert_allclose(np.trace(density), np.trace(mean)/np.linalg.det(crystal.cell_A))
    silicon_f1, silicon_f2 = gemmi.cromer_liberman(14, energy)
    silicon = factor*8/(5.431**3)*(14 + silicon_f1 + 1j*silicon_f2)
    return LayerStack(Layer("air"),
                      [Layer("film", bulk(factor * axial.conj()), thickness_nm=THICKNESS_A/10)],
                      Layer("Si", bulk(silicon)))


def ray_direction(bearing, elevation):
    b, a = np.deg2rad([bearing, elevation])
    return np.array([np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)])


def detector_grid(view, pitch_um, order):
    """Quadrature within the intersection of each pixel and the matched physical strip."""
    bearing, elevation, width, height = VIEWS[view]
    center = DISTANCE*ray_direction(bearing, elevation)
    u = ray_direction(bearing + 90, 0)
    v = np.cross(center/DISTANCE, u)
    pitch = PITCH[pitch_um]
    x, y = [np.arange(-np.ceil(span/2/pitch), np.ceil(span/2/pitch) + 1)*pitch
            for span in (width, height)]
    x = x[abs(x) - pitch/2 < width/2]
    y = y[abs(y) - pitch/2 < height/2]
    uv = np.stack(np.meshgrid(x, y), axis=-1)
    extent = np.array([width, height])/2
    left = np.maximum(uv - pitch/2, -extent)
    right = np.minimum(uv + pitch/2, extent)
    sample, weights = np.polynomial.legendre.leggauss(order)
    nodes = np.stack(np.meshgrid(sample, sample), axis=-1).reshape(order**2, 2)
    midpoint = (left + right)/2
    half_width = (right - left)/2
    q_uv = midpoint[..., None, :] + half_width[..., None, :] * nodes
    xyz = center + q_uv @ np.stack((u, v))
    radial = np.linalg.norm(xyz, axis=-1)
    rays = xyz/radial[..., None]
    omega = (np.prod(half_width, axis=-1)[..., None] * np.outer(weights, weights).ravel()
             * DISTANCE/radial**3)
    if np.any(rays[..., 2] <= 0):
        raise ValueError("detector strip includes the horizon")
    return uv, rays, omega


def fields_at(incidence):
    beams = [Beam.grazing(incidence, mode) for mode in "sp"]
    return beams[0].k_in, np.stack([beam.polarization for beam in beams])


def solve_box(crystal, tensors, energy, stack, rays, orientations, weights, depth_order, *,
              lengths=LENGTHS, incidence=1.6, backend="cupy", workspace=256*2**20,
              phase=(None, None, None)):
    """Sum both outgoing analyzer powers, then mix independent poses and depths."""
    domain = CoherenceDomain(lengths, phase=phase)
    incident, fields = fields_at(incidence)
    plan = LayeredScattering(stack, energy, incident, rays, backend=backend, trial_workspace_bytes=workspace)
    node, mass = np.polynomial.legendre.leggauss(depth_order)
    result = plan.backend.xp.zeros((len(rays), 2))
    for pose, weight in zip(orientations, weights, strict=True):
        vertices = domain.resolve(crystal.cell_A, rotation=pose).vertices_A
        clearance = abs(vertices[:, 2]).max()
        half_range = THICKNESS_A/2 - clearance
        if half_range <= 0:
            raise ValueError("coherence box crosses the film interfaces")
        for depth, w in zip(THICKNESS_A/2 + half_range*node, mass/2, strict=True):
            region = ScatteringRegion.from_crystal("film", crystal, tensors, domain=domain,
                                                   rotation=pose, origin_A=[0, 0, -depth],
                                                   window_reference="uniform")
            per_cell, _, _, info = plan.window_power(region, fields=fields, method="path_fast")
            result += per_cell.sum(axis=1) * weight*w
    plan.backend.synchronize()
    return plan.backend.to_host(result), info


def runtime(cp):
    free, total = cp.cuda.runtime.memGetInfo()
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return dict(gpu=properties["name"].decode(), driver=cp.cuda.runtime.driverGetVersion(),
                cuda=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__, total_bytes=total,
                free_bytes=free, pool_bytes=cp.get_default_memory_pool().total_bytes())


def feasibility(root, output, cp):
    energy = ENERGY["high"]
    crystal, tensor = sample(root, energy)
    grains = texture(crystal, "edge", 2, 4, 4)
    stack = stack_at(crystal, tensor, energy, grains)
    checks = []
    for view, pitch in product(("grazing", "wide"), PITCH):
        uv, directions, omega = detector_grid(view, pitch, 2)
        rays = directions[len(uv)//2-1:len(uv)//2+2, len(uv[0])//2].reshape(-1, 3)
        used = grains.rotations[:1]
        start = perf_counter()
        gpu, info = solve_box(crystal, tensor, energy, stack, rays, used, [1.], 1)
        elapsed = perf_counter() - start
        cpu, _ = solve_box(crystal, tensor, energy, stack, rays, used, [1.], 1, backend="numpy")
        np.testing.assert_allclose(gpu, cpu, rtol=1e-7, atol=1e-10*np.max(cpu))
        row = dict(view=view, pitch_um=pitch, rays=len(rays), seconds=elapsed, power_range=[gpu.min(), gpu.max()],
                   max_abs_cpu_gpu=float(abs(gpu - cpu).max()), route=info["executed"],
                   peak_pool_bytes=cp.get_default_memory_pool().total_bytes())
        checks.append(row)
        filename = f"{view}-{pitch}-benchmark.npz"
        np.savez_compressed(output / filename, rays=rays, gpu_e2=gpu, cpu_e2=cpu)
        print(row, flush=True)
    (output / "feasibility.json").write_text(json.dumps({"runtime": runtime(cp), "checks": checks}, indent=2))


def critical_probe(root, output):
    path = root / "P3HT_Yoneda_test"
    optics = np.loadtxt(path / "optics.csv", skiprows=1, delimiter=",")
    old = np.loadtxt(path / "S_angular_trace.csv", skiprows=1, delimiter=",")
    energy = ENERGY["high"]
    row = optics[np.argmin(abs(optics[:, 0] - energy))]
    np.testing.assert_allclose(row[0], energy)
    plane, normal, silicon = row[1::2] + 1j*row[2::2]
    stack = LayerStack(Layer("air"), [Layer("film", bulk(np.diag([plane, plane, normal])),
                                          thickness_nm=100.)], Layer("Si", bulk(silicon)))
    angle = old[:, 0]
    incident, _ = fields_at(1.6)
    k = 2*np.pi/wavelength_A(energy)
    c1, c2 = incident[0], np.cos(np.deg2rad(angle))
    in_plane = 1.65574
    bearing = np.arccos(np.clip((c1**2 + c2**2 - (in_plane/k)**2)/(2*c1*c2), -1, 1))
    rays = np.column_stack((c2*np.cos(bearing), c2*np.sin(bearing), np.sin(np.deg2rad(angle))))
    plan = LayeredScattering(stack, energy, incident, rays)
    vacuum = LayerStack(Layer("air"), [Layer("film", thickness_nm=100.)], Layer("Si"))
    reference = LayeredScattering(vacuum, energy, incident, rays).probe("film").sum(axis=1)
    profile = plan.probe("film").sum(axis=1)/reference
    mu = 4*np.pi*plane.imag/wavelength_A(energy)
    scalar = depth_average(mu, 1000., -incident[2], rays[:, 2])
    # Independent half-space s reflection using the passive square root.
    root_z = np.sqrt((1-plane.conjugate())**2 - c2**2)
    r_s = abs((rays[:, 2] - root_z)/(rays[:, 2] + root_z))**2
    half_space = LayerStack(Layer("air"), [], Layer("half-space", bulk(plane)))
    ref_s = half_space.solve(energy, angle, "s").reflectivity
    np.testing.assert_allclose(r_s, ref_s, atol=2e-10)
    np.savetxt(output / "archived_probe.csv", np.column_stack((angle, k*(-incident[2]+rays[:, 2]),
                                                               profile, scalar, r_s)),
               header="exit_deg,qz_Ainv,s_relative,p_relative,straight_relative,Fresnel_Rs",
               delimiter=",", comments="")
    np.testing.assert_allclose(profile[:, 1], old[:, 1], atol=2e-8, rtol=1e-8)
    i = np.argmax(profile[:, 1])
    return dict(maximum_exit_deg=angle[i], p_relative=profile[i, 1],
                max_archive_abs_error=float(abs(profile[:, 1]-old[:, 1]).max()), max_Fresnel_abs_error=float(max(abs(r_s-ref_s))))


def controls(root, output, cp):
    energy = ENERGY["high"]
    crystal, tensors = sample(root, energy)
    incident, fields = fields_at(1.6)
    box = CoherenceDomain(LENGTHS)
    pose = texture(crystal, "edge", 1, 4, 4).rotations[0]
    rays = np.stack((ray_direction(17.5, .55), ray_direction(0, 16.)))
    vacuum = LayerStack(Layer("air"), [Layer("film", thickness_nm=100.)], Layer("Si"))
    cuda, info = solve_box(crystal, tensors, energy, vacuum, rays, [pose], [1.], 1)
    q = 2*np.pi/wavelength_A(energy)*(rays - incident)
    born = box.born(crystal.cell_A, crystal.fractional, q, tensors,
                    center_A=(0., 0., -500.), rotation=pose, reference="uniform")
    from NRSS_XRD.polarization import outgoing_analyzers
    analyzer, _ = outgoing_analyzers(incident, rays, None, default="surface")
    projection = np.einsum("rai,sj->rasij", analyzer, fields).reshape(len(rays), 2, 2, 9)
    independent = np.einsum("rasi,rij,rasj->rs", projection, born.per_cell, projection.conj()).real
    np.testing.assert_allclose(cuda, independent, rtol=1e-7, atol=1e-10*independent.max())
    try:
        region = ScatteringRegion.from_crystal("film", crystal, tensors, domain=box, origin_A=[0,0,0])
        LayeredScattering(vacuum, energy, incident, rays).window_statistics(region)
        raise AssertionError("unsupported box was accepted")
    except ValueError as err:
        if "crosses layer" not in str(err):
            raise

    # Deterministic finite region in an isotropic slab.
    isotropic = 4e-5 + 2e-6j
    stack = LayerStack(Layer("air"), [Layer("film", bulk(isotropic), thickness_nm=100.)], Layer("Si"))
    s_beam = Beam.grazing(1.6, "s")
    detector = DetectorPanel((1, 3), [145., 0., 10.], [.075, .075], u_hat=[0,1,0], v_hat=[0,0,1])
    region = ScatteringRegion("film", [[0., 0., -240.], [0., 2., -241.]], [1., -.3])
    data = {}
    for model in ("born", "straight", "dwba"):
        dataset = layered_pixel_integral(stack, [energy], s_beam, detector, [region],
                                         propagation=model, backend="cupy")
        if not np.all(dataset.pixel_resolved):
            raise RuntimeError(f"{model} deterministic pixels did not converge")
        data[model] = dataset.I_raw.values.ravel().tolist()

    mu = 4*np.pi*isotropic.imag/wavelength_A(energy)
    sines = np.sin(np.deg2rad([.25,.55,.9,10.]))
    d, w = np.polynomial.legendre.leggauss(256)
    rate = mu * (1/-incident[2] + 1/sines)
    analytic = depth_average(mu, 1000., -incident[2], sines)
    np.testing.assert_allclose(np.exp(-(500*(d+1))[:,None]*rate) .T @ (w/2), analytic,
                               rtol=1e-11, atol=1e-12)
    np.testing.assert_array_equal(depth_average(0., 1000., -incident[2], sines), np.ones(len(sines)))
    p = critical_probe(root, output)
    record = {"vacuum_gpu_vs_independent_born": float(abs(cuda-independent).max()),
              "vacuum_bright_reference": float(independent.max()), "vacuum_recipe": info["executed"],
              "deterministic_pixel": data, "probe": p, "runtime": runtime(cp)}
    (output / "controls.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


def geometry_audit(root, output):
    crystal, tensors = sample(root, ENERGY["high"])
    rows = np.array([[1,0,0], [0,2,0], [0,0,2], [-1,0,0], [0,-2,0], [0,0,-2]])
    q = 2*np.pi*rows @ np.linalg.inv(crystal.cell_A)
    d = np.linalg.norm(q, axis=1)
    phase = np.exp(-1j*q @ crystal.positions_A.T) * crystal.occupancy
    norm = np.linalg.norm(np.einsum("ha,aij->hij", phase, tensors), axis=(1, 2))
    angle = np.rad2deg(2*np.arcsin(d*wavelength_A(ENERGY["high"])/(4*np.pi)))
    np.savetxt(output / "reflections.csv", np.column_stack((rows, q, d, angle, norm)), delimiter=",",
               comments="", header="h,k,l,qx_Ainv,qy_Ainv,qz_Ainv,q_Ainv,total_angle_deg,F_norm_e")
    audit = {}
    for name in ("edge", "face"):
        config = texture(crystal, name, 2, 4, 4)
        stack = stack_at(crystal, tensors, ENERGY["high"], config)
        eps = stack.layers[1].permittivity(ENERGY["high"])
        decrement = 1. - np.sqrt(eps).conj()
        domain = CoherenceDomain(LENGTHS)
        clearance = [abs(domain.resolve(crystal.cell_A, rotation=r).vertices_A[:, 2]).max()
                     for r in config.rotations]
        audit[name] = dict(poses=len(config.weights), mass=config.coverage,
                           delta=decrement.real.tolist(), beta=decrement.imag.tolist(),
                           maximum_half_height_A=max(clearance))
    audit["number_density_Ainv3"] = len(crystal.elements)/np.linalg.det(crystal.cell_A)
    audit["crystal_density_g_cm3"] = sum(gemmi.Element(e).weight for e in crystal.elements)/(0.602214076*np.linalg.det(crystal.cell_A))
    audit["views"] = {}
    incident, _ = fields_at(1.6)
    for name in VIEWS:
        proposals = []
        for pitch in PITCH:
            uv, rays, omega = detector_grid(name, pitch, 2)
            transfer = 2*np.pi/wavelength_A(ENERGY["high"])*(rays - incident)
            proposals.append(dict(pitch_um=pitch, pixels=uv.shape[0]*uv.shape[1],
                                  area_sr=float(omega.sum()), q_min_Ainv=transfer.reshape(-1,3).min(0).tolist(),
                                  q_max_Ainv=transfer.reshape(-1,3).max(0).tolist()))
        np.testing.assert_allclose(proposals[0]["area_sr"], proposals[1]["area_sr"], rtol=1e-10)
        audit["views"][name] = proposals
    (output / "geometry.json").write_text(json.dumps(audit, indent=2))
    return audit


def convergence(root, output, cp):
    audit = geometry_audit(root, output)
    energy = ENERGY["high"]
    crystal, tensors = sample(root, energy)
    config = texture(crystal, "edge", 2, 4, 4)
    stack = stack_at(crystal, tensors, energy, config)
    rays = np.stack([ray_direction(17.5, a) for a in (.48, .55, .65)])
    poses = config.rotations
    results = {}
    for name, size, depth in (("initial", 1, 1), ("pose_check", 4, 1), ("depth_check", 1, 5)):
        start = perf_counter()
        power, _ = solve_box(crystal, tensors, energy, stack, rays, poses[:size],
                             config.weights[:size]/config.weights[:size].sum(), depth)
        elapsed = perf_counter() - start
        results[name] = dict(power_e2=power.tolist(), seconds=elapsed, poses=size, depth=depth)
        print(name, results[name], flush=True)
    initial = np.array(results["initial"]["power_e2"])
    for name in ("pose_check", "depth_check"):
        results[name]["max_relative_difference"] = float(
            np.max(abs(np.array(results[name]["power_e2"])/initial-1)))
    # At the same retained pose, compare detector quadrature for a separate
    # fixed-registration control. The random-phase timing above determines
    # the budget for the full texture and depth refinements.
    pixels = []
    for pitch, order in product(PITCH, (1, 2, 4)):
        uv, q, omega = detector_grid("grazing", pitch, order)
        line = slice(len(uv)//2-1, len(uv)//2+2)
        column = len(uv[0])//2
        sub = q[line, column]
        active = omega[line, column]
        pow_e2, _ = solve_box(crystal, tensors, energy, stack, sub.reshape(-1,3),
                              poses[:1], [1.], 1, phase=(.5,.5,.5))
        integrated = np.einsum("rnp,rn->rp", pow_e2.reshape(*active.shape, 2), active)
        pixels.append(dict(pitch_um=pitch, order=order, e2_sr=integrated.tolist(),
                           positions_mm=uv[line, column, 1].tolist(), omega_sr=active.sum(1).tolist()))
    for pitch in PITCH:
        refinements = [x for x in pixels if x["pitch_um"] == pitch]
        before, after = (np.array(x["e2_sr"]).sum(axis=0) for x in refinements[1:])
        refinements[-1]["max_relative_difference_from_order_2"] = float(abs(after/before-1).max())
    exact_ray_time = results["pose_check"]["seconds"] / (4*len(rays))
    nodes = sum(p["pixels"] for view in audit["views"].values() for p in view)*4
    lower_hours = nodes*len(ENERGY)*2*len(config.weights)*exact_ray_time/3600.
    (output / "convergence.json").write_text(json.dumps(dict(random_phase_checks=results,
        fixed_registration_pixels=pixels, runtime=runtime(cp), exact_ray_seconds=exact_ray_time,
        estimated_core_hours_depth_order_1=lower_hours, integrated_target_relative=.01,
        location_target_deg=np.rad2deg(.075/DISTANCE)/4), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--controls", action="store_true", help="Run independent field and propagation controls")
    modes.add_argument("--convergence", action="store_true", help="Measure independent sampling changes")
    parser.add_argument("source", type=Path, help="local root containing the CIF and optical inputs")
    parser.add_argument("output", type=Path, help="directory for native files and numerical audit")
    args = parser.parse_args()
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("zero CUDA devices are visible")
        cp.arange(4).sum().item()
    except (ImportError, RuntimeError) as error:
        parser.exit(2, f"CUDA with CuPy is required for the P3HT film generation: {error}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.controls:
        controls(args.source, args.output, cp)
    elif args.convergence:
        convergence(args.source, args.output, cp)
    else:
        feasibility(args.source, args.output, cp)


if __name__ == "__main__":
    main()
