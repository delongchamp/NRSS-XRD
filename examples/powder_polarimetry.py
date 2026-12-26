"""Illustrative continuous solid-angle OOP powder, with joint texture and polarization edits."""

import argparse
import numpy as np

from NRSS_XRD import Beam, Layer, LayerStack, LayeredPowder, OOPConvergence, OpticalConstants, ScatteringRegion


def main(backend):
    beam = Beam.grazing(1.6, "s")
    s, p = beam.polarization, np.cross(beam.k_in, beam.polarization)
    source = np.array([s, p, (s+1j*p)/np.sqrt(2), (s-1j*p)/np.sqrt(2)])
    directions = np.array([[1., 0., .035], [1., .011, .051]])
    rays = directions/np.linalg.norm(directions, axis=-1, keepdims=True)
    optics = OpticalConstants(None, -3e-4+6e-6j, scope="bulk", quantity="susceptibility")
    stack = LayerStack(Layer("air"), [Layer("film", optics, thickness_nm=100)], Layer("substrate"))
    tensor = np.array([[[1., .2j, .1], [.2j, 2., .7], [.1, .7, .9]], np.eye(3)], complex)

    def sample(energy):
        contrast = tensor.copy()
        contrast[1] *= (-.3+.8j)/(2477.3-energy+.8j)
        return ScatteringRegion("film", [[1., 2., 3.], [2.1, -.7, 1.]], contrast, origin_A=(0, 0, -350))

    ordered = [2476., 2477.6, 2478.2, 2477.6]
    angular = OOPConvergence(48., orders=(8, 20, 31))
    request = LayeredPowder(stack, ordered, beam, rays, sample, backend=backend)
    # The two distributions have equal marginal tilt densities.
    weights = np.array([[16., 0., 0.], [16., .65, .2]])
    cold = request.run_continuous(angular, weights, fields=source, recipe="oop_blocked")
    fixed = request.prepare_continuous(angular, fields=source)
    polarized = request.prepare_continuous(angular)
    replay = fixed.run(weights, recipe="oop_power")
    edits = polarized.run(weights, fields=source, recipe="oop_gram")
    np.testing.assert_allclose(cold.power, replay.power)
    np.testing.assert_allclose(cold.power, edits.power)
    assert np.max(abs(edits.power[..., 2]-edits.power[..., 3])) > 0.
    assert np.max(abs(edits.power[0]-edits.power[1])) > 0.
    # Interference within a grain remains coherent. Distinct orientations
    # contribute power, and the circular powers require the off-diagonal coherency.
    print("distribution × energy × ray × analyzer × incident", edits.power.shape)
    print("angular residuals", edits.diagnostics["angular_residuals"])
    print("retained bytes", fixed.resident_bytes, polarized.resident_bytes)
    fixed.release()
    polarized.release()
    rebuilt = request.prepare_continuous(angular, fields=source[:2])
    new_fields = rebuilt.run(weights)
    np.testing.assert_allclose(new_fields.power, cold.power[..., :2])
    rebuilt.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    main(parser.parse_args().backend)
