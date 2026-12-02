"""Execute published native-boundary examples against independent numerical witnesses."""
import ast
from pathlib import Path
import sys
import unittest

import brainmass
import brainspike
import brainstate
import braintools
import brainunit as u
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_skill_examples import PYTHON_BLOCK, run_examples

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ROOT / "skills/package-skills"


class NativeBoundaryTests(unittest.TestCase):
    def setUp(self):
        brainstate.environ.set(precision=64)

    def test_bounded_initial_arrays_replay_each_observer_and_state(self):
        path = PACKAGES / "brainmass/references/braintools/parameter-initializer.md"
        scope = {}
        run_examples(path, scope)
        expected = np.random.default_rng(2001).uniform(0.05, 0.15, (3, 2))
        np.testing.assert_array_equal(scope["initial_activity"], expected)
        seeds = [2001, 2002, 2003]
        actual = np.stack([braintools.init.Uniform(0.05, 0.15)(
            (2,), rng=np.random.default_rng(seed)) for seed in seeds])
        oracle = np.stack([np.random.default_rng(seed).uniform(0.05, 0.15, (2,)) for seed in seeds])
        np.testing.assert_array_equal(actual, oracle)
        self.assertFalse(np.array_equal(actual, expected))  # A different draw schedule.
        model = brainmass.HopfStep(in_size=(3, 2), init_x=braintools.init.Constant(actual))
        brainstate.nn.init_all_states(model)
        np.testing.assert_array_equal(model.x.value, actual)
        model.x.value = model.x.value + 1
        brainstate.nn.init_all_states(model)
        np.testing.assert_array_equal(model.x.value, actual)
        physical = braintools.init.Uniform(-70*u.mV, -60*u.mV)(
            (3, 2), rng=np.random.default_rng(7))
        np.testing.assert_allclose(physical.to_decimal(u.mV),
            np.random.default_rng(7).uniform(-70, -60, (3, 2)), atol=1e-12)

    def test_published_pearson_guard_and_lag_alignment(self):
        path = PACKAGES / "brainmass/references/visualization-analysis-api.md"
        scope = {}
        run_examples(path, scope, "Compute a two-signal diagnostic")
        noise = np.asarray(scope["noise"])
        self.assertTrue(scope["valid"])
        self.assertAlmostEqual(scope["lag1_correlation"], np.corrcoef(noise[:-1], noise[1:])[0, 1], places=12)
        section = path.read_text(encoding="utf-8").split("## Compute a two-signal diagnostic\n", 1)[1]
        code = ast.parse(PYTHON_BLOCK.search(section)[1])
        # Replace only the example data fixture; run its published guard and metric unchanged.
        code.body = [node for node in code.body if not (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "noise" for t in node.targets))]
        example = compile(code, str(path), "exec")
        invalid_inputs = ([1.] * 4, [0.1] * 7, [0.1] * 6 + [0.2], [0., np.nan, 2.], [1.], [])
        for dtype in (np.float32, np.float64):
            for values in invalid_inputs:
                with self.subTest(dtype=dtype, values=values):
                    scope = {"noise": u.math.asarray(np.asarray(values, dtype=dtype))}
                    exec(example, scope)
                    self.assertFalse(scope["valid"])
                    self.assertTrue(np.isnan(scope["lag1_correlation"]))
        undefined = braintools.analysis.population.functional_connectivity(u.math.ones((4, 2)))
        self.assertEqual(float(undefined[0, 1]), 0.)  # Must not be interpreted as valid Pearson.

    def test_spatial_rule_matches_independent_geometry_and_distance_units(self):
        scope = {}
        run_examples(PACKAGES / "brainspike/references/spatial-connectivity.md", scope)
        coordinates = scope["coordinates"]
        xy = np.asarray(coordinates.to_decimal(u.um))
        oracle = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        distances = brainspike.spatial.pairwise_distance(coordinates, coordinates)
        np.testing.assert_allclose(distances.to_decimal(u.um), oracle, atol=1e-12)
        np.testing.assert_allclose(distances.to_decimal(u.mm), oracle/1000, atol=1e-12)
        observed = scope["edges"].get(["source", "target"])
        pairs = set(zip(observed["source"], observed["target"]))
        expected = set(zip(*np.where((oracle <= 1.01) & ~np.eye(9, dtype=bool))))
        self.assertEqual(pairs, expected)
        for radius in [0.99, 1.0, 1.01]:
            for autapses in [False, True]:
                with self.subTest(radius=radius, autapses=autapses):
                    sim = brainspike.Simulator(dt=0.1*u.ms)
                    nodes = sim.create(brainspike.iaf_psc_alpha,
                        positions=brainspike.spatial.grid([3, 3], extent=[3., 3.]))
                    sim.connect(nodes, nodes, rule=brainspike.spatial.spatial_pairwise_bernoulli(
                        1., mask=brainspike.spatial.circular(radius), allow_autapses=autapses),
                        weight=1*u.pA, delay=1*u.ms, seed=7)
                    edges = sim.get_connections(nodes, nodes).get(["source", "target"])
                    actual = set(zip(edges["source"], edges["target"]))
                    allowed = oracle <= radius
                    if not autapses:
                        allowed &= ~np.eye(9, dtype=bool)
                    self.assertEqual(actual, set(zip(*np.where(allowed))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
