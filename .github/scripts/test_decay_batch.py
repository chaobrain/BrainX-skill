from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/brainx-research/scripts"
sys.path.insert(0, str(SCRIPTS))

import decay_batch
import decay_followup
from frontier_view import coverage, markdown
from tree import append_record, make_record, read_tree


class DecayBatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_empty_history_and_concurrent_candidate_decisions(self):
        self.enterContext(patch.object(decay_batch, "environment", return_value={"device": "cpu", "fixture": "structure"}))
        spec = decay_batch.prepare(self.directory)
        before = decay_batch.check(self.directory, spec, [])
        self.assertEqual({item["status"] for item in before["items"]}, {"UNKNOWN"})
        start = decay_batch.decision(self.directory, spec, "fast", "PRIORITIZE", "Collect a numerical baseline")
        left = decay_batch.decision(self.directory, spec, "fast", "PRUNE", "One recorded decision", supersedes=start)
        right = decay_batch.decision(self.directory, spec, "fast", "DEFER", "Another recorded decision", supersedes=start)
        view = decay_batch.check(self.directory, spec, [right, left])
        self.assertEqual(view["candidates"]["fast"]["action"], "CONFLICT")
        self.assertEqual(view["conflicts"][0]["refs"], sorted([left, right]))
        history = {entry["ref"]: entry for entry in view["candidates"]["fast"]["decision_history"]}
        self.assertEqual(set(history), {start, left, right})
        self.assertEqual(history[left]["supersedes"], start)
        self.assertEqual(history[right]["supersedes"], start)
        self.assertIsNone(history[start]["evidence"])
        self.assertEqual(view, decay_batch.check(self.directory, spec, [left, right]))
        with self.assertRaisesRegex(ValueError, "same frozen candidate"):
            decay_batch.decision(self.directory, spec, "slow", "PRUNE", "Different candidate", supersedes=start)

    @unittest.skipUnless(find_spec("brainstate"), "requires BrainState and CPU JAX")
    def test_four_actual_observations_two_not_run_and_partial_history(self):
        spec = decay_batch.prepare(self.directory)
        selection = ["fast-17", "fast-29", "reference-17", "slow-29"]
        with self.assertRaisesRegex(ValueError, "unique observations"):
            decay_batch.probe(self.directory, spec, ["fast-17", "fast-17"])
        first = decay_batch.probe(self.directory, spec, selection)
        started = decay_batch.check(self.directory, spec, [first["start_ref"]])
        self.assertEqual([item["item"] for item in started["items"] if item["status"] == "UNKNOWN"], selection)
        refs = [first["run_ref"], *first["assessment_refs"]]
        result = decay_batch.check(self.directory, spec, refs)
        self.assertEqual(len(result["items"]), 6)
        self.assertEqual(len(first["assessment_refs"]), 4)
        self.assertEqual([item["item"] for item in result["items"] if item["status"] == "NOT_EXECUTED"],
                         ["reference-29", "slow-17"])
        self.assertEqual({item["executions"][0]["evaluation"] for item in result["items"]
                          if item["status"] == "SUCCEEDED"}, {"PASS"})
        run = read_tree(self.directory, refs)[first["run_ref"]]
        self.assertEqual(result["budget"]["confirmed_usage"], run["content"]["actual_usage"]["wall_seconds"])
        conflicting_run = append_record(self.directory, make_record(run["id"], "run", run["root"], run["refs"], {
            **run["content"], "actual_usage": {"wall_seconds": run["content"]["actual_usage"]["wall_seconds"] + 1},
        }))
        conflict = decay_batch.check(self.directory, spec, [*refs, conflicting_run])
        self.assertEqual(conflict["conflicts"][0]["kind"], "run")
        self.assertEqual(conflict["items"][0]["status"], "UNKNOWN")
        self.assertEqual(conflict["budget"]["confirmed_usage"], 0)

        repeat = decay_batch.probe(self.directory, spec, selection)
        combined = decay_batch.check(self.directory, spec, [*refs, repeat["run_ref"], *repeat["assessment_refs"]])
        self.assertEqual(len(combined["items"][0]["executions"]), 2)
        self.assertGreater(combined["budget"]["confirmed_usage"], result["budget"]["confirmed_usage"])

        supplement = decay_batch.probe(self.directory, spec, ["reference-29", "slow-17"])
        filled = decay_batch.check(self.directory, spec, [*refs, supplement["run_ref"], *supplement["assessment_refs"]])
        displayed = coverage(filled)
        self.assertEqual(displayed["coverage"], {"expected": 6, "observed": 6})
        self.assertEqual({row["status"] for row in displayed["items"]}, {"SUCCEEDED"})
        self.assertEqual({row["status"] for row in filled["items"]}, {"UNKNOWN"})

        expected = "An evaluated observation for reference seed 29"
        deferred = decay_batch.decision(self.directory, spec, "reference", "DEFER", "Await the omitted seed",
                                        expected=expected)
        evidence_ref = supplement["assessment_refs"][0]
        updated = decay_batch.decision(self.directory, spec, "reference", "REACTIVATE", "The omitted seed passed",
                                       evidence=evidence_ref, supersedes=deferred)
        # A decision alone must resolve its original choice and actual evidence through exact references.
        traced = decay_batch.check(self.directory, spec, [updated])
        candidate = traced["candidates"]["reference"]
        self.assertEqual(candidate["decision_refs"], [updated])
        history = {entry["ref"]: entry for entry in candidate["decision_history"]}
        self.assertEqual(history[deferred]["expected"], expected)
        self.assertEqual(history[updated]["supersedes"], deferred)
        self.assertEqual(history[updated]["evidence"], {"assessment_ref": evidence_ref,
                         "run_ref": supplement["run_ref"], "item": "reference-29", "result": "PASS"})
        rendered = markdown(coverage(traced))
        self.assertIn(expected, rendered)
        self.assertIn(f"Observed reference-29: PASS ({evidence_ref}, Run {supplement['run_ref']})", rendered)

        record = read_tree(self.directory, [first["assessment_refs"][0]])[first["assessment_refs"][0]]
        forged = append_record(self.directory, make_record(record["id"], "assessment", record["root"],
                               record["refs"], {**record["content"], "result": "FAIL"}))
        with self.assertRaisesRegex(ValueError, "differs from recomputation"):
            decay_batch.check(self.directory, spec, [forged])

    @unittest.skipUnless(find_spec("brainstate"), "requires BrainState and CPU JAX")
    def test_composition_retains_mixture_when_an_ablation_fails(self):
        original = decay_batch.prepare(self.directory)
        discovery = decay_batch.probe(self.directory, original, [item["id"] for item in decay_batch.design()])
        spec = decay_followup.prepare(self.directory, original, [discovery["run_ref"]], decay_followup.COMPOSITION)
        decay = decay_followup.evaluation_module()
        simulate = decay.simulate
        calls = 0

        def reject_first_ablation(**parameters):
            nonlocal calls
            calls += 1
            if calls == 3:
                parameters["dt_ms"] = parameters["tau_ms"] + 1
            return simulate(**parameters)

        with patch.object(decay_followup, "evaluation_module", return_value=decay):
            with patch.object(decay, "simulate", side_effect=reject_first_ablation):
                report = decay_followup.run(self.directory, spec)

        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["item_statuses"]["mixture-17"], "SUCCEEDED")
        self.assertEqual(report["item_statuses"]["without-fast-17"], "FAILED")
        self.assertNotIn("without-fast-17", report["terminal_differences_mv"])
        self.assertIn("without-slow-17", report["terminal_differences_mv"])
        self.assertNotIn("without-fast-17", {row["item"] for row in report["assessments"]})
        run = read_tree(self.directory, [report["run_ref"]])[report["run_ref"]]
        self.assertIn("Expected 0 < dt <= tau", run["content"]["outcomes"]["without-fast-17"]["reason"])


if __name__ == "__main__":
    unittest.main()
