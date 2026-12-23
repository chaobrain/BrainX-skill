import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/brainx-research/scripts"
sys.path.insert(0, str(SCRIPTS))

import local_decay
from tree import append_record, budget_view, make_record, read_tree, record_path


class ResearchTreeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_append_is_idempotent_and_changed_record_keeps_old_revision(self):
        root = make_record("study", "protocol", "study", {}, {"goal": "frozen"})
        first = append_record(self.directory, root)
        self.assertEqual(append_record(self.directory, root), first)
        revised = make_record("study", "protocol", "study", {"parent": first}, {"goal": "revised"})
        second = append_record(self.directory, revised)
        self.assertNotEqual(first, second)
        self.assertEqual(read_tree(self.directory, [second]), {first: root, second: revised})

    def test_missing_and_wrong_kind_references_fail(self):
        invalid = make_record("spec", "run_spec", "study", {"protocol": "study@" + 64 * "1"}, {"seed": 17})
        with self.assertRaises(FileNotFoundError):
            append_record(self.directory, invalid)
        root = make_record("study", "protocol", "study", {}, {"goal": "frozen"})
        ref = append_record(self.directory, root)
        wrong = make_record("result", "run", "study", {"spec": ref}, {"status": "succeeded"})
        with self.assertRaisesRegex(ValueError, "Invalid spec"):
            append_record(self.directory, wrong)

    def test_modified_frozen_record_fails_read(self):
        root = make_record("study", "protocol", "study", {}, {"goal": "frozen"})
        ref = append_record(self.directory, root)
        path = record_path(self.directory, ref)
        path.write_bytes(path.read_bytes().replace(b"frozen", b"forged"))
        with self.assertRaisesRegex(ValueError, "identity"):
            read_tree(self.directory, [ref])
        with self.assertRaisesRegex(ValueError, "Conflicting content"):
            append_record(self.directory, root)
        self.assertIn(b"forged", path.read_bytes())

    def test_budget_deduplicates_actual_execution_and_preserves_unknowns(self):
        def observed(run_id, seconds, *, scope="local", root="study"):
            return make_record("run", "run", root, {}, {
                "backend": "cpu", "execution_scope": scope, "execution_id": run_id,
                "actual_usage": {"wall_seconds": seconds},
            })

        history = {
            "first": observed("same-job", 2.0),
            "same-execution-another-observation": observed("same-job", 2.0),
            "independent-repeat": observed("new-job", 2.0),
            "same-id-other-scope": observed("same-job", 1.0, scope="another-site"),
            "other-research": observed("same-job", 200.0, root="elsewhere"),
        }
        options = dict(approved=10.0, in_flight=1.0, reserve=2.0, history_complete=True)
        result = budget_view(history, "study", "wall_seconds", **options)
        self.assertEqual(result["confirmed_usage"], 5.0)
        self.assertEqual(result["remaining_estimate"], 2.0)

        history["conflict"] = observed("same-job", 3.0)
        history["unmetered"] = observed("unknown-job", None)
        unresolved = budget_view(history, "study", "wall_seconds", **options)
        self.assertEqual(unresolved["unknown_records"], ["unmetered"])
        self.assertEqual(unresolved["conflicting_executions"], [("cpu", "local", "same-job")])
        self.assertIsNone(unresolved["remaining_estimate"])


@unittest.skipUnless(importlib.util.find_spec("brainstate"), "requires BrainState and CPU JAX")
class LocalDecayTests(unittest.TestCase):
    def test_incomplete_and_incompatible_observations_are_inconclusive(self):
        decay = local_decay.evaluation_module()
        params = {**local_decay.PARAMETERS, "tolerance_mv": 1e-4}
        observations = [
            {"voltage_unit": "mV", "voltage": [20.0]},
            {"voltage_unit": "V", "voltage": [20.0] * (params["steps"] + 1)},
            {"voltage_unit": "mV", "voltage": [float("nan")] * (params["steps"] + 1)},
        ]
        for observation in observations:
            self.assertEqual(decay.evaluate(observation, **params)["result"], "INCONCLUSIVE")

    def test_real_positive_negative_replay_and_unreadable_evidence(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            success = local_decay.run_demo(directory, 1e-4)
            first = local_decay.check_evidence(directory, success)
            self.assertNotIn("status", first)
            self.assertEqual(first["evaluation"], "PASS")
            self.assertEqual(first["independent_review"], "NOT_REQUIRED")
            self.assertEqual(first["execution"], "REPORTED_SUCCEEDED")
            self.assertNotIn("qualification", local_decay.markdown(first))
            self.assertEqual(local_decay.check_evidence(directory, success), first)
            self.assertFalse((directory / "receipts").exists())

            strict = local_decay.run_demo(directory, 1e-12)
            second = local_decay.check_evidence(directory, strict)
            self.assertNotEqual(second["run_ref"], first["run_ref"])
            self.assertEqual(second["evaluation"], "FAIL")

            records = directory / "research"
            frozen = read_tree(records, [strict])
            assessment = frozen[second["assessment_ref"]]
            forged = append_record(records, {**assessment, "content": {**assessment["content"], "result": "PASS"}})
            conclusion = frozen[strict]
            forged_conclusion = append_record(records, {
                **conclusion, "refs": {**conclusion["refs"], "assessment": forged},
            })
            rejected = local_decay.check_evidence(directory, forged_conclusion)
            self.assertEqual(rejected["evaluation"], "UNKNOWN")
            self.assertIn("Recorded assessment differs from recomputation", rejected["missing"])

            record_path(records, first["run_ref"]).unlink()
            self.assertEqual(local_decay.check_evidence(directory, success)["evaluation"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
