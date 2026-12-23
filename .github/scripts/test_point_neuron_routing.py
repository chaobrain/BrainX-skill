"""Check the published Codex routes for focused and end-to-end tasks."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
LEGACY = r"(?i)\bbrainpy[- ._]state\b"


class PointNeuronRoutingTests(unittest.TestCase):
    def test_skill_discovery_uses_brainspike(self):
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        reviewer = json.loads(
            (ROOT / "mcp-servers/codex/skills.json").read_text(encoding="utf-8")
        )
        for name, skills in (("installer", manifest["skills"]), ("reviewer", reviewer)):
            with self.subTest(discovery=name):
                self.assertIn("brainspike", skills)
                self.assertNotIn("brainpy-state", skills)

    def test_active_point_neuron_routes_use_brainspike(self):
        routes = {
            "brainx-general-guard": (
                r"(?im)^\|\s*Point neurons\b[^|\n]*\|\s*`?BrainSpike\b"
            ),
        }
        for name, route in routes.items():
            with self.subTest(skill=name):
                skill = (ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
                self.assertRegex(skill, route)
                self.assertNotRegex(skill, LEGACY)

    def test_the_fixed_loop_is_absent_from_new_installations(self):
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("brainx-modeling-loop", manifest["skills"])
        self.assertTrue((ROOT / "archive/brainx-modeling-loop/SKILL.md").is_file())
        self.assertFalse((ROOT / "skills/brainx-modeling-loop").exists())


class MigrationMaintenanceTests(unittest.TestCase):
    def test_shared_authoring_example_uses_current_point_neuron_api(self):
        text = (ROOT / "braintools-references/braintools-input-current.md").read_text(encoding="utf-8")
        self.assertIn("brainspike.iaf_psc_alpha", text)
        self.assertNotRegex(text, r"(?m)^import brainpy\b|brainpy\.state\.LIFRef")
        self.assertIn(".in_unit(u.pA)", text)

    def test_planning_routes_do_not_reintroduce_retired_skill(self):
        text = (ROOT / "brainx-closed-loop-plan.md").read_text(encoding="utf-8")
        self.assertNotRegex(text, LEGACY)
        self.assertIn("brainspike", text)


if __name__ == "__main__":
    unittest.main()
