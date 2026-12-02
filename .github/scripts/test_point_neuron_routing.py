"""Check the published Codex routes for focused and end-to-end tasks."""

import json
import importlib.util
import sys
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
            "brainx-modeling-loop": (
                r"(?im)^\s*-\s+`brainspike`\s+for\s+(?:all\s+)?point[- ]neurons?\b"
            ),
        }
        for name, route in routes.items():
            with self.subTest(skill=name):
                skill = (ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
                self.assertRegex(skill, route)
                self.assertNotRegex(skill, LEGACY)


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

    def test_legacy_prompts_get_common_migration_instructions(self):
        harness = ROOT / "brainx-display-cases/paired-evaluation"
        sys.path.insert(0, str(harness))
        try:
            spec = importlib.util.spec_from_file_location("migration_run_pair", harness / "run-pair.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        definition = {"shared_instructions": ["shared"], "dimensions": {}}
        case = {"setup": [], "scientific_acceptance": ["original science"]}
        import re
        candidates = list((ROOT / "brainx-display-cases").glob("*/*/prompt.md"))
        candidates += list((ROOT / "brainx-display-cases").glob("*/prompt.md"))
        prompts = [p for p in candidates
                   if re.search(LEGACY, p.read_text(encoding="utf-8"))]
        self.assertGreaterEqual(len(prompts), 8)
        for prompt in prompts:
            with self.subTest(prompt=prompt.relative_to(ROOT).as_posix()):
                original = prompt.read_bytes()
                instructions = module.build_instructions(definition, case, original.decode("utf-8"))
                self.assertEqual(instructions.count(module.MIGRATION_NOTE), 1)
                self.assertIn("original science", instructions)
                self.assertEqual(case["setup"], [])
                self.assertEqual(prompt.read_bytes(), original)
        # Both registered v2 cases retain exactly their existing instruction packet.
        existing = json.loads((harness / "cases-v2.json").read_text(encoding="utf-8"))
        for registered in existing["cases"].values():
            original_packet = "\n\n".join(existing["shared_instructions"] + registered["setup"] + [
                "Case scientific acceptance:\n" + "\n".join(registered["scientific_acceptance"]),
                "Predeclared independent dimensions:\n" + json.dumps(existing["dimensions"], indent=2),
            ])
            prompt_text = (ROOT / registered["prompt"]).read_text(encoding="utf-8")
            self.assertEqual(module.build_instructions(existing, registered, prompt_text), original_packet)
        clean = module.build_instructions(definition, case, "Use brainmass")
        self.assertNotIn(module.MIGRATION_NOTE, clean)
        # A definition with its own migration decision must not get a duplicate.
        legacy_case = dict(case, setup=["use brainspike (distribution brainspikes)"])
        self.assertNotIn(module.MIGRATION_NOTE, module.build_instructions(definition, legacy_case, "brainpy-state"))


if __name__ == "__main__":
    unittest.main()
