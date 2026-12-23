"""P3 fixture exercises real detached signature verification, with temporary test actors."""

from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/brainx-research/scripts"
sys.path.insert(0, str(SCRIPTS))
import formal
from local_decay import execute_demo, prepare_demo
from review import NAMESPACE
from tree import append_record, digest, encode, make_record, read_tree, record_path


@unittest.skipUnless(shutil.which("ssh-keygen"), "requires OpenSSH signatures")
class FormalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = TemporaryDirectory()
        cls.addClassCleanup(cls.sandbox.cleanup)
        cls.root = Path(cls.sandbox.name)
        cls.keys = {}
        actors = {}
        for role in ("authority", "backend", "reviewer"):
            key = cls.root / role
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
                           check=True, capture_output=True)
            cls.keys[role] = key
            actors[role] = {"principal": role, "public_key": " ".join(key.with_suffix(".pub").read_text().split()[:2])}
        cls.trust = cls.root / "trust.json"
        cls.trust.write_bytes(encode({"version": 1, "environment": "fixture", "actors": actors}))

    def setUp(self):
        child = TemporaryDirectory(dir=self.root)
        self.addCleanup(child.cleanup)
        self.work = Path(child.name)
        self.receipts = self.work / "receipts"
        self.receipts.mkdir()
        self.records = self.work / "research"

    def sign(self, name, payload, role):
        target = self.receipts / (name + ".json")
        raw = encode({"version": 1, **payload})
        target.write_bytes(raw)
        signature = subprocess.run(["ssh-keygen", "-Y", "sign", "-n", NAMESPACE, "-f", str(self.keys[role])],
                                   input=raw, check=True, capture_output=True)
        target.with_suffix(".json.sig").write_bytes(signature.stdout)

    def sign_packet(self, target, role):
        signature = subprocess.run(["ssh-keygen", "-Y", "sign", "-n", NAMESPACE, "-f", str(self.keys[role])],
                                   input=target.read_bytes(), check=True, capture_output=True)
        target.with_suffix(".json.sig").write_bytes(signature.stdout)

    def add_review(self, phase, subject, protocol, verdict="PASS", reviewer="reviewer"):
        frozen = read_tree(self.records, [subject])
        evidence = [subject] if phase == "pre" else [subject, frozen[subject]["refs"]["run"]]
        raw = encode({"fixture": "deliberately synthetic review payload", "subject": subject, "phase": phase})
        raw_ref = digest(raw)
        (self.receipts / ("native-" + raw_ref + ".json")).write_bytes(raw)
        record = make_record("review-" + phase, "review", frozen[subject]["root"],
                             {"protocol": protocol, "subject": subject},
                             {"phase": phase, "reviewer": reviewer, "evidence_refs": evidence,
                              "verdict": verdict, "access": "read-only", "native_receipt_sha256": raw_ref,
                              "findings": "test fixture verdict", "decided_at": datetime.now(timezone.utc).isoformat()})
        ref = append_record(self.records, record)
        self.sign("review-" + ref, {"review_ref": ref}, "reviewer")
        return ref

    def setup_design(self, tolerance=1e-4):
        spec = prepare_demo(self.work, tolerance, formal_author="author")
        protocol = read_tree(self.records, [spec])[spec]["refs"]["protocol"]
        expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        trusted = formal.trusted_actors(self.trust, self.work)
        packet = formal.prepare_packet(self.work, trusted, "authority", spec, expires_at=expiry)
        self.assertEqual(formal.prepare_packet(self.work, trusted, "authority", spec, expires_at=expiry), packet)
        with self.assertRaisesRegex(ValueError, "existing receipt was preserved"):
            formal.prepare_packet(self.work, trusted, "authority", spec,
                                  expires_at=(datetime.now(timezone.utc) + timedelta(hours=2)).isoformat())
        self.sign_packet(packet, "authority")
        return spec, protocol

    def complete(self, tolerance=1e-4, post_verdict="PASS"):
        spec, protocol = self.setup_design(tolerance)
        pre = self.add_review("pre", spec, protocol)
        trust = formal.trusted_actors(self.trust, self.work)
        self.assertEqual(formal.authorized_pre(self.work, trust, spec, pre)["verdict"], "PASS")
        conclusion = execute_demo(self.work, spec)
        frozen = read_tree(self.records, [conclusion])
        assessment = frozen[conclusion]["refs"]["assessment"]
        run = frozen[assessment]["refs"]["run"]
        self.sign_packet(formal.prepare_packet(self.work, trust, "backend", run, pre_ref=pre), "backend")
        post = self.add_review("post", assessment, protocol, post_verdict)
        return conclusion, pre, post, run, spec, assessment, protocol

    def check(self, refs):
        return formal.formal_check(self.work, *refs[:3], self.trust)

    def test_operator_template_cannot_be_used_as_deployment_trust(self):
        template = SCRIPTS.parents[1] / "brainx-review" / "references" / "trust.template.json"
        with self.assertRaisesRegex(ValueError, "Invalid trust principal or key"):
            formal.trusted_actors(template, self.work)

    def test_pre_review_does_not_require_a_future_run(self):
        spec, protocol = self.setup_design()
        review = self.add_review("pre", spec, protocol, "REFUSE")
        result = formal.authorized_pre(self.work, formal.trusted_actors(self.trust, self.work), spec, review)
        self.assertEqual(result["verdict"], "REFUSE")
        attempt = subprocess.run([sys.executable, "-B", str(SCRIPTS / "formal.py"), str(self.work),
                                  "run", spec, review, "--trust", str(self.trust)],
                                 capture_output=True, check=False)
        self.assertNotEqual(attempt.returncode, 0)
        self.assertIn(b"requires a timely accepted pre-review", attempt.stderr)
        self.assertFalse(any(path.name.startswith("run-") for path in self.records.iterdir()))
        wrong = self.add_review("pre", spec, protocol, reviewer="author")
        with self.assertRaisesRegex(ValueError, "independence"):
            formal.authorized_pre(self.work, formal.trusted_actors(self.trust, self.work), spec, wrong)

    def test_review_packet_stays_unsigned_until_the_reviewer_signs(self):
        spec, protocol = self.setup_design()
        source = self.work / "native-response.json"
        source.write_bytes(encode({"fixture": "authentic delivery test input"}))
        args = [sys.executable, "-B", str(SCRIPTS / "formal.py"), str(self.work)]
        frozen = subprocess.run([*args, "freeze-review", "pre", spec, "--trust", str(self.trust),
                                 "--raw-receipt", str(source), "--findings", "Scoped design available",
                                 "--verdict", "PASS", "--decided-at", datetime.now(timezone.utc).isoformat(),
                                 "--read-only"], check=True, capture_output=True, text=True).stdout.strip()
        packet = Path(subprocess.run([*args, "packet", "reviewer", frozen, "--trust", str(self.trust)],
                                     check=True, capture_output=True, text=True).stdout.strip())
        review = read_tree(self.records, [frozen])[frozen]
        self.assertEqual(review["refs"], {"protocol": protocol, "subject": spec})
        self.assertFalse(packet.with_suffix(".json.sig").exists())
        trusted = formal.trusted_actors(self.trust, self.work)
        with self.assertRaises(FileNotFoundError):
            formal.authorized_pre(self.work, trusted, spec, frozen)
        self.sign_packet(packet, "reviewer")
        self.assertEqual(formal.authorized_pre(self.work, trusted, spec, frozen)["verdict"], "PASS")

    @unittest.skipUnless(find_spec("brainstate"), "requires BrainState and CPU JAX")
    def test_valid_negative_can_pass_formal_fixture_and_forged_signature_fails(self):
        refs = self.complete(1e-12)
        result = self.check(refs)
        self.assertEqual((result["status"], result["evaluation"], result["criterion"]),
                         ("FIXTURE_VERIFIED", "FAIL", "NOT_MET"))
        self.assertEqual(result["reviews"], {"pre": "PASS", "post": "PASS"})
        self.assertEqual(result["execution"], "ATTESTED_SUCCEEDED")
        verification = subprocess.run([sys.executable, "-B", str(SCRIPTS / "formal.py"), str(self.work),
                                       "check", *refs[:3], "--trust", str(self.trust), "--require-qualified"],
                                      capture_output=True, check=False)
        self.assertEqual(verification.returncode, 1)
        self.assertEqual(json.loads(verification.stdout)["status"], "FIXTURE_VERIFIED")
        evidence = os.environ.get("BRAINX_P3_FIXTURE_OUTPUT")
        if evidence:
            output = Path(evidence)
            output.mkdir(parents=True, exist_ok=True)
            (output / "qualification.json").write_bytes(encode(result))
            (output / "research-check.md").write_text(formal.markdown(result), encoding="utf-8")
        self.sign("review-" + refs[2], {"review_ref": refs[2]}, "backend")
        self.assertEqual(self.check(refs)["status"], "UNVERIFIED")
        self.assertIn("signature could not be verified", self.check(refs)["missing"][0])

    @unittest.skipUnless(find_spec("brainstate"), "requires BrainState and CPU JAX")
    def test_refusal_and_wrong_subject_cannot_transfer_to_revision(self):
        refs = self.complete(post_verdict="REFUSE")
        result = self.check(refs)
        self.assertEqual((result["status"], result["reviews"]["post"]), ("UNVERIFIED", "REFUSE"))
        conclusion, pre, post, _, _, assessment, protocol = refs
        old = read_tree(self.records, [assessment])[assessment]
        changed = append_record(self.records, {**old, "content": {**old["content"], "max_abs_error_mv": 0.0}})
        final = read_tree(self.records, [conclusion])[conclusion]
        changed_conclusion = append_record(self.records, {**final, "refs": {"assessment": changed, "protocol": protocol}})
        bad = self.check((changed_conclusion, pre, post))
        self.assertEqual(bad["status"], "UNVERIFIED")
        self.assertIn("different frozen subject", bad["missing"][0])
        corrected = append_record(self.records, {**old, "id": "assessment-corrected"})
        corrected_conclusion = append_record(self.records, {
            **final, "refs": {"assessment": corrected, "protocol": protocol},
        })
        self.assertEqual(self.check((corrected_conclusion, pre, post))["status"], "UNVERIFIED")
        rereview = self.add_review("post", corrected, protocol)
        self.assertEqual(self.check((corrected_conclusion, pre, rereview))["status"], "FIXTURE_VERIFIED")
        record_path(self.records, post).unlink()
        self.assertEqual(self.check(refs)["status"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
