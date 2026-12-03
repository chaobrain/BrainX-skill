from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / '.agents/skills/brainx-doc-sync/scripts/audit_links.py'
AUDIT = runpy.run_path(str(SCRIPT))


class AuditLinksTest(unittest.TestCase):
    def test_table_links_and_skipped_query_locations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / 'table.md'
            page.write_text(
                '|[A](https://example.com/a)|[B](https://example.com/b_(c)#section)|\n'
                '[Query](https://example.com/search?q=test)\n',
                encoding='utf-8',
            )
            refs, skipped = AUDIT['inventory'](root, [page])
            self.assertEqual(list(refs), ['https://example.com/a', 'https://example.com/b_(c)'])
            self.assertEqual(refs['https://example.com/b_(c)'][0]['fragment'], 'section')
            self.assertEqual(skipped, [{'file': 'table.md', 'line': 2}])

    def test_missing_relative_targets_ignore_examples(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            page = root / 'README.md'
            (root / 'present (1).md').touch()
            page.write_text(
                '[Present](<present (1).md#heading>)\n'
                '[Missing](missing(1).md)\n'
                '`[Inline example](example.md)`\n'
                '```markdown\n[Fenced example](example.md)\n```\n',
                encoding='utf-8',
            )
            self.assertEqual(AUDIT['missing_local_targets'](root, [page]), [
                {'file': 'README.md', 'line': 2, 'target': 'missing(1).md'},
            ])

    def test_static_fragment_lookup(self):
        response = BytesIO('<h2 id="café">Title</h2><a name="old"></a>'.encode())
        response.headers = Message()
        response.headers['Content-Type'] = 'text/html; charset=utf-8'
        self.assertEqual(AUDIT['check_anchors'](response, ['caf%C3%A9', 'old', 'absent']), {
            'caf%C3%A9': 'found',
            'old': 'found',
            'absent': 'missing_candidate',
        })

    def test_published_scope_uses_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifest.json').write_text('{"skills":["model"]}', encoding='utf-8')
            for relative, suffix in [
                ('skills/package-skills/model/SKILL.md', 'published'),
                ('skills/package-skills/model/scripts/example.py', 'official-example'),
                ('skills/unpublished/SKILL.md', 'unpublished'),
                ('source_html_references/history.md', 'historical'),
            ]:
                path = root / relative
                path.parent.mkdir(parents=True)
                path.write_text(f'https://example.com/{suffix}\n', encoding='utf-8')

            result = subprocess.run(
                [sys.executable, str(SCRIPT), '--root', directory, '--published-skills'],
                check=True, capture_output=True, text=True,
            )
            report = json.loads(result.stdout)
            self.assertEqual(report['files_scanned'], 2)
            self.assertEqual([entry['url'] for entry in report['entries']], [
                'https://example.com/official-example', 'https://example.com/published',
            ])

    def test_redirects_flag_changed_destinations_and_ignore_aliases(self):
        classify = AUDIT['unexpected_redirect']
        entry = {'url': 'http://example.com/models', 'references': [{'fragment': 'neuron'}],
                 'status': 'reachable', 'http_status': 200}
        self.assertFalse(classify(dict(entry, final_url='https://example.com/models/index.html')))
        self.assertFalse(classify(dict(entry, final_url='https://example.com/models/#neuron')))
        for destination in ('https://example.com/', 'https://other.example/models',
                            'https://example.com/models/#other'):
            with self.subTest(destination=destination):
                self.assertTrue(classify(dict(entry, final_url=destination)))
        self.assertTrue(classify(dict(entry, url='https://example.com/models',
                                      final_url='http://example.com/models')))
        self.assertTrue(classify(dict(entry, status='redirect_blocked')))
        self.assertTrue(classify(dict(entry, status='http_error', http_status=302)))

    def test_summary_flags_findings_and_keeps_transient_errors_unverified(self):
        refs = [{'file': 'skills/model/SKILL.md', 'line': 12, 'fragment': ''}]
        missing = {'url': 'https://example.com/missing', 'status': 'missing_candidate',
                   'http_status': 410, 'references': refs}
        redirected = {'url': 'https://example.com/model', 'status': 'reachable',
                      'final_url': 'https://example.com/', 'unexpected_redirect': True,
                      'anchors': {'parameter': 'missing_candidate'}, 'references': refs}
        limited = {'url': 'https://example.com/limited', 'status': 'rate_limited',
                   'http_status': 429, 'references': refs}
        report = {'entries': [missing, redirected, limited], 'urls_probed': 3, 'urls_found': 3,
                  'files_scanned': 1, 'skipped_url_occurrences': 0}
        summary, has_findings = AUDIT['summarize'](report)
        self.assertTrue(has_findings)
        self.assertIn('Broken links and anchors (2)', summary)
        self.assertIn('skills/model/SKILL.md:12 · HTTP 410', summary)
        self.assertIn('missing static anchor <code>#parameter</code>', summary)
        self.assertIn('Unexpected redirects (1)', summary)
        self.assertIn('→ <code>https://example.com/</code>', summary)
        self.assertIn('Unverified checks (1)', summary)
        self.assertIn('rate_limited (429)', summary)
        self.assertFalse(AUDIT['summarize'](dict(report, entries=[limited]))[1])

    def test_skill_routes_follow_published_roots(self):
        with TemporaryDirectory() as directory:
            nested = Path(directory).resolve() / 'nested'
            nested.mkdir()
            root = nested / '..'
            (root / 'manifest.json').write_text('{"skills":["workflow","model"]}', encoding='utf-8')
            workflow = root / 'skills/workflow'
            model = root / 'skills/package-skills/model'
            (workflow / 'references').mkdir(parents=True)
            (model / 'references').mkdir(parents=True)
            (workflow / 'SKILL.md').touch()
            (model / 'SKILL.md').touch()
            (model / 'references/input.md').touch()
            page = workflow / 'references/start.md'
            page.write_text(
                '`model` → `references/input.md`\n'
                '`model` → `references/absent.md`\n'
                '`references/start.md`\n'
                '`model` → `SKILL.md`\n'
                '`unknown` → `SKILL.md`\n'
                '`skills/package-skills/model/SKILL.md`\n'
                '`model` →\n'
                '  `references/input.md`\n'
                '`unknown`\n'
                '  -> `SKILL.md`\n'
                '\n'
                'Diagram label: `unknown` →\n'
                '\n'
                '`references/start.md` is a local route.\n'
                '```markdown\n'
                '`unknown` → `SKILL.md`\n'
                '`skills/package-skills/model/SKILL.md`\n'
                '```\n'
                '~~~text\n'
                '`unknown` -> `SKILL.md`\n'
                '~~~\n'
                '`model` → `references/after-fence.md`\n',
                encoding='utf-8',
            )
            self.assertEqual(AUDIT['missing_skill_routes'](root, [page]), [
                {'file': 'skills/workflow/references/start.md', 'line': 2,
                 'skill': 'model', 'target': 'references/absent.md'},
                {'file': 'skills/workflow/references/start.md', 'line': 5,
                 'skill': 'unknown', 'target': 'SKILL.md'},
                {'file': 'skills/workflow/references/start.md', 'line': 6,
                 'skill': 'workflow', 'target': 'skills/package-skills/model/SKILL.md'},
                {'file': 'skills/workflow/references/start.md', 'line': 10,
                 'skill': 'unknown', 'target': 'SKILL.md'},
                {'file': 'skills/workflow/references/start.md', 'line': 22,
                 'skill': 'model', 'target': 'references/after-fence.md'},
            ])


if __name__ == '__main__':
    unittest.main()
