import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { buildEvidencePrompt } from '../evidence.mjs';

test('builds a readonly packet from exact project files and rejects paths outside the root', async t => {
  const temporary = await mkdtemp(join(tmpdir(), 'brainx-evidence-'));
  t.after(() => rm(temporary, { recursive: true, force: true }));
  const project = join(temporary, 'project');
  await mkdir(project);
  await mkdir(join(temporary, 'outside'));
  const bytes = Buffer.from('实测电流\r\n');
  await writeFile(join(project, 'assessment.md'), bytes);
  await writeFile(join(project, 'oversized.md'), Buffer.alloc(192 * 1024 + 1, 120));
  await writeFile(join(project, 'binary.dat'), Buffer.from([0, 255]));
  await writeFile(join(temporary, 'outside', 'report.md'), 'from outside the root');
  await symlink(join(temporary, 'outside'), join(project, 'outside'), 'junction');

  const request = { prompt: 'Review the locked fit.', files: ['assessment.md'] };
  const output = await buildEvidencePrompt(project, request);
  const packet = output.split('\n\n').at(-1);
  const sha = input => createHash('sha256').update(input).digest('hex');
  assert.deepEqual(JSON.parse(packet).files, [{
    path: 'assessment.md', bytes: bytes.length, sha256: sha(bytes), text: bytes.toString('utf8'),
  }]);
  assert.ok(output.includes(`Frozen packet SHA-256: ${sha(packet)}`));
  assert.equal(await buildEvidencePrompt(project, request), output);
  await assert.rejects(buildEvidencePrompt(project, { ...request, files: ['../outside/report.md'] }), /project-relative/);
  await assert.rejects(buildEvidencePrompt(project, { ...request, files: ['outside/report.md'] }), /outside the project/);
  await assert.rejects(buildEvidencePrompt(project, { ...request, files: ['oversized.md'] }), /192 KiB/);
  await assert.rejects(buildEvidencePrompt(project, { ...request, files: ['binary.dat'] }), /UTF-8/);
  await assert.rejects(buildEvidencePrompt(project, { ...request, files: ['absent.md'] }), /ENOENT/);
});
