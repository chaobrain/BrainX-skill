import assert from 'node:assert/strict';
import { access, appendFile, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import installer from '../../installation/lib/installer.js';

test('upgrading retires the unchanged legacy Loop and retains locally edited copies', async t => {
  const root = await mkdtemp(join(tmpdir(), 'brainx-retire-loop-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  async function bundle(label, names) {
    const packageRoot = join(root, label);
    await mkdir(packageRoot);
    await writeFile(join(packageRoot, 'package.json'), JSON.stringify({ name: 'brainx-skill', version: '1.0.18' }));
    await writeFile(join(packageRoot, 'manifest.json'), JSON.stringify({ schemaVersion: 1, skills: names }));
    for (const name of names) {
      const skill = join(packageRoot, 'skills', name);
      await mkdir(skill, { recursive: true });
      await writeFile(join(skill, 'SKILL.md'), `---\nname: ${name}\ndescription: Test fixture.\n---\n`);
    }
    return packageRoot;
  }
  const before = await bundle('before', ['brainx-modeling-loop', 'brainx-review']);
  const after = await bundle('after', ['brainx-review']);
  const sink = { write() {} };
  for (const modified of [false, true]) {
    const homeDir = join(root, String(modified));
    const old = join(homeDir, '.agents', 'skills', 'brainx-modeling-loop', 'SKILL.md');
    const options = { homeDir, selectedHarnessIds: ['codex'], stdout: sink, stderr: sink };
    await mkdir(homeDir);
    assert.equal(await installer.runInstaller('install', { ...options, packageRoot: before }), 0);
    if (modified) await appendFile(old, 'Local notes from the researcher.\n');
    assert.equal(await installer.runInstaller('update', { ...options, packageRoot: after }), 0);
    if (modified) assert.match(await readFile(old, 'utf8'), /Local notes from the researcher/);
    else await assert.rejects(access(old), { code: 'ENOENT' });
    const receipt = JSON.parse(await readFile(join(homeDir, '.brainx', 'receipt.json'), 'utf8'));
    assert.deepEqual(receipt.adapters.codex.skills.map(skill => skill.name), ['brainx-review']);
  }
});
