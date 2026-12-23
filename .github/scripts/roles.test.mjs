import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import cli from '../../installation/lib/cli.js';

const names = ['coordinator', 'mechanism', 'modeling', 'simulation', 'adaptation', 'analysis', 'reviewer'];

async function runRoles(action, provider, cwd) {
  let output = '';
  assert.equal(await cli.runCli(['roles', action, provider], {
    cwd,
    stdout: { write: chunk => { output += chunk; } },
  }), 0);
  return JSON.parse(output);
}

for (const [provider, extension] of [['codex', 'toml'], ['claude', 'md']]) {
  test('exports all seven native ' + provider + ' role definitions', async () => {
    let output = '';
    assert.equal(await cli.runCli(['roles', 'export', provider], {
      stdout: { write: chunk => { output += chunk; } },
    }), 0);
    const roles = JSON.parse(output);
    assert.deepEqual(Object.keys(roles), names.map(name => 'brainx-' + name + '.' + extension));
    const reviewer = roles['brainx-reviewer.' + extension];
    assert.match(reviewer, /frozen subject/);
    assert.match(reviewer, /independence/);
    assert.doesNotMatch(reviewer, /permissionMode|sandbox_mode|mcpServers/);
  });

  test('installs and removes project ' + provider + ' roles without taking over user files', async t => {
    const cwd = await mkdtemp(join(tmpdir(), 'brainx-roles-'));
    t.after(() => rm(cwd, { recursive: true, force: true }));
    const directory = join(cwd, '.' + provider, 'agents');
    const filename = role => 'brainx-' + role + '.' + extension;
    const exported = await runRoles('export', provider, cwd);
    assert.deepEqual(await readdir(cwd), []);
    assert.deepEqual((await runRoles('remove', provider, cwd)).removed, []);

    await mkdir(directory, { recursive: true });
    const existing = {
      [filename('coordinator')]: exported[filename('coordinator')],
      [filename('reviewer')]: 'user reviewer configuration',
      ['unrelated.' + extension]: 'user role',
    };
    for (const [name, contents] of Object.entries(existing)) {
      await writeFile(join(directory, name), contents);
    }
    const expected = Object.keys(exported).filter(name => !Object.hasOwn(existing, name));
    const installed = await runRoles('install', provider, cwd);
    assert.deepEqual(installed.installed, expected);
    assert.deepEqual(installed.preserved, [filename('coordinator'), filename('reviewer')]);
    for (const name of expected) {
      assert.equal(await readFile(join(directory, name), 'utf8'), exported[name]);
    }
    assert.deepEqual((await runRoles('install', provider, cwd)).unchanged, expected);

    await writeFile(join(directory, filename('analysis')), 'local analysis edits');
    existing[filename('analysis')] = 'local analysis edits';
    const replacement = join(cwd, 'replacement.' + extension);
    existing[filename('mechanism')] = exported[filename('mechanism')];
    await writeFile(replacement, existing[filename('mechanism')]);
    await rename(replacement, join(directory, filename('mechanism')));

    const removed = await runRoles('remove', provider, cwd);
    assert.deepEqual(removed.removed, expected.filter(name => !Object.hasOwn(existing, name)));
    assert.deepEqual(removed.preserved, Object.keys(exported).filter(name => Object.hasOwn(existing, name)));
    assert.deepEqual((await runRoles('remove', provider, cwd)).removed, []);
    assert.deepEqual((await readdir(directory)).sort(), Object.keys(existing).sort());
    for (const [name, contents] of Object.entries(existing)) {
      assert.equal(await readFile(join(directory, name), 'utf8'), contents);
    }
  });

  test('keeps a ' + provider + ' role declared under a different filename', async t => {
    const cwd = await mkdtemp(join(tmpdir(), 'brainx-role-name-'));
    t.after(() => rm(cwd, { recursive: true, force: true }));
    const directory = join(cwd, '.' + provider, 'agents');
    await mkdir(directory, { recursive: true });
    const name = 'brainx-reviewer.' + extension;
    const alias = 'my-lab-reviewer.' + extension;
    const source = (await runRoles('export', provider, cwd))[name];
    await writeFile(join(directory, alias), source);
    assert.deepEqual((await runRoles('install', provider, cwd)).preserved, [name]);
    assert.ok(!(await readdir(directory)).includes(name));
    assert.deepEqual((await runRoles('remove', provider, cwd)).removed.length, 6);
    assert.deepEqual(await readdir(directory), [alias]);
    assert.equal(await readFile(join(directory, alias), 'utf8'), source);
  });
}
