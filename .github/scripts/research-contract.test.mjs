import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';

const directory = 'contracts/research-v1';
const bytes = (root, name) => readFileSync(resolve(root, directory, name), 'utf8').replaceAll('\r\n', '\n');
const localLock = JSON.parse(bytes('.', 'lock.json'));

test('pins the joint evidence specification and archived qualification schemas', () => {
  assert.equal(localLock.version, 1);
  assert.deepEqual(Object.keys(localLock.files).sort(),
    ['common.md', 'formal-qualification.schema.json', 'local-evidence.schema.json', 'qualification.schema.json']);
  for (const [name, hash] of Object.entries(localLock.files)) {
    assert.equal(createHash('sha256').update(bytes('.', name)).digest('hex'), hash, name);
  }
});

if (process.env.BRAINX_RESEARCH_PEER) {
  test('matches the peer checkout of the joint research contract', () => {
    const peer = process.env.BRAINX_RESEARCH_PEER;
    for (const name of ['lock.json', ...Object.keys(localLock.files)]) {
      assert.equal(bytes('.', name), bytes(peer, name), name);
    }
  });
}
