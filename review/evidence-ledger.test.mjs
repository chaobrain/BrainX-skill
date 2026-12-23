import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { reviewFromFile } from './claude-review.mjs';
import { hash, once, reviewVerdicts } from './evidence-ledger.mjs';

test('native review replay retains the completed receipt and rejects changed input', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'brainx-native-review-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  let runs = 0;
  const perform = async () => ({ threadId: `thread-${++runs}` });
  assert.deepEqual(await once(dir, 'review', 'frozen', 'native', perform), { threadId: 'thread-1', reused: false });
  assert.deepEqual(await once(dir, 'review', 'frozen', 'native', perform), { threadId: 'thread-1', reused: true });
  await assert.rejects(once(dir, 'review', 'changed', 'native', perform), /different review input/);
  assert.equal(runs, 1);
});

test('archived MCP reports remain read-only and native verdicts require the packet binding', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'brainx-review-history-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const packetSha256 = hash('frozen evidence');
  const threadId = 'a03007f6-46a2-4e2c-b512-7789c901f868';
  const content = ['- **OUTCOME:** `PASS`', '- **SCIENTIFIC_OUTCOME:** `SUPPORTED`', '- **LOSS_CLOSURE:** `CLOSED`',
    '- **OPTIMIZATION_ADEQUACY:** `SUFFICIENT`', '- **NEXT_ACTION:** `ADVANCE_TO_VISUALIZATION`', packetSha256].join('\n');
  await writeFile(join(dir, 'receipt.json'), JSON.stringify({ structuredContent: { threadId, content, packetSha256 } }));
  const saved = await reviewFromFile('history', 'receipt.json', dir);
  assert.deepEqual(saved, { threadId, content, packetSha256, reportSha256: hash(content) });
  assert.equal(reviewVerdicts(content, packetSha256).LOSS_CLOSURE, 'CLOSED');
  assert.throws(() => reviewVerdicts(content, hash('wrong packet')), /exact evidence packet/);
  assert.throws(() => reviewVerdicts(content.replace('`CLOSED`', '`MISSING`'), packetSha256), /LOSS_CLOSURE/);
});
