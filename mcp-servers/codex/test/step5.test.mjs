import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { appendFile, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { step5Reviewer } from '../step5.mjs';

const digest = value => createHash('sha256').update(value).digest('hex');
const threadId = '01a2a300-0000-7000-a000-000000000001';
const evidence = JSON.stringify({ version: 1, files: [
  { path: 'run.md', text: 'checked data', bytes: 12, sha256: digest('checked data') },
] });
const required = Object.fromEntries(['specification', 'study', 'implementation', 'tests', 'run', 'assessment']
  .map(role => [role, ['run.md']]));
const input = { reviewId: 'example-1', prompt: 'Review once.', coverage: 'none', required, evidence };
const signal = new AbortController().signal;

test('restarts reuse the saved native result and explicitly continue the same read-only thread', async t => {
  const root = await mkdtemp(join(tmpdir(), 'step5-route-'));
  t.after(() => rm(root, { force: true, recursive: true }));
  const calls = [];
  const options = { root, contract: 'Review contract.', instructions: 'Locked guidance.',
    legacy() { throw Error('Unexpected fallback.'); },
    async native(directory, prompt, args, _signal, onThread) {
      const policy = await readFile(join(directory, 'codex', 'config.toml'), 'utf8');
      assert.match(policy, /sandbox_mode = "read-only"/);
      assert.match(policy, /approval_policy = "never"/);
      assert.match(policy, /shell_tool = false/);
      assert.equal(args[args.indexOf('--sandbox') + 1], 'read-only');
      calls.push(args);
      await onThread?.(threadId);
      return { threadId, content: `- **OUTCOME:** \`PASS\`\n${digest(evidence)}` };
    } };
  const result = await step5Reviewer(options)('step5-review', input, signal);
  assert.equal(result.route, 'native-cli');
  assert.equal(result.reused, false);
  assert.equal(result.packetSha256, digest(evidence));
  const restarted = step5Reviewer(options);
  assert.deepEqual(await restarted('step5-review', input, signal), { ...result, reused: true });
  await assert.rejects(restarted('step5-review', { ...input, prompt: 'different' }, signal), /different review input/);
  const followup = { reviewId: input.reviewId, followupId: 'one', prompt: 'Recall the original result.' };
  const resumed = await restarted('step5-reply', followup, signal);
  assert.equal(resumed.threadId, threadId);
  assert.ok(calls[1].includes(threadId));
  assert.deepEqual(await restarted('step5-reply', followup, signal), { ...resumed, reused: true });
  assert.equal(calls.length, 2);
});

test('incomplete evidence falls back before dispatch, bad evidence and uncertain native outcomes never double-submit', async t => {
  const root = await mkdtemp(join(tmpdir(), 'step5-route-'));
  t.after(() => rm(root, { force: true, recursive: true }));
  let native = 0, legacy = 0;
  const review = step5Reviewer({ root, contract: 'Review.', instructions: 'Guidance.',
    async legacy() { legacy++; return { threadId, content: 'Legacy refusal.' }; },
    async native() { native++; throw Error('Uncertain native completion.'); },
  });
  const fallback = await review('step5-review', { ...input, required: { ...required, assessment: ['missing.md'] } }, signal);
  assert.equal(fallback.route, 'legacy-mcp');
  assert.equal(fallback.fallbackReason, 'evidence-incomplete');
  await assert.rejects(review('step5-review', { ...input, evidence: evidence.replace('checked data', 'forged value') }, signal), /validation/);
  const pending = { ...input, reviewId: 'uncertain' };
  await assert.rejects(review('step5-review', pending, signal), /Uncertain native completion/);
  await assert.rejects(review('step5-review', pending, signal), /already reserved/);
  assert.equal(native, 1);
  assert.equal(legacy, 1);
});

test('a restarted service reconciles the original terminal event without dispatching a replacement review', async t => {
  const root = await mkdtemp(join(tmpdir(), 'brainx-review-restore-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const rollout = join(root, input.reviewId, 'codex', 'sessions', 'rollout-' + threadId + '.jsonl');
  const line = (type, payload) => JSON.stringify({ type, payload }) + '\n';
  const content = `- **OUTCOME:** \`PASS\`\n${digest(evidence)}`;
  const options = { root, contract: 'Review.', instructions: 'Guidance.',
    legacy() { throw Error('Unexpected fallback.'); },
    async native(_dir, _prompt, _args, _signal, onThread) {
      await onThread(threadId);
      await mkdir(join(root, input.reviewId, 'codex', 'sessions'));
      await writeFile(rollout, line('session_meta', { id: threadId }) + line('event_msg', { type: 'task_started', turn_id: 'original' }));
      throw Error('Transport ended before a receipt.');
    },
  };
  await assert.rejects(step5Reviewer(options)('step5-review', input, signal), /ended before a receipt/);
  const recovered = step5Reviewer({ ...options, native() { throw Error('Unexpected resubmission.'); } });
  await assert.rejects(recovered('step5-review', input, signal), /already reserved/);
  await appendFile(rollout, line('response_item', { type: 'message', role: 'assistant', status: 'completed',
    phase: 'final_answer', content: [{ type: 'output_text', text: content }] })
    + line('event_msg', { type: 'task_complete', turn_id: 'original', last_agent_message: content }));
  assert.deepEqual(await recovered('step5-review', input, signal), {
    threadId, content, route: 'native-cli', packetSha256: digest(evidence), reused: true,
  });
});
