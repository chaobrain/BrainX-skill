import { createHash, randomUUID } from 'node:crypto';
import { mkdir, open, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

export const hash = value => createHash('sha256').update(value).digest('hex');
export const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
export const idPattern = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$/;
const digest = /^[0-9a-f]{64}$/;
const maxBytes = 192 * 1024;
const roles = ['specification', 'study', 'implementation', 'tests', 'run', 'assessment'];
const coverageValues = ['none', 'training', 'fitting', 'training+fitting'];

export function packetFrom(args) {
  if (!coverageValues.includes(args.coverage) || !args.required || typeof args.required !== 'object') {
    throw Error('Declare the Step 5 coverage and required evidence paths.');
  }
  const paths = [...roles, ...(args.coverage === 'none' ? [] : ['coverage'])].flatMap(role => {
    const entries = args.required[role];
    if (!Array.isArray(entries) || !entries.length || entries.some(path => typeof path !== 'string' || !path)) {
      throw Error(`Declare at least one required path for ${role}.`);
    }
    return entries;
  });
  if (args.evidence === undefined) return undefined;
  if (typeof args.evidence !== 'string' || Buffer.byteLength(args.evidence) > maxBytes * 8) {
    throw Error('Step 5 evidence is too large or malformed.');
  }
  const { version, files } = JSON.parse(args.evidence);
  if (version !== 1 || !Array.isArray(files) || files.length > 24) throw Error('Invalid Step 5 evidence packet.');
  const seen = new Set();
  const populated = new Set();
  let bytes = 0;
  for (const file of files) {
    if (typeof file?.path !== 'string' || !file.path || seen.has(file.path) || /[\\:\u0000]/.test(file.path)
      || file.path.split('/').some(part => !part || part === '.' || part === '..') || typeof file.text !== 'string'
      || !digest.test(file.sha256) || file.bytes !== Buffer.byteLength(file.text) || hash(file.text) !== file.sha256) {
      throw Error('Step 5 evidence failed path or digest validation.');
    }
    seen.add(file.path);
    if (file.text.trim()) populated.add(file.path);
    bytes += file.bytes;
  }
  if (bytes > maxBytes) throw Error('Step 5 evidence exceeds 192 KiB.');
  return paths.every(path => populated.has(path)) ? args.evidence : undefined;
}

export async function read(path) {
  try { return JSON.parse(await readFile(path, 'utf8')); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
}

export async function atomic(file, value) {
  const temporary = `${file}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, JSON.stringify(value), { flag: 'wx', mode: 0o600 });
    await rename(temporary, file);
  } finally { await rm(temporary, { force: true }); }
}

export async function once(directory, key, signature, route, perform, reconcile) {
  await mkdir(directory, { recursive: true, mode: 0o700 });
  const claim = join(directory, key + '.claim');
  const result = join(directory, key + '.json');
  let entry;
  try { entry = await open(claim, 'wx', 0o600); }
  catch (error) {
    if (error.code !== 'EEXIST') throw error;
    let saved = await read(result);
    if (!saved && reconcile && (await read(claim))?.signature === signature) {
      const response = await reconcile();
      if (response) {
        saved = { signature, route, response };
        await atomic(result, saved);
      }
    }
    if (!saved) throw Error('BrainX review was already reserved. No second review was started. Inspect the original thread before retrying.');
    if (saved.signature !== signature) throw Error('This Step 5 ID already belongs to different review input.');
    return { ...saved.response, reused: true };
  }
  try {
    await entry.writeFile(JSON.stringify({ signature, route }));
    await entry.sync();
  } finally { await entry.close(); }
  const response = await perform();
  await atomic(result, { signature, route, response });
  return { ...response, reused: false };
}

export function validReport(content, packetSha256) {
  const outcomes = [...content.matchAll(/^- \*\*OUTCOME:\*\* `([^`\r\n]+)`[ \t]*$/gm)];
  return content.includes(packetSha256) && outcomes.length === 1 && ['PASS', 'REFUSE'].includes(outcomes[0][1]);
}

const verdictOptions = {
  OUTCOME: ['PASS', 'REFUSE'],
  SCIENTIFIC_OUTCOME: ['SUPPORTED', 'PARTIALLY_SUPPORTED', 'REFUTED', 'INCONCLUSIVE', 'INVALID'],
  LOSS_CLOSURE: ['CLOSED', 'EXPLAINED_GAP', 'OPEN', 'UNRESOLVED', 'NOT_APPLICABLE'],
  OPTIMIZATION_ADEQUACY: ['SUFFICIENT', 'INSUFFICIENT', 'UNRESOLVED', 'NOT_APPLICABLE'],
  NEXT_ACTION: ['ADVANCE_TO_VISUALIZATION', 'RETURN_TO_STUDY'],
};

export function reviewVerdicts(content, packetSha256) {
  if (!content.includes(packetSha256)) throw Error('The native review did not cite the exact evidence packet.');
  const verdicts = {};
  for (const [field, choices] of Object.entries(verdictOptions)) {
    const matches = [...content.matchAll(new RegExp('^- \\*\\*' + field + ':\\*\\* `([^`\\r\\n]+)`[ \\t]*$', 'gm'))];
    if (matches.length !== 1 || !choices.includes(matches[0][1])) throw Error(`Invalid native review verdict field ${field}.`);
    verdicts[field] = matches[0][1];
  }
  return verdicts;
}
