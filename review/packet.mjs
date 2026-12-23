import { createHash } from 'node:crypto';
import { open, realpath, stat } from 'node:fs/promises';
import { isAbsolute, relative, resolve, sep } from 'node:path';

const maxEvidenceKiB = 192;
const maxEvidenceBytes = maxEvidenceKiB * 1024;
const decode = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const digest = bytes => createHash('sha256').update(bytes).digest('hex');

function inside(root, file) {
  const path = relative(root, file);
  return path && path !== '..' && !path.startsWith(`..${sep}`) && !isAbsolute(path);
}

async function readEvidence(root, path, remaining) {
  if (typeof path !== 'string' || !path || /[\\:\u0000]/.test(path) ||
      path.split('/').some(part => !part || part === '.' || part === '..')) {
    throw new Error('Evidence paths must be project-relative paths using forward slashes');
  }
  const target = await realpath(resolve(root, path));
  if (!inside(root, target)) throw new Error(`Evidence path resolves outside the project: ${path}`);
  if (!(await stat(target)).isFile()) throw new Error(`Evidence must be a regular file: ${path}`);

  const file = await open(target, 'r');
  try {
    const initial = await file.stat({ bigint: true });
    if (!initial.isFile()) throw new Error(`Evidence must be a regular file: ${path}`);
    if (initial.size > BigInt(remaining)) throw new Error(`Review evidence exceeds ${maxEvidenceKiB} KiB`);
    const buffer = Buffer.alloc(Number(initial.size) + 1);
    const { bytesRead } = await file.read(buffer);
    const final = await file.stat({ bigint: true });
    if (BigInt(bytesRead) !== initial.size || final.size !== initial.size || final.mtimeNs !== initial.mtimeNs) {
      throw new Error(`Evidence changed while it was being read: ${path}`);
    }
    const bytes = buffer.subarray(0, bytesRead);
    let text;
    try {
      text = decode.decode(bytes);
    } catch {
      throw new Error(`Evidence is not UTF-8 text: ${path}`);
    }
    if (text.includes('\0')) throw new Error(`Evidence is not text: ${path}`);
    return { path, bytes: bytesRead, sha256: digest(bytes), text };
  } finally {
    await file.close();
  }
}

export async function buildEvidencePacket(project, { files }) {
  if (!Array.isArray(files) || files.length < 1 || files.length > 24 || new Set(files).size !== files.length) {
    throw new Error('List 1 to 24 distinct evidence paths');
  }
  const root = await realpath(project);
  const entries = [];
  let remaining = maxEvidenceBytes;
  for (const path of files) {
    const entry = await readEvidence(root, path, remaining);
    remaining -= entry.bytes;
    entries.push(entry);
  }
  return JSON.stringify({ version: 1, files: entries });
}
