'use strict';

const { createHash, randomUUID } = require('node:crypto');
const fs = require('node:fs/promises');
const { extname, join, resolve } = require('node:path');
const { parse: parseToml } = require('smol-toml');
const { parse: parseYaml } = require('yaml');
const { writeReceiptAtomic } = require('./receipt');

const roleIds = ['coordinator', 'mechanism', 'modeling', 'simulation', 'adaptation', 'analysis', 'reviewer'];

async function renderRoles(provider, packageRoot = join(__dirname, '..', '..')) {
  if (provider !== 'codex' && provider !== 'claude') {
    throw new Error('Expected the codex or claude role format.');
  }
  const authorship = await Promise.all(roleIds.map(async id => {
    const source = (await fs.readFile(join(packageRoot, 'agents', id + '.md'), 'utf8')).replaceAll('\r\n', '\n');
    const match = /^---\nname: (brainx-[a-z]+)\ndescription: ([^\n]+)\n---\n\n([\s\S]+)$/u.exec(source);
    if (!match || match[1] !== 'brainx-' + id || !match[3].trim()) {
      throw new Error('Invalid BrainX role definition: ' + id);
    }
    return { name: match[1], description: match[2], instructions: match[3].trim(), source };
  }));
  if (provider === 'claude') {
    return Object.fromEntries(authorship.map(({ name, source }) => [name + '.md', source]));
  }
  // Codex reads these through the native agents directory. Keep CLI and ACP policy with the caller.
  return Object.fromEntries(authorship.map(({ name, description, instructions }) => [name + '.toml', [
    'name = ' + JSON.stringify(name),
    'description = ' + JSON.stringify(description),
    'developer_instructions = ' + JSON.stringify(instructions),
    '',
  ].join('\n')]));
}

function digest(contents) {
  return createHash('sha256').update(contents).digest('hex');
}

async function statIfPresent(path) {
  return fs.lstat(path, { bigint: true }).catch(error => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
}

function fileIdentity(entry) {
  return `${entry.dev}:${entry.ino}`;
}

async function roleDirectory(path, create) {
  if (create) await fs.mkdir(path).catch(error => {
    if (error.code !== 'EEXIST') throw error;
  });
  const entry = await statIfPresent(path);
  if (entry && !entry.isDirectory()) throw new Error('Expected a project directory at ' + path);
  return Boolean(entry);
}

async function readRoleReceipt(path, filenames) {
  const entry = await statIfPresent(path);
  if (!entry) return {};
  if (!entry.isFile()) throw new Error('Expected a BrainX role receipt file at ' + path);
  const receipt = JSON.parse(await fs.readFile(path, 'utf8'));
  if (receipt?.version !== 1 || !receipt.files || Array.isArray(receipt.files)
      || typeof receipt.files !== 'object'
      || Object.entries(receipt.files).some(([name, record]) =>
        !filenames.has(name) || typeof record?.digest !== 'string'
        || !/^[a-f0-9]{64}$/u.test(record.digest) || typeof record.identity !== 'string'
        || !/^\d+:\d+$/u.test(record.identity))) {
    throw new Error('Invalid BrainX role receipt at ' + path);
  }
  return receipt.files;
}

async function existingRoleNames(directory, provider) {
  const extension = provider === 'codex' ? '.toml' : '.md';
  const names = new Set();
  for (const entry of await fs.readdir(directory, { withFileTypes: true })) {
    if (!entry.isFile() || extname(entry.name) !== extension) continue;
    const contents = await fs.readFile(join(directory, entry.name), 'utf8');
    try {
      const header = /^\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/u.exec(contents);
      const definition = provider === 'codex' ? parseToml(contents) : header && parseYaml(header[1]);
      if (typeof definition?.name === 'string') names.add(definition.name + extension);
    } catch {
      // A malformed document has no declared role name. Its own path remains protected.
    }
  }
  return names;
}

async function manageRoles(action, provider, cwd = process.cwd()) {
  const roles = await renderRoles(provider);
  const providerDir = resolve(cwd, '.' + provider);
  const directory = join(providerDir, 'agents');
  const receiptPath = join(providerDir, '.brainx-roles.json');
  const lock = join(providerDir, '.brainx-roles.lock');
  const installing = action === 'install';
  const result = { provider, directory, installed: [], removed: [], unchanged: [], preserved: [] };
  if (!await roleDirectory(providerDir, installing)) return result;
  await fs.mkdir(lock).catch(error => {
    if (error.code === 'EEXIST') throw new Error('BrainX roles are locked at ' + lock);
    throw error;
  });
  try {
    if (!await roleDirectory(directory, installing)) return result;
    const ownership = await readRoleReceipt(receiptPath, new Set(Object.keys(roles)));
    const declared = installing ? await existingRoleNames(directory, provider) : new Set();
    for (const [name, contents] of Object.entries(roles)) {
      const path = join(directory, name);
      const entry = await statIfPresent(path);
      const owned = ownership[name];
      const matches = owned && entry?.isFile() && fileIdentity(entry) === owned.identity
        && digest(await fs.readFile(path)) === owned.digest;
      if ((entry && !matches) || (!entry && declared.has(name))) {
        result.preserved.push(name);
      } else if (installing && entry) {
        result.unchanged.push(name);
      } else if (installing) {
        const temp = join(providerDir, '.brainx-role-' + randomUUID() + '.tmp');
        try {
          await fs.writeFile(temp, contents, { flag: 'wx' });
          const staged = await statIfPresent(temp);
          ownership[name] = { digest: digest(contents), identity: fileIdentity(staged) };
          // Record the staged file identity before publishing it. An interrupted install
          // cannot claim ownership of another file created at the same destination.
          await writeReceiptAtomic(receiptPath, { version: 1, files: ownership });
          try {
            await fs.link(temp, path);
          } catch (error) {
            if (error.code !== 'EEXIST') throw error;
            result.preserved.push(name);
            continue;
          }
          result.installed.push(name);
        } finally {
          await fs.rm(temp, { force: true });
        }
      } else if (entry) {
        await fs.unlink(path);
        result.removed.push(name);
      }
    }
    if (!installing) await fs.rm(receiptPath, { force: true });
    return result;
  } finally {
    await fs.rmdir(lock);
  }
}

module.exports = { manageRoles, renderRoles };
