'use strict';

const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { DEFAULT_ADAPTERS, runInstaller } = require('./installer');
const { runLiteratureMcp } = require('./literature-mcp');
const { manageRoles, renderRoles } = require('./roles');
const {
  InstallCancelledError,
  NonInteractiveInstallError,
  promptForInstall,
} = require('./prompts');

const USAGE = `Usage:
  npx brainx-skill install
  npx brainx-skill update
  npx brainx-skill mcp install
  npx brainx-skill mcp remove
  npx brainx-skill review <packet|run|reply|history> <request-or-receipt.json>
  npx brainx-skill roles <export|install|remove> <codex|claude>`;

function parseCommand(args) {
  if (args.length === 1 && (args[0] === 'install' || args[0] === 'update')) {
    return args[0];
  }
  if (args.length === 2 && args[0] === 'mcp'
      && (args[1] === 'install' || args[1] === 'remove')) {
    return `mcp:${args[1]}`;
  }
  if (args.length === 3 && args[0] === 'review' && ['packet', 'run', 'reply', 'history'].includes(args[1])) {
    return `review:${args[1]}`;
  }
  if (args.length === 3 && args[0] === 'roles' && ['export', 'install', 'remove'].includes(args[1])
      && (args[2] === 'codex' || args[2] === 'claude')) {
    return `roles:${args[1]}:${args[2]}`;
  }
  return null;
}

async function runCli(args, options = {}) {
  const stderr = options.stderr || process.stderr;
  const command = parseCommand(args);
  if (!command) {
    stderr.write(`${USAGE}\n`);
    return 1;
  }
  if (command.startsWith('mcp:')) {
    const mcpInstaller = options.mcpInstaller || runLiteratureMcp;
    return mcpInstaller(command.slice(4), options);
  }
  if (command.startsWith('review:')) {
    const { reviewFromFile } = await import('../../review/claude-review.mjs');
    const result = await reviewFromFile(command.slice(7), args[2], options.cwd ?? process.cwd());
    (options.stdout || process.stdout).write(JSON.stringify(result, null, 2) + '\n');
    return 0;
  }
  if (command.startsWith('roles:')) {
    const [, action, provider] = command.split(':');
    const roles = action === 'export'
      ? await renderRoles(provider)
      : await manageRoles(action, provider, options.cwd);
    (options.stdout || process.stdout).write(JSON.stringify(roles, null, 2) + '\n');
    return 0;
  }

  const installer = options.installer || runInstaller;
  if (command === 'update') {
    return installer(command, options);
  }

  const selectInstall = options.promptForInstall || promptForInstall;
  const homeDir = options.homeDir || os.homedir();
  const cwd = options.cwd || process.cwd();
  let selection;
  try {
    selection = await selectInstall({
      adapters: options.adapters || DEFAULT_ADAPTERS,
      fsApi: options.fsApi || fs,
      pathApi: options.pathApi || path,
      homeDir,
      cwd,
      stdin: options.stdin || process.stdin,
      stdout: options.stdout || process.stdout,
    });
  } catch (error) {
    if (error instanceof InstallCancelledError) {
      stderr.write('Installation cancelled.\n');
      return 130;
    }
    if (error instanceof NonInteractiveInstallError) {
      stderr.write('Interactive installation requires a terminal.\n');
      stderr.write('Run this command in an interactive shell.\n');
      return 1;
    }
    throw error;
  }

  return installer(command, {
    ...options,
    ...selection,
    homeDir,
    cwd,
  });
}

module.exports = {
  USAGE,
  parseCommand,
  runCli,
};
