import { execFileSync, spawnSync } from 'child_process';
import {
  mkdirSync,
  mkdtempSync,
  realpathSync,
  renameSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from 'fs';
import { tmpdir } from 'os';
import { dirname, join, resolve } from 'path';

const root = resolve(__dirname, '../..');
const script = join(root, 'scripts/ssot/check-protected-artefacts.ts');
const register = require.resolve('ts-node/register/transpile-only');
const protectedPath = 'src/shared/engine/core.ts';

describe('protected artefact warnings', () => {
  let cwd: string;
  let env: NodeJS.ProcessEnv;

  function git(...args: string[]) {
    return execFileSync('git', args, { cwd, env, encoding: 'utf8' });
  }

  function check(flags: string[], overrides: NodeJS.ProcessEnv = {}) {
    const result = spawnSync(process.execPath, ['-r', register, script, ...flags], {
      cwd,
      env: { ...env, ...overrides },
      encoding: 'utf8',
    });
    if (result.error) throw result.error;
    return { status: result.status, output: result.stdout };
  }

  beforeEach(() => {
    cwd = mkdtempSync(join(tmpdir(), 'rr-artefacts-'));
    // Never inherit the invoking hook's repository, index or user configuration.
    env = {
      PATH: process.env.PATH,
      HOME: cwd,
      GIT_CONFIG_NOSYSTEM: '1',
      GIT_CONFIG_GLOBAL: join(cwd, 'no-user-config'),
      GIT_CEILING_DIRECTORIES: dirname(realpathSync(cwd)),
      TS_NODE_PROJECT: join(root, 'tsconfig.json'),
    };
    git('init', '--quiet', '--template=');
    expect(realpathSync(git('rev-parse', '--show-toplevel').trim())).toBe(realpathSync(cwd));
    git('config', 'core.hooksPath', join(cwd, 'no-hooks'));
    git('config', 'diff.renames', 'true');
    mkdirSync(dirname(join(cwd, protectedPath)), { recursive: true });
    writeFileSync(join(cwd, protectedPath), 'synthetic baseline\n');
    git('add', '--', protectedPath);
    git(
      '-c',
      'user.name=Fixture',
      '-c',
      'user.email=fixture@example.invalid',
      'commit',
      '--no-gpg-sign',
      '-qm',
      'fixture'
    );
  });

  afterEach(() => rmSync(cwd, { recursive: true, force: true }));

  describe.each([true, false])('staged only = %s', (staged) => {
    it.each(['modified', 'deleted', 'renamed away'])(
      'warns for a protected file that was %s',
      (change) => {
        const source = join(cwd, protectedPath);
        if (change === 'modified') writeFileSync(source, 'new\n');
        if (change === 'deleted') unlinkSync(source);
        if (change === 'renamed away') {
          renameSync(source, join(cwd, 'ordinary.txt'));
          if (!staged) git('add', '--intent-to-add', 'ordinary.txt');
        }
        if (staged) git('add', '-A');
        const result = check(staged ? ['--staged'] : []);
        expect(result.status).toBe(0);
        expect(result.output).toContain('PROTECTED ARTEFACT: RULES-SSOT-CORE');
        expect(result.output).toContain(protectedPath);
      }
    );
  });

  it('honors an alternate index and ignores unrelated working tree deletions', () => {
    const index = join(cwd, '.git', 'temporary-index');
    env.GIT_INDEX_FILE = index;
    git('read-tree', 'HEAD');
    const added = 'src/shared/engine/types.ts';
    writeFileSync(join(cwd, added), 'new\n');
    git('add', '--', added);
    unlinkSync(join(cwd, protectedPath));
    const result = check(['--staged']);
    expect(result.status).toBe(0);
    expect(result.output).toContain(added);
    expect(result.output).not.toContain(protectedPath);
  });

  it('warns for non-ASCII vector filenames even with Git path quoting', () => {
    const name = 'tests/fixtures/contract-vectors/v2/試合.json';
    mkdirSync(dirname(join(cwd, name)), { recursive: true });
    writeFileSync(join(cwd, name), '{}');
    git('config', 'core.quotePath', 'true');
    git('add', '--', name);
    expect(check(['--staged'])).toEqual({ status: 0, output: expect.stringContaining(name) });
  });

  it('reports an empty index on a clean check', () => {
    expect(check(['--staged', '--verbose'])).toEqual({
      status: 0,
      output: expect.stringContaining('No modified files'),
    });
  });

  it('does not warn for unrelated changes', () => {
    writeFileSync(join(cwd, 'ordinary.txt'), 'new');
    git('add', 'ordinary.txt');
    expect(check(['--verbose'])).toEqual({
      status: 0,
      output: expect.stringContaining('No protected artefacts modified'),
    });
  });

  it.each([true, false])('makes a Git failure visible on stdout (verbose = %s)', (verbose) => {
    const result = check(verbose ? ['--verbose'] : [], { GIT_DIR: join(cwd, 'missing') });
    expect(result.status).toBe(1);
    expect(result.output).toContain('Protected files were not checked');
    expect(result.output).not.toContain('No modified files');
  });
});
