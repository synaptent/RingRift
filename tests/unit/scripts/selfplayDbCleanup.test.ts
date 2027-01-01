import Database from 'better-sqlite3';
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { gzipSync } from 'node:zlib';

const project = path.resolve(__dirname, '../../..');
const register = require.resolve('ts-node/register/transpile-only');
const roots = ['data/games', 'ai-service/data/games', 'ai-service/logs/cmaes/run'];

describe.each(['bad', 'empty'] as const)('cleanup-%s-selfplay-dbs', (kind) => {
  const script = path.join(project, `scripts/cleanup-${kind}-selfplay-dbs.ts`);
  let cwd: string;
  let backup: string;
  let candidate: string;

  function run(args: string[], importOnly = false) {
    const entry = importOnly ? ['-e', `require(${JSON.stringify(script)})`] : [script];
    const result = spawnSync(process.execPath, ['-r', register, ...entry, ...args], {
      cwd,
      encoding: 'utf8',
      timeout: 15000,
      env: { ...process.env, TS_NODE_PROJECT: path.join(project, 'tsconfig.server.json') },
    });
    if (result.error) throw result.error;
    return result;
  }

  function copy(root: string, name: string) {
    const dir = path.join(cwd, root);
    fs.mkdirSync(dir, { recursive: true });
    const filename = path.join(dir, name);
    fs.copyFileSync(backup, filename, fs.constants.COPYFILE_EXCL);
    return filename;
  }

  beforeEach(() => {
    cwd = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'rr-cleanup-')));
    backup = path.join(cwd, 'original.sqlite');
    const db = new Database(backup);
    try {
      db.exec(
        'CREATE TABLE games(game_id TEXT, created_at INT); CREATE TABLE game_initial_state(game_id TEXT, initial_state_json BLOB, compressed INT)'
      );
      if (kind === 'bad') {
        db.exec("INSERT INTO games VALUES('sample',1)");
        const state = gzipSync(JSON.stringify({ moveHistory: [{ type: 'place_ring' }] }));
        db.prepare("INSERT INTO game_initial_state VALUES('sample',?,1)").run(state);
      }
    } finally {
      db.close();
    }
    candidate = copy(roots[0], 'fixture #1.db');
  });
  afterEach(() => fs.rmSync(cwd, { recursive: true, force: true }));

  it('does nothing on import', () => {
    const result = run([], true);
    expect(result.status).toBe(0);
    expect(result.stdout).toBe('');
    expect(fs.existsSync(candidate)).toBe(true);
  });

  it.each([[], ['--dry-run'], ['--help']].map((args) => ({ args })))(
    'previews or shows help with $args',
    ({ args }) => {
      const result = run(args);
      expect(result.status).toBe(0);
      expect(fs.readFileSync(candidate)).toEqual(fs.readFileSync(backup));
      expect(result.stdout).toContain(args.includes('--help') ? 'Usage' : candidate);
    }
  );

  it.each(['--dry-run', '--help', '--typo', '--delete'])(
    'rejects --delete paired with %s before scanning',
    (arg) => {
      const result = run(['--delete', arg]);
      expect(result.status).toBe(2);
      expect(result.stdout).not.toContain(candidate);
      expect(fs.existsSync(candidate)).toBe(true);
    }
  );

  it('only removes matching offline files under the three supported roots on explicit delete', () => {
    const other = copy(roots[1], 'games.db');
    const nested = copy(roots[2], 'nested.db');
    const keep = copy(roots[0], 'keep.db');
    const db = new Database(keep);
    try {
      if (kind === 'bad')
        db.exec("UPDATE game_initial_state SET initial_state_json='{}', compressed=0");
      else db.exec("INSERT INTO games VALUES ('valid',1)");
    } finally {
      db.close();
    }
    const result = run(['--delete']);
    expect(result.status).toBe(0);
    expect(result.stdout).toContain('Removed 3.');
    for (const file of [candidate, other, nested]) expect(fs.existsSync(file)).toBe(false);
    expect(fs.existsSync(keep)).toBe(true);
  });

  if (kind === 'bad') {
    it('checks stacks but only in the latest 25 openings', () => {
      const older = copy(roots[1], 'older.db');
      for (const file of [candidate, older]) {
        const db = new Database(file);
        try {
          db.prepare('UPDATE game_initial_state SET initial_state_json=?, compressed=0').run(
            JSON.stringify({ board: { stacks: { '0,0': { rings: [1] } } } })
          );
          const insert = db.prepare('INSERT INTO games VALUES(?, ?)');
          const newer = file === candidate ? 24 : 25;
          for (let n = 0; n < newer; n++) insert.run(`new-${n}`, n + 2);
        } finally {
          db.close();
        }
      }
      const result = run(['--delete']);
      expect(result.status).toBe(0);
      expect(fs.existsSync(candidate)).toBe(false);
      expect(fs.existsSync(older)).toBe(true);
    });
  }

  it('does not mistake a view for a games table or follow a hard link', () => {
    const view = copy(roots[1], 'view.db');
    const db = new Database(view);
    try {
      db.exec('ALTER TABLE games RENAME TO records; CREATE VIEW games AS SELECT * FROM records');
    } finally {
      db.close();
    }
    const linked = path.join(cwd, 'also.db');
    fs.linkSync(candidate, linked);
    const result = run(['--delete']);
    expect(result.status).toBe(0);
    expect(fs.existsSync(view)).toBe(true);
    expect(fs.existsSync(candidate)).toBe(true);
    expect(fs.existsSync(linked)).toBe(true);
  });

  it('preserves files with SQLite sidecars, including the sidecars', () => {
    const busy = ['-wal', '-shm', '-journal'].map((suffix) => {
      const file = copy(roots[0], `busy${suffix}.db`);
      fs.writeFileSync(file + suffix, 'reserved');
      return [file, file + suffix];
    });
    const result = run(['--delete']);
    expect(result.status).toBe(0);
    for (const [file, sidecar] of busy) {
      expect(fs.readFileSync(file)).toEqual(fs.readFileSync(backup));
      expect(fs.readFileSync(sidecar, 'utf8')).toBe('reserved');
    }
  });

  it('previews a closed WAL database without creating sidecars', () => {
    const db = new Database(candidate);
    db.pragma('journal_mode=WAL');
    db.close();
    const result = run(['--dry-run']);
    expect(result.status).toBe(0);
    expect(result.stdout).toContain(candidate);
    expect(fs.readdirSync(path.dirname(candidate))).toEqual([path.basename(candidate)]);
  });
});
