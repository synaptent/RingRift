import Database from 'better-sqlite3';
import { existsSync, mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { gzipSync } from 'zlib';
import { main } from '../../scripts/validate-fsm-active-mode';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import placement from '../../public/scenarios/vectors/placement.vectors.json';
import movement from '../../public/scenarios/vectors/movement.vectors.json';

const opening = placement.vectors[0].input.move;
const middle = movement.vectors[0].input;
const id = middle.state.gameId;

describe('recorded-game validation CLI', () => {
  let dir: string;
  let archive: string;
  let log: jest.SpiedFunction<typeof console.log>;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rr-fsm-'));
    archive = join(dir, 'games.db');
    log = jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.replaceProperty(process, 'env', { ...process.env });
    edit((db) =>
      db.exec(`
      CREATE TABLE games(game_id TEXT PRIMARY KEY, board_type TEXT, num_players INTEGER, total_moves INTEGER);
      CREATE TABLE game_moves(game_id TEXT, move_number INTEGER, move_json TEXT);
      CREATE TABLE game_initial_state(game_id TEXT, initial_state_json BLOB, compressed INTEGER);
    `)
    );
  });

  afterEach(() => {
    jest.restoreAllMocks();
    rmSync(dir, { recursive: true, force: true });
  });

  function edit(fn: (db: Database.Database) => void) {
    const db = new Database(archive);
    try {
      fn(db);
    } finally {
      db.close();
    }
  }

  function record(actions: unknown[], state?: unknown, compressed = false) {
    edit((db) => {
      db.prepare("INSERT INTO games VALUES(?, 'square8', 2, ?)").run(id, actions.length);
      actions.forEach((move, i) =>
        db
          .prepare('INSERT INTO game_moves VALUES(?, ?, ?)')
          .run(id, i, typeof move === 'string' ? move : JSON.stringify(move))
      );
      if (state !== undefined) {
        const text = JSON.stringify(state);
        db.prepare('INSERT INTO game_initial_state VALUES(?, ?, ?)').run(
          id,
          compressed ? gzipSync(text) : text,
          Number(compressed)
        );
      }
    });
  }

  async function run(...args: string[]) {
    const mode = process.env.RINGRIFT_FSM_VALIDATION_MODE;
    const status = await main(['--mode', 'active', '--db', archive, ...args]);
    expect(console).toHaveProperty('log', log);
    expect(process.env.RINGRIFT_FSM_VALIDATION_MODE).toBe(mode);
    const output = log.mock.calls.flat().join('\n');
    expect(output.includes('VALIDATION PASSED')).toBe(status === 0);
    return { status, output };
  }

  it('validates consecutive actions from a fresh board', async () => {
    record([opening, { ...middle.move, moveNumber: 2 }]);
    expect(await run()).toMatchObject({
      status: 0,
      output: expect.stringContaining('Moves validated: 2'),
    });
  });

  it.each([true, false])('uses the saved movement position (gzip %s)', async (compressed) => {
    record([middle.move], middle.state, compressed);
    expect(await run()).toMatchObject({
      status: 0,
      output: expect.stringContaining('Moves validated: 1'),
    });
  });

  it('accepts one-based rows and preserves both legacy CLI mode labels', async () => {
    record([opening]);
    edit((db) => db.exec('UPDATE game_moves SET move_number = 1'));
    const result = await run('--mode', 'both', '--verbose');
    expect(result.status).toBe(0);
    expect(result.output).toContain('[shadow]: 1 moves');
    expect(result.output).toContain('[active]: 1 moves');
  });

  it('rejects a gap in the database row sequence', async () => {
    record([opening, { ...middle.move, moveNumber: 2 }]);
    edit((db) => db.exec('UPDATE game_moves SET move_number = 2 WHERE move_number = 1'));
    expect(await run()).toMatchObject({ status: 1, output: expect.stringContaining('Move 2:') });
  });

  it('closes the handle if a replay table cannot be read', async () => {
    record([opening]);
    edit((db) => db.exec('DROP TABLE game_moves'));
    const close = jest.spyOn(Database.prototype, 'close');
    expect((await run()).status).toBe(1);
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('rejects the wrong actor even when the destination is free', async () => {
    record([{ ...opening, player: 2 }]);
    expect(await run()).toMatchObject({ status: 1, output: expect.stringContaining('Move 1:') });
  });

  it('fails when a move lacks its recorded action number', async () => {
    record([{ ...opening, moveNumber: undefined }]);
    expect((await run()).status).toBe(1);
  });

  it('fails if the engine reports a divergence while applying an otherwise legal move', async () => {
    record([opening]);
    const apply = CanonicalReplayEngine.prototype.applyMove;
    jest.spyOn(CanonicalReplayEngine.prototype, 'applyMove').mockImplementationOnce(async function (
      this: CanonicalReplayEngine,
      move
    ) {
      const result = await apply.call(this, move);
      const { log: write } = console;
      write('[FSM DIVERGENCE]');
      return result;
    });
    expect(await run()).toMatchObject({
      status: 1,
      output: expect.stringContaining('Divergences: 1'),
    });
  });

  it('rejects the same movement on an empty board', async () => {
    record([middle.move]);
    const result = await run();
    expect(result.status).toBe(1);
    expect(result.output).toMatch(/move 1:/i);
    expect(result.output).toContain('Moves validated: 0');
  });

  it('reports the first rejected action without counting it or reading later corrupt JSON', async () => {
    record([opening, { ...opening, moveNumber: 2 }, '{']);
    const result = await run();
    expect(result.status).toBe(1);
    expect(result.output).toMatch(/move 2:/i);
    expect(result.output).toContain('Moves validated: 1');
  });

  it('rejects malformed JSON and still reports which move failed', async () => {
    record(['{']);
    expect(await run()).toMatchObject({ status: 1, output: expect.stringMatching(/move 1:/i) });
  });

  it('never substitutes a fresh board for an invalid saved position', async () => {
    record([opening], null);
    expect((await run()).status).toBe(1);
  });

  it('does not validate a recording with missing move rows', async () => {
    record([opening]);
    edit((db) => db.exec('UPDATE games SET total_moves = 2'));
    expect((await run()).status).toBe(1);
  });

  it('rejects a database with no games', async () => {
    expect(await run()).toMatchObject({ status: 1, output: expect.stringMatching(/no games/i) });
  });

  it('rejects a recording with no actions', async () => {
    record([]);
    expect(await run()).toMatchObject({ status: 1, output: expect.stringMatching(/no moves/i) });
  });

  it('does not hide a missing input behind a good database or create the missing file', async () => {
    record([opening]);
    const missing = join(dir, 'absent.db');
    expect(await run('--db', missing)).toMatchObject({
      status: 1,
      output: expect.stringContaining(missing),
    });
    expect(existsSync(missing)).toBe(false);
  });

  it('stops at the first database error in fail-fast mode', async () => {
    edit((db) => db.exec('DROP TABLE games'));
    const missing = join(dir, 'never-read.db');
    const result = await run('--fail-fast', '--db', missing);
    expect(result.status).toBe(1);
    expect(result.output).toMatch(/no such table/i);
    expect(result.output).not.toContain(missing);
  });

  it.each(['0', '-1', '1.5', '12abc', '9007199254740992', ''])(
    'rejects invalid limit %j',
    async (value) => {
      record([opening]);
      expect(await run('--limit', value)).toMatchObject({
        status: 1,
        output: expect.stringContaining('--limit'),
      });
    }
  );

  it.each(['--db', '--limit', '--mode'])('rejects an incomplete %s argument', async (flag) => {
    record([opening]);
    expect(await run(flag)).toMatchObject({ status: 1, output: expect.stringContaining(flag) });
  });
});
