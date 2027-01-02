import Database from 'better-sqlite3';
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { gzipSync } from 'node:zlib';
import { main } from '../../../scripts/debug-parity-game';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';
import type { GameState, Move, Player } from '../../../src/shared/types/game';

const project = path.resolve(__dirname, '../../..');

// Player 1 captures twice in one turn. The stacks hold rings of both players,
// so a ring order read the wrong way round shows up as a difference.
const TURN: Array<Partial<Move> & Pick<Move, 'type' | 'player'>> = [
  { type: 'skip_placement', player: 1 },
  {
    type: 'overtaking_capture',
    player: 1,
    from: { x: 3, y: 3 },
    captureTarget: { x: 3, y: 5 },
    to: { x: 3, y: 6 },
  },
  {
    type: 'continue_capture_segment',
    player: 1,
    from: { x: 3, y: 6 },
    captureTarget: { x: 5, y: 6 },
    to: { x: 6, y: 6 },
  },
  { type: 'no_line_action', player: 1 },
  { type: 'no_territory_action', player: 1 },
  { type: 'place_ring', player: 2, to: { x: 0, y: 0 }, placementCount: 1 },
];
const CAPTURE = 1;
const LINE_STEP = 3;
const TERRITORY_STEP = 4;

interface PythonState {
  currentPlayer: number;
  currentPhase: string;
  board: { stacks: Record<string, { rings: number[] }> };
}

function opening(): GameState {
  const players = [1, 2].map((playerNumber): Player => ({
    id: `p${playerNumber}`,
    username: `Player ${playerNumber}`,
    type: 'ai',
    playerNumber,
    isReady: true,
    timeRemaining: 600,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  const time = { type: 'rapid' as const, initialTime: 600, increment: 0 };
  const state = createInitialGameState('made-up', 'square8', players, time, false);
  state.gameStatus = 'active';
  const stacks: Array<[number, number, number[]]> = [
    [3, 3, [1, 2]],
    [3, 5, [2]],
    [5, 6, [2]],
  ];
  for (const [x, y, rings] of stacks) {
    state.board.stacks.set(`${x},${y}`, {
      position: { x, y },
      rings,
      stackHeight: rings.length,
      capHeight: 1,
      controllingPlayer: rings[0],
    });
    for (const owner of rings) state.players[owner - 1].ringsInHand -= 1;
  }
  return state;
}

/** Python stores the top ring last and keeps the capture chain in its own object. */
function asPython(state: GameState): PythonState {
  const { chainCapturePosition, ...rest } = serializeGameState(state);
  for (const stack of Object.values(rest.board.stacks)) stack.rings = [...stack.rings].reverse();
  return {
    ...rest,
    chainCaptureState: chainCapturePosition ? { currentPosition: chainCapturePosition } : null,
  } as PythonState;
}

describe('debug-parity-game', () => {
  let dir: string;
  let dbPath: string;
  let after: PythonState[];

  beforeAll(async () => {
    const engine = new CanonicalReplayEngine({
      gameId: 'made-up',
      boardType: 'square8',
      numPlayers: 2,
      initialState: opening(),
      strictReplay: true,
    });
    after = [];
    for (const [k, step] of TURN.entries()) {
      const result = await engine.applyMove({
        id: `m${k}`,
        to: { x: 0, y: 0 },
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: k + 1,
        ...step,
      } as Move);
      if (!result.success) throw new Error(`The made-up game is not legal: ${result.error}`);
      after.push(asPython(result.state));
    }
  });

  beforeEach(() => {
    dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'rr-debug-parity-')));
    dbPath = path.join(dir, 'made up.db');
  });
  afterEach(() => {
    jest.restoreAllMocks();
    fs.rmSync(dir, { recursive: true, force: true });
  });

  function record({ states = after, compress = false, first = 0 } = {}) {
    const db = new Database(dbPath);
    try {
      db.exec(`
        CREATE TABLE games (
          game_id TEXT, board_type TEXT, num_players INTEGER, winner INTEGER, total_moves INTEGER,
          total_turns INTEGER, created_at TEXT, completed_at TEXT, game_status TEXT, source TEXT,
          termination_reason TEXT, duration_ms INTEGER);
        CREATE TABLE game_players (
          game_id TEXT, player_number INTEGER, player_type TEXT, ai_type TEXT, ai_difficulty INTEGER,
          ai_profile_id TEXT, final_eliminated_rings INTEGER, final_territory_spaces INTEGER);
        CREATE TABLE game_initial_state (game_id TEXT, initial_state_json TEXT, compressed INTEGER);
        CREATE TABLE game_moves (
          game_id TEXT, move_number INTEGER, turn_number INTEGER, player INTEGER, phase TEXT,
          move_type TEXT, move_json TEXT, think_time_ms INTEGER, engine_eval REAL);
        CREATE TABLE game_history_entries (
          game_id TEXT, move_number INTEGER, state_after_json TEXT, compressed_states INTEGER);
        INSERT INTO games (game_id, board_type, num_players, total_moves, total_turns, created_at, game_status)
          VALUES ('made-up', 'square8', 2, 6, 2, '2026-01-01', 'active');
      `);
      db.prepare('INSERT INTO game_initial_state VALUES (?, ?, 0)').run(
        'made-up',
        JSON.stringify(asPython(opening()))
      );
      const addMove = db.prepare(
        "INSERT INTO game_moves VALUES ('made-up', ?, 0, ?, '', ?, ?, NULL, NULL)"
      );
      const addState = db.prepare("INSERT INTO game_history_entries VALUES ('made-up', ?, ?, ?)");
      TURN.forEach((move, k) => {
        addMove.run(k + first, move.player, move.type, JSON.stringify(move));
        if (!states[k]) return;
        const json = JSON.stringify(states[k]);
        addState.run(
          k + first,
          compress ? gzipSync(json).toString('base64') : json,
          Number(compress)
        );
      });
    } finally {
      db.close();
    }
  }

  function change(sql: string) {
    const db = new Database(dbPath);
    try {
      db.exec(sql);
    } finally {
      db.close();
    }
  }

  async function run(args = ['--db', dbPath, '--game', 'made-up']) {
    const out: string[] = [];
    const err: string[] = [];
    jest.spyOn(console, 'log').mockImplementation((text = '') => void out.push(text));
    jest.spyOn(console, 'error').mockImplementation((text = '') => void err.push(text));
    const code = await main(args);
    return { code, out: out.join('\n'), err: err.join('\n') };
  }

  const count = (text: string, part: string) => text.split(part).length - 1;

  it.each([
    { compress: false, first: 0 },
    { compress: true, first: 1 },
  ])('shows and matches every position of a sound recording: %j', async (shape) => {
    record(shape);
    const before = fs.readFileSync(dbPath);

    const { code, out, err } = await run();

    expect({ code, err }).toEqual({ code: 0, err: '' });
    expect(count(out, 'States match')).toBe(TURN.length);
    expect(out).toContain('Loaded 6 moves from Python DB');
    expect(out).toContain('Initial state:\n  Phase: ring_placement, Player: 1');
    expect(out).toContain('Stacks: 3,3:p1h2, 3,5:p2h1, 5,6:p2h1');
    const capture = out.split('--- Move k=')[CAPTURE + 1];
    expect(capture).toContain(
      '1: overtaking_capture by p1 ---\n  From: (3,3)\n  To: (3,6)\n\n  TS BEFORE:\n' +
        '    Phase: movement, Player: 1, Status: active\n' +
        '    Players: p1(elim=0,terr=0), p2(elim=0,terr=0)\n    Collapsed: none\n'
    );
    for (const side of ['TS AFTER', 'PYTHON state_after']) {
      expect(capture).toContain(
        `  ${side}:\n    Phase: chain_capture, Player: 1, Status: active\n` +
          '    Players: p1(elim=0,terr=0), p2(elim=0,terr=0)\n    Collapsed: none\n' +
          '    Stacks: 3,6:p1h3, 5,6:p2h1\n'
      );
    }
    expect(fs.readFileSync(dbPath)).toEqual(before);
    expect(fs.readdirSync(dir)).toEqual(['made up.db']);
  });

  it('names each difference and goes on with the next move', async () => {
    const states = structuredClone(after);
    const wrong = states[CAPTURE];
    const { '3,6': own, '5,6': other } = wrong.board.stacks;
    wrong.board.stacks = {
      '3,6': { ...own, rings: [2, 1], stackHeight: 2 } as typeof own,
      '7,7': other,
    };
    wrong.currentPhase = 'line_processing';
    wrong.currentPlayer = 2;
    record({ states });

    const { code, out } = await run();

    expect(code).toBe(1);
    expect(count(out, 'DIVERGENCE DETECTED')).toBe(1);
    expect(count(out, 'States match')).toBe(TURN.length - 1);
    expect(out).toMatch(/TS hash: {5}1:chain_capture:.*\n {4}Python hash: 2:line_processing:/);
    expect(out).toContain('Phase mismatch: TS=chain_capture, Python=line_processing');
    expect(out).toContain('Player mismatch: TS=1, Python=2');
    expect(out).toContain('Differs at 3,6: TS=(p1 h3), Py=(p1 h2)');
    expect(out).toContain('Missing in TS: stack at 7,7 (p2 h1)');
    expect(out).toContain('Extra in TS: stack at 5,6 (p2 h1)');
  });

  it('notices a stack that differs only in the order of its rings', async () => {
    const states = structuredClone(after);
    states[CAPTURE].board.stacks['3,6'].rings.reverse();
    record({ states });

    const { code, out } = await run();

    expect(code).toBe(1);
    expect(count(out, 'DIVERGENCE DETECTED')).toBe(1);
    expect(count(out, 'States match')).toBe(TURN.length - 1);
  });

  it('shows the third number of a hex coordinate', async () => {
    record();
    change(
      `UPDATE game_moves SET move_json = json_set(move_json, '$.from.z', -6, '$.to.z', -9) WHERE move_number = ${CAPTURE}`
    );

    expect((await run()).out).toContain('  From: (3,3,-6)\n  To: (3,6,-9)\n');
  });

  it('gives no hint about a missing step when the move type is an old one', async () => {
    record();
    change(
      `UPDATE game_moves SET move_type = 'choose_line_reward' WHERE move_number = ${LINE_STEP}`
    );

    const { code, err } = await run();

    expect(code).toBe(1);
    expect(err).toContain(`ERROR applying move k=${LINE_STEP} (choose_line_reward by p1): `);
    expect(err).not.toContain('is still in');
  });

  it.each([
    { step: LINE_STEP, phase: 'line_processing', next: 'no_territory_action by p1' },
    { step: TERRITORY_STEP, phase: 'territory_processing', next: 'place_ring by p2' },
  ])('stops where the $phase step is missing', async ({ step, phase, next }) => {
    record();
    change(`DELETE FROM game_moves WHERE move_number = ${step}`);

    const { code, out, err } = await run();

    expect(code).toBe(1);
    expect(err).toContain(`ERROR applying move k=${step} (${next}): `);
    expect(err).toContain(`At move k=${step}, p1 is still in ${phase}.`);
    expect(count(out, 'States match')).toBe(step);
    expect(count(out, '--- Move k=')).toBe(step + 1);
    expect(count(out, 'TS AFTER')).toBe(step);
  });

  it('says so when the recording holds no positions', async () => {
    record({ states: [] });

    const { code, out } = await run();

    expect(code).toBe(0);
    expect(count(out, 'TS AFTER')).toBe(TURN.length);
    expect(out).toContain('PYTHON state_after: not recorded');
    expect(out).toContain('Not compared: 6 moves');
  });

  it('shows only the requested number of moves', async () => {
    record();

    const { code, out } = await run(['--db', dbPath, '--game', 'made-up', '--moves', '2']);

    expect(code).toBe(0);
    expect(count(out, '--- Move k=')).toBe(2);
    expect(out).toContain('Only the first 2 of 6 moves');
  });

  it.each(['games', 'game_players', 'game_initial_state', 'game_moves', 'game_history_entries'])(
    'names the missing table %s',
    async (table) => {
      record();
      change(`DROP TABLE ${table}`);

      expect(await run()).toEqual({
        code: 2,
        out: '',
        err: `Error: Missing table in ${dbPath}: ${table}`,
      });
    }
  );

  it('leaves changes that wait in a -wal file where they are', async () => {
    record();
    const copy = path.join(dir, 'copy.db');
    const writer = new Database(dbPath);
    try {
      writer.pragma('journal_mode = WAL');
      writer.exec('DROP TABLE game_players');
      // Copied while the writer is open, because closing it would empty the -wal file.
      for (const end of ['', '-wal']) fs.copyFileSync(dbPath + end, copy + end);
    } finally {
      writer.close();
    }
    const read = () => ['', '-wal'].map((end) => fs.readFileSync(copy + end));
    const before = read();

    const { code, err } = await run(['--db', copy, '--game', 'made-up']);

    expect({ code, err }).toEqual({
      code: 2,
      err: `Error: Missing table in ${copy}: game_players`,
    });
    expect(read()).toEqual(before);
  });

  it('explains a missing file, game or initial state, and damaged data', async () => {
    expect(await run()).toMatchObject({ code: 2, err: `Error: Database not found: ${dbPath}` });
    expect(fs.existsSync(dbPath)).toBe(false);

    record();
    expect(await run(['--db', dbPath, '--game', 'other'])).toMatchObject({
      code: 2,
      err: `Error: Game other not found in ${dbPath}`,
    });

    change("UPDATE game_history_entries SET state_after_json = '{' WHERE move_number = 2");
    const damaged = await run();
    expect(damaged.code).toBe(2);
    expect(damaged.err).toContain('Cannot read the recorded state after move 2: ');

    change('DELETE FROM game_initial_state');
    expect(await run()).toMatchObject({
      code: 2,
      err: `Error: Game made-up has no initial state in ${dbPath}`,
    });

    fs.writeFileSync(dbPath, 'not a database, only some text');
    expect(await run()).toMatchObject({ code: 2, err: 'Error: file is not a database' });
  });

  it.each([
    [[]],
    [['--db', 'x.db']],
    [['--game', 'made-up']],
    [['--db', 'x.db', '--game', 'made-up', '--moves', '0']],
    [['--db', 'x.db', '--game', 'made-up', '--moves', 'all']],
    [['--db', 'x.db', '--game', 'made-up', '--typo']],
  ])('refuses the options %j', async (args) => {
    const { code, out, err } = await run(args);
    expect({ code, out }).toEqual({ code: 2, out: '' });
    expect(err).toMatch(/^Error: .*--(db|moves|typo)/);
  });

  it('works from the command line and passes on the exit code', () => {
    record();
    change(`DELETE FROM game_moves WHERE move_number = ${LINE_STEP}`);
    const start = (...args: string[]) => {
      const result = spawnSync(
        process.execPath,
        [
          '-r',
          require.resolve('ts-node/register/transpile-only'),
          path.join(project, 'scripts/debug-parity-game.ts'),
          ...args,
        ],
        {
          cwd: dir,
          encoding: 'utf8',
          timeout: 25000,
          env: { ...process.env, TS_NODE_PROJECT: path.join(project, 'tsconfig.server.json') },
        }
      );
      if (result.error) throw result.error;
      return result;
    };

    const help = start('--help');
    expect(help.status).toBe(0);
    expect(help.stdout).toContain('Usage:');

    const replay = start('--db', 'made up.db', '--game', 'made-up');
    expect(replay.status).toBe(1);
    expect(replay.stdout).toContain('=== Debugging parity for game made-up ===');
    expect(replay.stderr).toContain(`At move k=${LINE_STEP}, p1 is still in line_processing.`);
  }, 60000);
});
