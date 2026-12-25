/**
 * NODE_ENV=test node --import tsx scripts/verify-recorded-playback.ts
 * Uses the twelve pinned controls unless --small-180 FILE or --qualification-160 FILE is supplied.
 * To create the larger file run generate_py_differential_fixture.py
 * --small-180 FILE from ai-service with the serial CPU guard enabled.
 * Use --explicit-turns with a freshly generated --controls-12, --small-180
 * or --qualification-160 FILE for the versioned per-action fingerprints.
 * --lone-seat-5 FILE checks the five recorded four-player handovers to the same seat.
 * Add --audit-host to compare the server after each recovered action and
 * check every explicit line, territory and recovery payment before applying it.
 * No database, clocks, AI, service or network required.
 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { hashGameState } from '../src/shared/engine/core';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { GameEngine } from '../src/server/game/GameEngine';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import { serializeGameState } from '../src/shared/engine/contracts/serialization';
import { prepareRecordedPlayback } from '../src/client/sandbox/recordedPlayback';
import { scenarioPositionError } from '../src/client/sandbox/scenarioValidation';
import {
  BOARD_CONFIGS,
  type BoardType,
  type GameState,
  type Move,
  type Player,
} from '../src/shared/types/game';
import { games as controls } from '../tests/utils/differentialRecords';
import { digest } from '../tests/utils/pythonBoardDigest';

type Trace = (typeof controls)[number] & {
  turnProtocol?: 'explicit-v2';
  fingerprints?: string[];
  stillOpen?: boolean;
};
const key = (game: Trace) => [game.board, game.players, game.seed].join('/');

/**
 * Four pinned recordings stop as soon as one player alone has rings, with that
 * player as the winner. By RR-CANON-R172 this player first has to be the only
 * one who can place, move or capture for three rounds in a row. So the game is
 * still open there, and another player can still win it on territory.
 */
const STILL_OPEN: Record<string, string> = {
  'hex8/3/3000': 'player 2 could capture in the last round before losing its rings',
  'hexagonal/3/3000': 'player 3 has been alone for two rounds, the third is still to be played',
  'hexagonal/4/4000': 'player 3 could still move on the last turn before losing its rings',
  'square19/4/4000': 'player 4 could still move on the last turn before losing its rings',
};
function byCurrentRule(game: Trace): Trace {
  if (!STILL_OPEN[key(game)]) return game;
  const [, , status, winner, position] = game.states[game.states.length - 1];
  assert(status === 'completed' && winner !== null, 'Expected the older ending of ' + key(game));
  return {
    ...game,
    stillOpen: true,
    states: [...game.states.slice(0, -1), [winner, 'ring_placement', 'active', null, position]],
  };
}
function cohort(args: string[]): { traces: Trace[]; input_sha256?: string } {
  if (!args.length) {
    assert.equal(controls.length, 12);
    const traces = controls.map(byCurrentRule);
    assert.deepEqual(
      traces.filter((t) => t.stillOpen).map(key),
      Object.keys(STILL_OPEN),
      'Wrong open games'
    );
    return { traces };
  }
  assert(
    args.length === 2 &&
      ['--lone-seat-5', '--small-180', '--qualification-160', '--controls-12'].includes(args[0]),
    'Expected --lone-seat-5 FILE, --controls-12 FILE, --small-180 FILE, --qualification-160 FILE or no arguments'
  );
  const bytes = readFileSync(args[1]);
  const data: Trace[] = JSON.parse(bytes.toString('utf8'));
  if (args[0] === '--lone-seat-5') {
    assert.deepEqual(data.map(key), [
      'square8/4/54004',
      'square8/4/54019',
      'square19/4/54200',
      'square8/4/5014',
      'square19/4/5202',
    ]);
    return { traces: data, input_sha256: createHash('sha256').update(bytes).digest('hex') };
  }
  if (args[0] === '--controls-12') {
    assert.deepEqual(data.map(key).sort(), controls.map(key).sort(), 'Wrong controls');
    return { traces: data, input_sha256: createHash('sha256').update(bytes).digest('hex') };
  }
  const qualification = args[0] === '--qualification-160';
  const count = qualification ? 160 : 180;
  assert(Array.isArray(data) && data.length === count, 'Expected ' + count + ' games');
  const keys = new Set(data.map(key));
  for (const board of ['square8', 'hex8'])
    for (const n of qualification ? [2] : [2, 3, 4])
      for (let i = 0; i < (qualification ? 80 : n === 2 ? 10 : 40); i++) {
        const id = [board, n, (qualification ? 121600 : n * 1000) + i].join('/');
        assert(keys.has(id), 'Missing seed ' + id);
      }
  return { traces: data, input_sha256: createHash('sha256').update(bytes).digest('hex') };
}
function check(state: GameState, trace: Trace, index: number, reader: string) {
  const actual = [
    state.currentPlayer,
    state.currentPhase,
    state.gameStatus,
    state.winner ?? null,
    digest(state),
  ];
  if (trace.turnProtocol) {
    assert.equal(state.rulesOptions?.turnProtocol, trace.turnProtocol, reader + ' lost protocol');
    assert.equal(
      createHash('sha256').update(hashGameState(state)).digest('hex').slice(0, 16),
      trace.fingerprints?.[index],
      reader + ' fingerprint after ' + (index + 1)
    );
  }
  const expected = trace.states[index];
  if (JSON.stringify(actual) !== JSON.stringify(expected))
    throw new Error(
      reader +
        ' action ' +
        (index + 1) +
        ' got ' +
        JSON.stringify(actual) +
        ' expected ' +
        JSON.stringify(expected)
    );
}
type HostAudit = {
  states: number;
  payments: Record<string, number>;
};

/** Exercise the real recovery loop with observers only in the test harness. */
class ObservedHost extends GameEngine {
  private observed = 0;
  private trace?: Trace;
  private audit?: HostAudit;

  observe(trace: Trace, audit: HostAudit) {
    this.trace = trace;
    this.audit = audit;
  }

  override async makeMove(move: Parameters<GameEngine['makeMove']>[0]) {
    const audit = this.audit;
    const trace = this.trace;
    if (audit && trace && move.type === 'eliminate_rings_from_stack') {
      const state = this.getGameState();
      const context = move.eliminationContext ?? state.currentPhase;
      const message = 'Pending ' + context + ' at ' + (this.observed + 1);
      const listed = this.getValidMoves(move.player);
      const expected = getValidMoves(state).map(moveMatchKey).sort();
      assert(expected.length > 0, message + ' missing in orchestrator');
      assert.deepEqual(listed.map(moveMatchKey).sort(), expected, message + ' differs from server');
      const key = moveMatchKey(move as Move);
      assert.equal(expected.filter((k) => k === key).length, 1, message + ' not uniquely offered');
      audit.payments[context] = (audit.payments[context] ?? 0) + 1;
    }
    const result = await super.makeMove(move);
    if (trace && audit && result.success) {
      check(this.getGameState(), trace, this.observed++, 'server recovery');
      audit.states++;
    }
    return result;
  }
}

async function verify(trace: Trace, audit?: HostAudit) {
  const boardType = trace.board as BoardType;
  const gameId = 'fixture-' + key(trace);
  const numPlayers = trace.players;
  const length = trace.moves.length;
  assert(
    length > 0 &&
      trace.states.length === length &&
      trace.states[length - 1][2] === (trace.stillOpen ? 'active' : 'completed'),
    'Incomplete trace'
  );
  const players: Player[] = Array.from({ length: numPlayers }, (_, i) => ({
    id: 'seat-' + i,
    playerNumber: i + 1,
    username: 'Seat ' + (i + 1),
    type: 'ai',
    ringsInHand: BOARD_CONFIGS[boardType].ringsPerPlayer,
    eliminatedRings: 0,
    territorySpaces: 0,
    timeRemaining: 600000,
    isReady: true,
  }));
  const rulesOptions = trace.turnProtocol ? { turnProtocol: trace.turnProtocol } : undefined;
  const initialState = rulesOptions
    ? { ...new CanonicalReplayEngine({ gameId, boardType, numPlayers }).getState(), rulesOptions }
    : undefined;
  const canonical = new CanonicalReplayEngine({
    initialState,
    gameId,
    boardType,
    numPlayers,
    strictReplay: true,
  });
  const moves = trace.moves.map((m, i) => ({
    ...m,
    id: String(i + 1),
    timestamp: new Date(0),
    thinkTime: 0,
  })) as Move[];
  const playback = prepareRecordedPlayback({
    id: gameId,
    createdAt: new Date(0).toISOString(),
    playerCount: numPlayers,
    boardType,
    category: 'custom',
    name: 'Differential',
    tags: [],
    description: '',
    source: 'custom',
    state: serializeGameState(canonical.getState()),
    selfPlayMeta: {
      dbPath: 'fixture',
      gameId,
      totalMoves: length,
      completed: !trace.stillOpen,
      winner: trace.states[length - 1][3],
      moves,
      rows: trace.moves.map((m, i) => ({
        moveNumber: i,
        moveType: String(m.type),
        player: Number(m.player),
        phase: String(m.phase),
      })),
    },
  });
  assert(playback && playback.snapshots.length === length, 'Missing frames');
  let reason: string | undefined;
  for (let i = 0; i < length; i++) {
    check(playback.snapshots[i], trace, i, 'browser');
    const result = await canonical.applyMove(moves[i]);
    if (!result.success) throw new Error('Canonical action ' + (i + 1) + ' ' + result.error);
    check(result.state, trace, i, 'canonical');
    reason = result.victoryResult?.reason;
  }
  const saved = JSON.parse(JSON.stringify(serializeGameState(playback.final)));
  const problem = scenarioPositionError(saved, boardType, numPlayers);
  assert(!problem, problem);
  const host = new ObservedHost(
    gameId,
    boardType,
    players,
    { type: 'rapid', initialTime: 600, increment: 0 },
    false,
    undefined,
    trace.seed,
    rulesOptions,
    true
  );
  try {
    if (audit) host.observe(trace, audit);
    const result = await host.recoverMoves(moves);
    check(host.getGameState(), trace, length - 1, 'server recovery');
    if (trace.stillOpen) {
      assert(!reason && !result, 'Open game has a result');
      return 'still_open';
    }
    assert(reason && result?.reason === reason, 'Terminal reason differs between readers');
    return reason;
  } finally {
    host.stopClocks();
  }
}
async function main() {
  assert(process.env.NODE_ENV === 'test', 'Requires NODE_ENV=test');
  const args = process.argv.slice(2);
  const audit: HostAudit | undefined = args.includes('--audit-host')
    ? { states: 0, payments: {} }
    : undefined;
  const explicit = args.includes('--explicit-turns');
  const { traces, input_sha256 } = cohort(
    args.filter((arg) => arg !== '--audit-host' && arg !== '--explicit-turns')
  );
  for (const t of traces) {
    assert.equal(t.turnProtocol, explicit ? 'explicit-v2' : undefined, 'Wrong protocol');
    assert.equal(
      t.fingerprints?.length,
      explicit ? t.moves.length : undefined,
      'Wrong fingerprint count'
    );
  }
  const failures: Array<{ key: string; error: string }> = [];
  let actions = 0;
  const reasons: Record<string, string> = {};
  for (const trace of traces) {
    try {
      reasons[key(trace)] = await verify(trace, audit);
      actions += trace.moves.length;
    } catch (err) {
      failures.push({ key: key(trace), error: err instanceof Error ? err.message : String(err) });
    }
  }
  process.stdout.write(
    JSON.stringify({
      input_sha256,
      ...(explicit ? { turnProtocol: 'explicit-v2', reasons } : {}),
      audit,
      games: traces.length,
      passed: traces.length - failures.length,
      stillOpen: traces.filter((t) => t.stillOpen).map(key),
      verifiedActions: actions,
      failures,
    }) + '\n'
  );
  if (failures.length || (audit && audit.states !== actions)) process.exitCode = 1;
}
void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
