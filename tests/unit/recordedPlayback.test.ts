import { prepareRecordedPlayback } from '../../src/client/sandbox/recordedPlayback';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { LoadableScenario } from '../../src/client/sandbox/scenarioTypes';
import {
  buildTestFixtureFromGameState,
  importScenarioFromFile,
} from '../../src/client/sandbox/statePersistence';
import { RecordingError, replayRecordedActions } from '../../src/shared/replay/recordedActions';
import { hashGameState } from '../../src/shared/engine/core';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import type { BoardType, Move } from '../../src/shared/types/game';
import { games, toRecord } from '../utils/differentialRecords';
import { digest } from '../utils/pythonBoardDigest';

function recording(boardType: BoardType, playerCount: 2 | 3 | 4 = 2) {
  const game = games.find((g) => g.players === playerCount && g.board === boardType);
  if (!game) throw new Error(`Missing ${boardType} ${playerCount}p recording`);
  const record = toRecord(game);
  if (record.winner == null) throw new Error('Expected a recorded winner');
  const state = serializeGameState({ ...reconstructStateAtMove(record, 0), gameStatus: 'active' });
  const scenario: LoadableScenario = {
    state,
    boardType,
    playerCount,
    source: 'custom',
    category: 'custom',
    name: 'Playback',
    id: 'probe',
    tags: [],
    createdAt: '2026-01-01',
    description: '',
    selfPlayMeta: {
      gameId: 'probe',
      dbPath: 'fixture',
      totalMoves: game.moves.length,
      completed: true,
      winner: record.winner,
      rows: game.moves.map((m, i) => ({
        moveNumber: i,
        phase: String(m.phase),
        player: Number(m.player),
        moveType: String(m.type),
      })),
      moves: JSON.parse(JSON.stringify(game.moves)) as Move[],
    },
  };
  return { scenario, game };
}

// These recordings ended when only one player had rings, before the
// three-round rule. Playback must preserve the result saved at that time.
it.each([
  ['hex8', 3],
  ['hexagonal', 3],
  ['hexagonal', 4],
  ['square19', 4],
] as const)('keeps the older %s %ip win in the last frame and history', (board, players) => {
  const { scenario, game } = recording(board, players);
  const playback = prepareRecordedPlayback(scenario);
  if (!playback) throw new Error('Expected a recorded timeline');
  const { snapshots, final } = playback;
  expect(
    snapshots.map((s) => [
      s.currentPlayer,
      s.currentPhase,
      s.gameStatus,
      s.winner ?? null,
      digest(s),
    ])
  ).toEqual(game.states);
  expect(final).toBe(snapshots.at(-1));
  expect(final.history.at(-1)).toMatchObject({
    statusAfter: 'completed',
    phaseAfter: 'game_over',
    stateHashAfter: hashGameState(final),
  });
});

it('restores only a confirmed last-player ending, including a snapshot with no actions', () => {
  const { scenario } = recording('hex8', 3);
  const meta = scenario.selfPlayMeta;
  if (!meta?.moves) throw new Error('Expected a recorded move list');
  const record = {
    boardType: scenario.boardType,
    numPlayers: scenario.playerCount,
    initialState: scenario.state,
    moves: meta.moves,
    totalMoves: meta.totalMoves,
    completed: true,
    winner: meta.winner,
  };
  const visit = jest.fn();
  const result = replayRecordedActions(record, record.totalMoves, visit);
  expect(visit).toHaveBeenCalledTimes(record.totalMoves);
  expect(visit.mock.calls.at(-1)?.[2]).toBe(result);
  expect(result.gameStatus).toBe('completed');
  expect(replayRecordedActions(record, record.totalMoves - 1).gameStatus).toBe('active');
  expect(() => replayRecordedActions({ ...record, winner: 2 })).toThrow(RecordingError);

  const active = replayRecordedActions({ ...record, completed: false, winner: null });
  expect(active.gameStatus).toBe('active');
  const snapshot = {
    ...record,
    initialState: serializeGameState(active),
    moves: [],
    totalMoves: 0,
  };
  visit.mockClear();
  expect(replayRecordedActions(snapshot, 0, visit)).toMatchObject({
    gameStatus: 'completed',
    winner: record.winner,
  });
  expect(visit).not.toHaveBeenCalled();
});

it.each(['square8', 'hex8'] as const)(
  'preserves every %s recorded position and both forced eliminations',
  (board) => {
    const { scenario, game } = recording(board);
    const handler = { requestChoice: jest.fn() };
    const engine = new ClientSandboxEngine({
      config: { numPlayers: 2, boardType: board, playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    const timeline = prepareRecordedPlayback(scenario)!;
    engine.initFromSerializedState(
      scenario.state,
      ['human', 'human'],
      handler,
      undefined,
      timeline
    );
    expect(engine.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
    for (let i = 0; i < game.moves.length; i++) {
      const state = engine.getStateAtMoveIndex(i + 1)!;
      expect(state.moveHistory.length).toBe(i + 1);
      expect(state.history.length).toBe(i + 1);
      expect(state.history[i].action.type).toBe(game.moves[i].type);
      expect([
        state.currentPlayer,
        state.currentPhase,
        state.gameStatus,
        state.winner ?? null,
        digest(state),
      ]).toEqual(game.states[i]);
    }
    expect(
      engine.getGameState().moveHistory.filter((m) => m.type === 'forced_elimination')
    ).toHaveLength(2);
    expect(handler.requestChoice).not.toHaveBeenCalled();
  }
);

it.each([
  'row',
  'number',
  'actor',
  'phase',
  'type',
  'payload',
  'winner',
  'missing',
  'extra',
  'after-end',
])('rejects %s conflicts before exposing any frames', (kind) => {
  const { scenario } = recording('hex8');
  const meta = scenario.selfPlayMeta!;
  const row = meta.rows![3];
  const action = meta.moves![3];
  switch (kind) {
    case 'row':
      row.moveNumber++;
      break;
    case 'number':
      action.moveNumber++;
      break;
    case 'actor':
      row.player = 7;
      break;
    case 'phase':
      row.phase = 'movement';
      break;
    case 'type':
      row.moveType = 'forced_elimination';
      break;
    case 'payload':
      meta.moves![0].to = { x: 42, y: 42 };
      break;
    case 'winner':
      meta.winner = 2;
      break;
    case 'missing':
      meta.moves!.pop();
      break;
    case 'extra':
      meta.totalMoves--;
      break;
    case 'after-end':
      meta.rows!.push({ ...row, moveNumber: meta.totalMoves });
      meta.moves!.push({ ...action, moveNumber: ++meta.totalMoves });
      break;
  }
  expect(() => prepareRecordedPlayback(scenario)).toThrow(RecordingError);
});

describe('compact fixture playback', () => {
  const load = (boardType: BoardType, moveHistory: unknown[]) =>
    importScenarioFromFile({
      text: async () =>
        JSON.stringify({
          kind: 'ringrift_sandbox_fixture_v1',
          boardType,
          rngSeed: 42,
          moveHistory,
        }),
    } as File);

  it.each(['square8', 'hex8'] as const)(
    'replays the same %s frames with or without ordinal numbers',
    async (board) => {
      const numbered = recording(board).game.moves.slice(0, 4);
      const compact = numbered.map(({ moveNumber: _n, ...move }) => move);
      const reference = prepareRecordedPlayback(await load(board, numbered));
      if (!reference) throw new Error('Numbered fixture has no timeline');
      expect(reference.snapshots).toHaveLength(numbered.length);
      const loaded = await load(board, compact);
      const result = prepareRecordedPlayback(loaded);
      if (!result) throw new Error('Compact fixture has no timeline');
      expect(result.snapshots.map(digest)).toEqual(reference.snapshots.map(digest));
      expect(result.final.moveHistory).toEqual(reference.final.moveHistory);
      expect(result.final.moveHistory.map((move) => move.moveNumber)).toEqual([1, 2, 3, 4]);
      expect(loaded.selfPlayMeta?.moves).toEqual(compact);
    }
  );

  it.each([null, 0, 2])('refuses an explicit incorrect first number (%p)', async (moveNumber) => {
    const first = recording('square8').game.moves[0];
    await expect(load('square8', [{ ...first, moveNumber }])).rejects.toThrow('moveHistory[0]');
    const saved = await load('square8', [first]);
    const action = saved.selfPlayMeta?.moves?.[0];
    if (!action) throw new Error('Missing fixture action');
    Object.assign(action, { moveNumber });
    expect(() => prepareRecordedPlayback(saved)).toThrow(RecordingError);
  });

  it('never renumbers a database recording even if its filename matches the fixture marker', () => {
    const { scenario } = recording('square8');
    const meta = scenario.selfPlayMeta;
    if (!meta?.moves?.length) throw new Error('Missing archive actions');
    meta.dbPath = 'sandbox_fixture';
    Reflect.deleteProperty(meta.moves[0], 'moveNumber');
    expect(() => prepareRecordedPlayback(scenario)).toThrow(RecordingError);
  });

  it('still rejects a wrong player when a compact action has no number', async () => {
    const { moveNumber: _n, ...first } = recording('square8').game.moves[0];
    const loaded = await load('square8', [{ ...first, player: 2 }]);
    expect(() => prepareRecordedPlayback(loaded)).toThrow(RecordingError);
  });
});

it('keeps an imported mid-turn fixture at its saved position without replaying its own prefix', async () => {
  const { scenario } = recording('hex8');
  const after = prepareRecordedPlayback(scenario)!.snapshots[0];
  const fixture = buildTestFixtureFromGameState(after);
  const file = { text: async () => JSON.stringify(fixture) } as File;
  const loaded = await importScenarioFromFile(file);
  expect(prepareRecordedPlayback(loaded)).toBeUndefined();
  expect(loaded.state.moveHistory).toHaveLength(1);
  expect(loaded.state.currentPhase).toBe('movement');
  expect(loaded.state.mustMoveFromStackKey).toEqual(after.mustMoveFromStackKey);
});

it.each(['square8', 'hex8'] as const)(
  'reimports %s recordings with Python optional fields, recovery and forced elimination intact',
  async (board) => {
    const { scenario } = recording(board);
    for (const action of scenario.selfPlayMeta!.moves!) {
      Object.assign(action, { actualDistance: null, collapsedMarkers: null, formation: null });
      if (action.to.z === undefined) Object.assign(action.to, { z: null });
    }
    const timeline = prepareRecordedPlayback(scenario)!;
    const fixture = buildTestFixtureFromGameState(timeline.final);
    const loaded = await importScenarioFromFile({
      text: async () => JSON.stringify(fixture),
    } as File);
    const result = loaded.state;
    expect(result.moveHistory).toHaveLength(timeline.snapshots.length);
    expect(result.moveHistory.filter((m) => m.type === 'forced_elimination')).toHaveLength(2);
    if (board === 'square8') {
      const recovery = timeline.final.moveHistory.find((m) => m.type === 'recovery_slide')!;
      expect(result.moveHistory[recovery.moveNumber - 1]).toMatchObject({
        recoveryMode: recovery.recoveryMode,
        extractionStacks: recovery.extractionStacks,
      });
    }
    expect(result.winner).toBe(timeline.final.winner);
  }
);

describe('importing a turn in progress', () => {
  const from = { x: 2, y: 3 };
  const opponent = { x: 3, y: 3 };
  const empty = { x: 5, y: 4 };
  const stack = (position: typeof from, player: number) => ({
    position,
    rings: [player],
    controllingPlayer: player,
    capHeight: 1,
    stackHeight: 1,
  });

  async function open(fields: Record<string, unknown>) {
    const { state } = recording('square8').scenario;
    state.board.stacks = { '2,3': stack(from, 1), '3,3': stack(opponent, 2) };
    const fixture = {
      kind: 'ringrift_sandbox_fixture_v1',
      boardType: 'square8',
      state: { ...state, currentPlayer: 1, currentPhase: 'movement', ...fields },
    };
    const scenario = await importScenarioFromFile({
      text: async () => JSON.stringify(fixture),
    } as File);
    const handler = { requestChoice: jest.fn() };
    const engine = new ClientSandboxEngine({
      config: { numPlayers: 2, boardType: 'square8', playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    engine.initFromSerializedState(scenario.state, ['human', 'human'], handler);
    return engine;
  }

  it('keeps legal destinations when a saved turn is unrestricted or points to the active stack', async () => {
    for (const fields of [{}, { mustMoveFromStackKey: '2,3' }]) {
      const engine = await open(fields);
      expect(engine.getValidLandingPositionsForCurrentPlayer(from)).toContainEqual({ x: 2, y: 4 });
      expect(engine.getValidMoves(1)).toContainEqual(
        expect.objectContaining({ type: 'move_stack', from })
      );
    }
  });

  it.each(['5,4', '3,3'])(
    'refuses a forced origin at %s instead of offering only a pass',
    async (key) => {
      await expect(open({ mustMoveFromStackKey: key })).rejects.toThrow(/current player's stack/);
    }
  );

  it('keeps chain continuations from an explicit origin or the previous landing', async () => {
    const moveHistory = [
      {
        id: 'hop',
        type: 'overtaking_capture',
        player: 1,
        to: from,
        moveNumber: 1,
        thinkTime: 0,
        timestamp: '2025-01-01T00:00:00Z',
      },
    ];
    for (const fields of [{ chainCapturePosition: from }, { moveHistory }]) {
      const engine = await open({ currentPhase: 'chain_capture', ...fields });
      expect(engine.getValidMoves(1)).toContainEqual(
        expect.objectContaining({ type: 'continue_capture_segment', from })
      );
    }
  });

  it.each([empty, opponent])(
    'refuses a broken chain origin at %j instead of offering only skip capture',
    async (pos) => {
      await expect(
        open({ currentPhase: 'chain_capture', chainCapturePosition: pos })
      ).rejects.toThrow(/current player's stack/);
    }
  );
});
