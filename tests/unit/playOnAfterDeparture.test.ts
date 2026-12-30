/** The others play on when someone leaves a game of three or four (RR-CANON-R185). */
import * as fs from 'fs';
import * as path from 'path';
import { GameEngine } from '../../src/server/game/GameEngine';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { hashGameStateSHA256 } from '../../src/shared/engine/core';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { departedSeats, departureRulesForNewGame } from '../../src/shared/engine/departures';
import { finalRanking } from '../../src/shared/engine/finalRanking';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { RecordingError, replayRecordedActions } from '../../src/shared/replay/recordedActions';
import { checkReplayVictory } from '../../src/shared/replay/replayVictory';
import { createLpsTrackingState } from '../../src/shared/engine/lpsTracking';
import { asOlderLastPlayerWin, trackTurnStartLps } from '../../src/shared/engine/turnStartLps';
import type { BoardType, GameResult, GameState, Move } from '../../src/shared/types/game';
import type { GameRecord } from '../../src/shared/types/gameRecord';
import { rankingPlayers } from '../utils/finalRankingCases';

interface DepartureGame {
  board: BoardType;
  ringsPerPlayer: number;
  seed: number;
  players: number;
  seen: string[];
  winner: number;
  ranks: number[];
  left: number[];
  moves: Array<Record<string, unknown>>;
  hashes: string[];
}
/** Written by ai-service/scripts/generate_departure_games.py. Python checks the same file. */
const games: DepartureGame[] = JSON.parse(
  fs.readFileSync(path.join(__dirname, '../fixtures/departure-games.json'), 'utf8')
);
const named = games.map((g) => [`${g.board} ${g.players}p seed ${g.seed}`, g] as const);
const time = { type: 'rapid' as const, initialTime: 600, increment: 5 };
const rulesOf = (g: DepartureGame) => ({
  ringsPerPlayer: g.ringsPerPlayer,
  ...departureRulesForNewGame(g.players),
});
const movesOf = (g: DepartureGame) =>
  g.moves.map(
    (m, i) =>
      ({
        to: { x: 0, y: 0 },
        ...m,
        id: String(i + 1),
        thinkTime: 0,
        timestamp: new Date(0),
      }) as unknown as Move
  );
const ranksOf = (g: DepartureGame) => Object.fromEntries(g.ranks.map((rank, i) => [i + 1, rank]));

function fresh(count = 3, rules: GameState['rulesOptions'] = departureRulesForNewGame(count)) {
  const state = createInitialGameState(
    'play-on',
    'square8',
    rankingPlayers(count, 18),
    time,
    false,
    undefined,
    rules
  );
  return { ...state, gameStatus: 'active' } as GameState;
}
function leave(player: number, moveNumber: number, type: 'resign' | 'timeout' = 'resign'): Move {
  return {
    id: String(moveNumber),
    type,
    player,
    moveNumber,
    to: { x: 0, y: 0 },
    timestamp: new Date(0),
    thinkTime: 0,
  };
}
function play(state: GameState, move: Move) {
  const result = processTurn(state, move);
  const next = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
  return { state: next, victory: result.victoryResult };
}
const put = (state: GameState, key: string, ...rings: number[]) => {
  const [x, y] = key.split(',').map(Number);
  const cap = rings.findIndex((r) => r !== rings[0]);
  state.board.stacks.set(key, {
    position: { x, y },
    rings,
    stackHeight: rings.length,
    capHeight: cap === -1 ? rings.length : cap,
    controllingPlayer: rings[0],
  });
};

describe('random games with departures, shared with Python', () => {
  it('cover every kind of departure', () => {
    const seen = new Set(games.flatMap((g) => g.seen));
    expect([...seen].sort()).toEqual([
      'another turn',
      'during a turn',
      'ended by leaving',
      'own turn',
      'played out',
      'several left',
    ]);
  });

  it.each(named)('same position after every move: %s', async (_name, game) => {
    const engine = new CanonicalReplayEngine({
      strictReplay: true,
      gameId: 'shared',
      boardType: game.board,
      numPlayers: game.players,
      initialState: {
        ...createInitialGameState(
          'shared',
          game.board,
          rankingPlayers(game.players, game.ringsPerPlayer),
          time,
          false,
          undefined,
          rulesOf(game)
        ),
        gameStatus: 'active',
      },
    });
    const moves = movesOf(game);
    const frames: string[] = [];
    const final = replayRecordedActions(
      {
        initialState: serializeGameState(engine.getState() as GameState),
        boardType: game.board,
        numPlayers: game.players,
        totalMoves: moves.length,
        moves,
        completed: true,
        winner: game.winner,
      },
      moves.length,
      (_before, _move, state) => frames.push(hashGameStateSHA256(state))
    );
    expect(frames).toEqual(game.hashes);
    expect(finalRanking(final, game.winner)).toMatchObject({ ranks: ranksOf(game) });
    for (const [i, move] of moves.entries()) {
      const result = await engine.applyMove(move);
      expect({ i, ok: result.success, error: result.error }).toEqual({ i, ok: true });
      expect({ i, hash: hashGameStateSHA256(engine.getState() as GameState) }).toEqual({
        i,
        hash: game.hashes[i],
      });
    }
    expect(engine.getState()).toMatchObject({ gameStatus: 'completed', winner: game.winner });
  });

  it.each(named)('reload and final places on the server: %s', async (_name, game) => {
    const engine = new GameEngine(
      'reload',
      game.board,
      rankingPlayers(game.players, game.ringsPerPlayer),
      time,
      false,
      undefined,
      undefined,
      rulesOf(game)
    );
    const end = await engine.recoverMoves(movesOf(game));
    expect(end?.winner).toBe(game.winner);
    // The first to leave is last, below everyone who stayed.
    expect(end?.finalRanking?.ranks).toEqual(ranksOf(game));
    expect([...(end?.finalRanking?.left ?? [])].sort()).toEqual([...game.left].sort());
    expect(hashGameStateSHA256(engine.getGameState())).toBe(game.hashes[game.hashes.length - 1]);
  });

  it.each(named)('replays as a saved record: %s', async (_name, game) => {
    const moves = movesOf(game);
    const state = reconstructStateAtMove(
      {
        id: 'record',
        boardType: game.board,
        numPlayers: game.players,
        isRated: false,
        players: [],
        rulesOptions: rulesOf(game),
        outcome: 'last_player_standing',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
        startedAt: new Date(0),
        endedAt: new Date(0),
        totalMoves: moves.length,
        totalDurationMs: 0,
        moves,
        metadata: {
          recordVersion: '1.0',
          createdAt: new Date(0),
          source: 'self_play',
          tags: ['result_unavailable'],
        },
      } as unknown as GameRecord,
      moves.length
    );
    expect(state.winner).toBe(game.winner);
    expect(finalRanking(state, game.winner)).toMatchObject({ ranks: ranksOf(game) });
  });
});

describe('one departure', () => {
  it.each([1, 2])('starts a fresh round count when seat %i leaves at a turn boundary', (seat) => {
    const before = fresh();
    const lps = createLpsTrackingState();
    trackTurnStartLps({ ...before, currentPlayer: 3 }, lps);
    trackTurnStartLps(before, lps);
    const after = play(before, leave(seat, 1)).state;
    const expected = createLpsTrackingState();
    trackTurnStartLps(after, expected);
    expect(checkReplayVictory(after, before, lps)).toEqual(after);
    expect(lps).toEqual(expected);
  });

  it.each([
    { departureProtocol: 'play-on-v1', boardEdges: 'joined', leaveRing: 'either' },
    { departureProtocol: 'r185-v1', turnProtocol: 'explicit-v2' },
  ] as const)('accepts only effective recorded departures under $departureProtocol', (rules) => {
    const state = fresh(3, rules);
    const move = leave(2, 1, 'timeout');
    const record = {
      initialState: serializeGameState(state),
      boardType: state.board.type,
      numPlayers: 3,
      moves: [move],
      totalMoves: 1,
      completed: false,
    };
    const row = { moveNumber: 0, phase: 'ring_placement', player: 2, moveType: 'timeout' };
    const after = replayRecordedActions({ ...record, rows: [row] });
    expect(after.currentPlayer).toBe(1);
    expect(after.board.edges).toBe(state.board.edges);
    expect(after.rulesOptions).toMatchObject(rules);
    expect(departedSeats(after)).toEqual([2]);
    const placement = getValidMoves(state).find((m) => m.type === 'place_ring');
    if (!placement) throw new Error('Expected a placement');
    expect(replayRecordedActions({ ...record, moves: [placement] })).toMatchObject({
      currentPlayer: 1,
      currentPhase: 'movement',
    });
    const own = replayRecordedActions({
      ...record,
      moves: [placement, leave(1, 2)],
      totalMoves: 2,
      rows: [
        { ...row, player: 1, moveType: 'place_ring' },
        { moveNumber: 1, player: 1, phase: 'movement', moveType: 'resign' },
      ],
    });
    expect(own.currentPlayer).toBe(2);
    expect(departedSeats(own)).toEqual([1]);
    for (const invalid of [
      { ...record, rows: [{ ...row, player: 1 }] },
      { ...record, rows: [{ ...row, phase: 'movement' }] },
      { ...record, rows: [{ ...row, moveType: 'resign' }] },
      { ...record, initialState: serializeGameState(fresh(3, {})) },
      { ...record, moves: [{ ...placement, player: 2 }] },
    ]) {
      expect(() => replayRecordedActions(invalid)).toThrow(RecordingError);
    }
    for (const first of [placement, move]) {
      expect(() =>
        replayRecordedActions({ ...record, moves: [first, leave(2, 2)], totalMoves: 2 })
      ).toThrow(/invalid action at step 2/);
    }
  });

  it('takes the rings off without credit and starts the next turn', () => {
    const state = fresh();
    put(state, '2,2', 1, 1, 2);
    put(state, '4,4', 1);
    put(state, '5,5', 3, 1);
    const { state: after, victory } = play(state, leave(1, 1));
    expect(victory).toBeUndefined();
    expect([...after.board.stacks].map(([key, s]) => [key, s.rings])).toEqual([
      ['2,2', [2]],
      ['5,5', [3]],
    ]);
    expect(after.board.stacks.get('2,2')).toMatchObject({
      controllingPlayer: 2,
      stackHeight: 1,
      capHeight: 1,
    });
    expect(after.players.map((p) => [p.ringsInHand, p.eliminatedRings])).toEqual([
      [0, 0],
      [18, 0],
      [18, 0],
    ]);
    expect(after).toMatchObject({
      currentPlayer: 2,
      currentPhase: 'ring_placement',
      gameStatus: 'active',
      victoryThreshold: state.victoryThreshold,
    });
    expect(state.board.stacks.get('2,2')?.rings).toEqual([1, 1, 2]);
  });

  it('of somebody else is possible between turns, not during one', () => {
    const state = fresh();
    expect(play(state, leave(3, 1)).state).toMatchObject({
      currentPlayer: 1,
      gameStatus: 'active',
    });
    const placement = getValidMoves(state).find((m) => m.type === 'place_ring')!;
    const placed = play(state, placement).state;
    expect(() => processTurn(placed, leave(3, 2))).toThrow('boundary');
    expect(play(placed, leave(1, 2)).state.currentPlayer).toBe(2);
  });

  it('never counts twice, and never lets a leaver win', () => {
    const { state } = play(fresh(), leave(1, 1));
    expect(() => processTurn(state, leave(1, 2))).toThrow('departure');
    const saved = deserializeGameState(JSON.parse(JSON.stringify(serializeGameState(state))));
    expect(departedSeats(saved)).toEqual([1]);
    expect(hashGameStateSHA256(saved)).toBe(hashGameStateSHA256(state));
    expect(() => processTurn(saved, leave(1, 2))).toThrow('departure');
  });

  it('ends the game when one player has not left', () => {
    let state = fresh(4);
    for (const [i, seat] of [2, 1].entries()) {
      state = play(state, leave(seat, i + 1)).state;
      expect(state.gameStatus).toBe('active');
    }
    const last = play(state, leave(3, 3, 'timeout'));
    expect(last.victory).toMatchObject({ winner: 4, reason: 'timeout' });
    expect(finalRanking(last.state, 4)).toMatchObject({ ranks: { 4: 1, 3: 2, 1: 3, 2: 4 } });
  });

  it('goes on while somebody without rings has stayed', () => {
    const state = fresh();
    state.players[1].ringsInHand = 0;
    const after = play(state, leave(3, 1));
    expect(after.victory).toBeUndefined();
    expect(after.state.gameStatus).toBe('active');
    // A play-on departure cannot be an old immediate last-player win.
    expect(asOlderLastPlayerWin(after.state, { reason: 'last_player_standing', winner: 1 })).toBe(
      after.state
    );
    const record = {
      initialState: serializeGameState(state),
      boardType: state.board.type,
      numPlayers: 3,
      totalMoves: 1,
      moves: [leave(3, 1)],
      completed: false,
    };
    expect(replayRecordedActions(record).gameStatus).toBe('active');
    expect(() => replayRecordedActions({ ...record, completed: true, winner: 1 })).toThrow(
      /recorded result/
    );
    // A truncated recording must not turn the first or second round into a win.
    const moves: unknown[] = [...record.moves];
    // Leave no capture or line decision between movement and turn end.
    const placements = [
      { x: 0, y: 0 },
      { x: 2, y: 0 },
      { x: 4, y: 5 },
    ];
    for (const [i, from] of placements.entries()) {
      const turn = [
        { type: 'place_ring', to: from, placementCount: 1 },
        { type: 'move_stack', from, to: { x: from.x, y: from.y + 1 } },
        { type: 'no_line_action' },
        { type: 'no_territory_action' },
      ];
      for (const action of turn) moves.push({ ...action, player: 1, moveNumber: moves.length + 1 });
      const end = { ...record, moves, totalMoves: moves.length, completed: true, winner: 1 };
      if (i + 1 < 3) {
        expect(
          replayRecordedActions({ ...record, moves, totalMoves: moves.length }).gameStatus
        ).toBe('active');
        expect(() => replayRecordedActions(end)).toThrow(/recorded result/);
      } else {
        expect(replayRecordedActions(end)).toMatchObject({ gameStatus: 'completed', winner: 1 });
      }
    }
  });

  it('does not change older games or games for two', () => {
    expect(departureRulesForNewGame(2)).toEqual({});
    const older = new GameEngine('older', 'square8', rankingPlayers(3, 18), time, false);
    Object.assign((older as unknown as { gameState: GameState }).gameState, {
      gameStatus: 'active',
    });
    expect(older.resignPlayer(1).gameResult).toMatchObject({ winner: 2, reason: 'resignation' });
  });
});

describe('server engine', () => {
  const start = (count = 3) => {
    const engine = new GameEngine(
      'live',
      'square8',
      rankingPlayers(count, 18),
      time,
      false,
      undefined,
      undefined,
      departureRulesForNewGame(count)
    );
    expect(engine.startGame()).toBe(true);
    return engine;
  };
  const place = async (engine: GameEngine) => {
    const { currentPlayer } = engine.getGameState();
    const move = engine.getValidMoves(currentPlayer).find((m) => m.type === 'place_ring')!;
    expect((await engine.makeMove(move)).success).toBe(true);
  };
  const finishTurn = async (engine: GameEngine) => {
    const seat = engine.getGameState().currentPlayer;
    let result;
    while (engine.getGameState().currentPlayer === seat) {
      const move = engine.getValidMoves(seat)[0];
      result = await engine.makeMove(move);
      expect(result.success).toBe(true);
    }
    return result;
  };
  const summary = (engine: GameEngine) => {
    const state = engine.getGameState();
    return [state.currentPlayer, state.currentPhase, state.gameStatus, departedSeats(state)];
  };

  it('lets the player to move leave at once, also during the turn', async () => {
    const engine = start();
    await place(engine);
    expect(await engine.playOnWithout(1)).toMatchObject({ success: true });
    expect(summary(engine)).toEqual([2, 'ring_placement', 'active', [1]]);
    expect(engine.getGameState().board.stacks.size).toBe(0);
    await finishTurn(engine);
    expect(engine.getGameState().currentPlayer).toBe(3);
  });

  it('waits for the turn in progress when somebody else leaves, also after a restart', async () => {
    const engine = start();
    await place(engine);
    expect(await engine.playOnWithout(3)).toEqual({ success: true });
    expect(await engine.playOnWithout(3)).toEqual({ success: false });
    expect(summary(engine)).toEqual([1, 'movement', 'active', []]);

    const saved = JSON.parse(JSON.stringify(engine.getInternalStateForPersistence()));
    expect(saved.pendingLeavers).toEqual([3]);
    const restarted = start();
    await restarted.recoverMoves(engine.getGameState().moveHistory);
    restarted.restorePendingLeavers(saved.pendingLeavers);
    expect(() => restarted.verifyInternalStateAfterReplay(saved)).not.toThrow();
    for (const wrong of [[4], [3, 3], 'x'])
      expect(() => start().restorePendingLeavers(wrong)).toThrow('departures');

    for (const each of [engine, restarted]) {
      await finishTurn(each);
      expect(summary(each)).toEqual([2, 'ring_placement', 'active', [3]]);
      expect(each.getPendingLeavers()).toEqual([]);
      expect(each.getInternalStateForPersistence().pendingLeavers).toBeUndefined();
    }
  });

  it('ends with places when everyone else has left', async () => {
    const engine = start(4);
    await place(engine);
    await engine.playOnWithout(2);
    await engine.playOnWithout(3);
    const { gameResult } = await engine.playOnWithout(1);
    expect(gameResult).toMatchObject({
      winner: 4,
      reason: 'resignation',
      finalRanking: { ranks: { 4: 1, 3: 2, 2: 3, 1: 4 } },
    });
    expect(await engine.playOnWithout(4)).toEqual({ success: false });
  });

  it('does not accept a departure sent as a move', async () => {
    const engine = start();
    for (const type of ['resign', 'timeout'] as const)
      expect(
        (await engine.makeMove({ type, player: 1, to: { x: 0, y: 0 }, thinkTime: 0 })).success
      ).toBe(false);
    expect(summary(engine)).toEqual([1, 'ring_placement', 'active', []]);
  });
});

describe('local game', () => {
  const start = (numPlayers: number) =>
    new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers, playerKinds: Array(numPlayers).fill('human') },
      interactionHandler: { requestChoice: jest.fn() },
    });

  it('goes on after a clock runs out, and shows places at the end', async () => {
    const engine = start(3);
    expect(await engine.tryPlaceRings({ x: 3, y: 3 }, 1)).toBe(true);
    expect(engine.forfeitOnTime(1)).toBe(true);
    const state = engine.getGameState();
    expect(state).toMatchObject({
      gameStatus: 'active',
      currentPlayer: 2,
      currentPhase: 'ring_placement',
    });
    expect(state.board.stacks.size).toBe(0);
    expect(state.moveHistory.map((m) => m.type)).toEqual(['place_ring', 'timeout']);
    expect(state.history).toHaveLength(2);
    expect(engine.getStateAtMoveIndex(1)?.board.stacks.size).toBe(1);
    expect(engine.getVictoryResult()).toBeNull();
    // The next player starts a normal turn.
    expect(await engine.tryPlaceRings({ x: 4, y: 4 }, 1)).toBe(true);

    expect(engine.forfeitOnTime(2)).toBe(true);
    expect(engine.getGameState()).toMatchObject({ gameStatus: 'completed', winner: 3 });
    expect(engine.getVictoryResult()).toMatchObject({
      reason: 'timeout',
      winner: 3,
      finalRanking: { ranks: { 3: 1, 2: 2, 1: 3 } },
    } as Partial<GameResult>);
    expect(engine.forfeitOnTime(3)).toBe(false);
  });
});
