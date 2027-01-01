/**
 * Points for rings × stacks, the limit on claims, and the rules of a new game.
 * See docs/rules/STANDARD_RULES.md.
 */
import { hashGameState, pointsOf, pointsTarget, scoreOfTurn } from '../../src/shared/engine';
import { claimLimits } from '../../src/shared/engine/claimLimits';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { applyRecordedDeparture } from '../../src/shared/engine/recordedDeparture';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { ZodSerializedGameStateSchema } from '../../src/shared/engine/contracts/validators';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Move, Player, RulesOptions } from '../../src/shared/types/game';

const ON: RulesOptions = { swapRuleEnabled: false, ringsPerPlayer: 24, scoring: 'multiplier' };
const OFF: RulesOptions = { swapRuleEnabled: false, ringsPerPlayer: 24 };
const cell = (at: string) => ({ x: at.charCodeAt(0) - 97, y: Number(at[1]) - 1 });
const key = (at: string) => `${cell(at).x},${cell(at).y}`;

function start(rules: RulesOptions = ON): GameState {
  const players = [1, 2].map(
    (playerNumber) =>
      ({
        id: `p${playerNumber}`,
        username: `Player ${playerNumber}`,
        playerNumber,
        type: 'human',
        isReady: true,
        timeRemaining: 0,
        ringsInHand: 24,
        eliminatedRings: 0,
        territorySpaces: 0,
      }) as Player
  );
  const time = { initialTime: 600, increment: 0, type: 'rapid' as const };
  const state = createInitialGameState('g', 'square8', players, time, false, 1, rules);
  return { ...state, gameStatus: 'active' };
}

interface Setup {
  /** Rings from the bottom up. */
  stacks?: Record<string, number[]>;
  markers?: Record<string, number>;
  land?: Record<string, number>;
  points?: number[];
  out?: [number, number];
  hand?: [number, number];
  phase?: GameState['currentPhase'];
  rules?: RulesOptions;
}

function position(setup: Setup): GameState {
  const state = start(setup.rules);
  for (const [at, up] of Object.entries(setup.stacks ?? {})) {
    const rings = [...up].reverse();
    const other = rings.findIndex((ring) => ring !== rings[0]);
    state.board.stacks.set(key(at), {
      position: cell(at),
      rings,
      stackHeight: rings.length,
      capHeight: other < 0 ? rings.length : other,
      controllingPlayer: rings[0],
    });
  }
  for (const [at, player] of Object.entries(setup.markers ?? {})) {
    state.board.markers.set(key(at), { player, position: cell(at), type: 'regular' });
  }
  for (const [at, player] of Object.entries(setup.land ?? {})) {
    state.board.collapsedSpaces.set(key(at), player);
  }
  const out = setup.out ?? [0, 0];
  const hand = setup.hand ?? [5, 5];
  const owned = (player: number) => Object.values(setup.land ?? {}).filter((p) => p === player);
  return {
    ...state,
    currentPhase: setup.phase ?? 'movement',
    totalRingsEliminated: out[0] + out[1],
    players: state.players.map((p, i) => ({
      ...p,
      eliminatedRings: out[i],
      ringsInHand: hand[i],
      territorySpaces: owned(i + 1).length,
    })),
    ...(setup.points && {
      turnPoints: { points: setup.points, ringsAtTurnStart: out[0] },
    }),
  };
}

const EMPTY: Partial<Record<GameState['currentPhase'], Move['type']>> = {
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

/** One engine step; like every host, it adds the move to the history. */
function step(state: GameState, move: Move) {
  const result = processTurn(state, move);
  const { nextState } = result;
  if (nextState.moveHistory.length > state.moveHistory.length) return result;
  return { ...result, nextState: { ...nextState, moveHistory: [...state.moveHistory, move] } };
}

function play(state: GameState, type: Move['type'], from?: string, to?: string, count = 1) {
  const move = getValidMoves(state).find(
    (m) =>
      m.type === type &&
      (!from || (m.from?.x === cell(from).x && m.from.y === cell(from).y)) &&
      (!to || (m.to?.x === cell(to).x && m.to.y === cell(to).y))
  );
  if (!move) throw new Error(`No ${type} ${from ?? ''} ${to ?? ''} in ${state.currentPhase}`);
  let result = step(state, count > 1 ? { ...move, placementCount: count } : move);
  // Phases without a choice are closed with their empty move, as every host does.
  for (;;) {
    const { nextState } = result;
    const empty = EMPTY[nextState.currentPhase];
    if (nextState.gameStatus !== 'active' || !empty || getValidMoves(nextState).length) break;
    result = step(nextState, {
      ...move,
      type: empty,
      to: { x: 0, y: 0 },
      from: undefined,
      player: nextState.currentPlayer,
    } as Move);
  }
  return result;
}

/** Two placements on empty spaces and a move each. */
function threeTurns(rules: RulesOptions): GameState {
  let state = start(rules);
  for (const [at, to, count] of [
    ['h5', 'h3', 1],
    ['g6', 'a6', 2],
    ['b5', 'h5', 1],
  ] as const) {
    state = play(state, 'place_ring', undefined, at, count).nextState;
    state = play(state, 'move_stack', at, to).nextState;
  }
  return state;
}

describe('multiplier scoring', () => {
  it('scores rings eliminated × stacks at the end of the turn', () => {
    const state = threeTurns(ON);
    // Seat one landed on its own marker with a single ring and still has h3.
    expect(state.players[0].eliminatedRings).toBe(1);
    expect(pointsOf(state)).toEqual([1, 0]);
    expect(state.currentPlayer).toBe(2);
    expect(scoreOfTurn(state)).toEqual({ rings: 0, stacks: 1, points: 0 });
  });

  it('replays earned points, not just the scoring headers, after a notation export', () => {
    const rulesOptions = rulesForNewGame('square8', 2);
    const state = threeTurns(rulesOptions);
    const text = serializeGameNotation({
      boardType: state.boardType,
      numPlayers: state.players.length,
      moves: state.moveHistory,
      rulesOptions,
    });
    const replayed = replayGameNotation(text);
    expect(pointsOf(replayed.initialState)).toEqual([0, 0]);
    expect(pointsOf(replayed.finalState)).toEqual([1, 0]);
    expect(replayed.finalState.turnPoints).toEqual(state.turnPoints);
    expect(replayed.finalState.currentPlayer).toBe(2);
  });

  it('leaves states without the option as they are', () => {
    const state = threeTurns(OFF);
    expect(state).not.toHaveProperty('turnPoints');
    expect(serializeGameState(state)).not.toHaveProperty('turnPoints');
    expect(state.players[0].eliminatedRings).toBe(1);
  });

  it('wins with 36 points, not with the usual number of rings', () => {
    const setup: Setup = {
      stacks: { a1: [1, 1, 1], h8: [1], e8: [2, 2] },
      markers: { a4: 1 },
      out: [23, 0],
    };
    const short = play(position({ ...setup, points: [33, 0] }), 'move_stack', 'a1', 'a4');
    expect(short.nextState.players[0].eliminatedRings).toBe(24);
    expect(short.nextState.gameStatus).toBe('active');
    expect(pointsOf(short.nextState)).toEqual([35, 0]);

    const enough = play(position({ ...setup, points: [34, 0] }), 'move_stack', 'a1', 'a4');
    expect(enough.nextState).toMatchObject({ gameStatus: 'completed', winner: 1 });
    expect(enough.victoryResult).toMatchObject({ winner: 1, reason: 'ring_elimination' });
    expect(pointsOf(enough.nextState)).toEqual([36, 0]);

    const today = play(position({ ...setup, rules: OFF }), 'move_stack', 'a1', 'a4');
    expect(today.nextState).toMatchObject({ gameStatus: 'completed', winner: 1 });
  });

  it('puts territory before points when one turn reaches both', () => {
    const land: Record<string, number> = {};
    for (const file of 'efgh') for (let y = 1; y <= 8; y++) land[`${file}${y}`] = 1;
    const state = position({
      stacks: { a1: [1, 1, 1], c8: [1], d8: [2, 2] },
      markers: { a2: 1, a4: 1 },
      land,
      points: [34, 0],
    });
    const { nextState, victoryResult } = play(state, 'move_stack', 'a1', 'a4');
    expect(victoryResult).toMatchObject({ winner: 1, reason: 'territory_control' });
    expect(nextState.winner).toBe(1);
  });

  it('gives nothing for a forced elimination', () => {
    const land: Record<string, number> = {};
    for (const at of ['a2', 'b1', 'b2', 'h7', 'g8', 'g7']) land[at] = 2;
    const state = position({
      stacks: { a1: [1, 1], h8: [2, 1], d4: [2, 2] },
      land,
      hand: [0, 5],
      phase: 'forced_elimination',
      points: [10, 0],
    });
    expect(scoreOfTurn(state).points).toBe(0);
    const { nextState } = play(state, 'forced_elimination', undefined, 'h8');
    expect(nextState.players[0].eliminatedRings).toBe(1);
    expect(pointsOf(nextState)).toEqual([10, 0]);
    expect(nextState.currentPlayer).toBe(2);
    expect(nextState.turnPoints?.ringsAtTurnStart).toBe(0);
  });

  it('gives nothing to a player without a stack', () => {
    const state = position({
      stacks: { a1: [1], d4: [2, 2] },
      markers: { a4: 1 },
      points: [10, 0],
    });
    const { nextState } = play(state, 'move_stack', 'a1', 'a4');
    expect(nextState.players[0].eliminatedRings).toBe(1);
    expect(pointsOf(nextState)).toEqual([10, 0]);
  });

  it('plays to another target when one is given', () => {
    const rules: RulesOptions = { ...ON, pointsTarget: 42 };
    const setup: Setup = {
      stacks: { a1: [1, 1, 1], h8: [1], e8: [2, 2] },
      markers: { a4: 1 },
      rules,
    };
    const short = play(position({ ...setup, points: [39, 0] }), 'move_stack', 'a1', 'a4').nextState;
    expect(short.gameStatus).toBe('active');
    const enough = play(
      position({ ...setup, points: [40, 0] }),
      'move_stack',
      'a1',
      'a4'
    ).nextState;
    expect(enough).toMatchObject({ gameStatus: 'completed', winner: 1 });
    expect(pointsTarget(enough)).toBe(42);
  });

  it('keeps the points when a game is saved and loaded, and in its hash', () => {
    const state = threeTurns(ON);
    const saved = JSON.parse(JSON.stringify(serializeGameState(state)));
    expect(ZodSerializedGameStateSchema.safeParse(saved).success).toBe(true);
    expect(deserializeGameState(saved).turnPoints).toEqual(state.turnPoints);
    const other = { ...state, turnPoints: { points: [2, 0], ringsAtTurnStart: 0 } };
    expect(hashGameState(other)).not.toBe(hashGameState(state));
  });
});

describe('the limit on claims', () => {
  const KEEP: RulesOptions = { ...ON, territoryClaim: 'keep-a-stack' };
  /** Seat one's markers cut off a1, where seat two has a stack; seat two has another stack elsewhere. */
  const claims = (mine: Record<string, number[]>, rules: RulesOptions) => {
    const state = position({
      stacks: { a1: [2], h8: [2, 2], ...mine },
      markers: { a2: 1, b1: 1 },
      phase: 'territory_processing',
      rules,
    });
    return getValidMoves(state).filter((m) => m.type === 'choose_territory_option').length;
  };

  it('needs a second stack outside the region', () => {
    expect(claims({ e5: [1, 1] }, ON)).toBe(1);
    expect(claims({ e5: [1, 1] }, KEEP)).toBe(0);
    expect(claims({ e5: [1, 1], g3: [1] }, KEEP)).toBe(1);
  });

  it('counts only stacks the player controls', () => {
    expect(claims({ e5: [1, 1], g3: [1, 2] }, KEEP)).toBe(0);
  });

  it('is set per game', () => {
    expect(claimLimits(start(KEEP))).toEqual({ keepsStack: true });
    expect(claimLimits(start(ON))).toEqual({});
  });
});

describe('a player who leaves on their own turn', () => {
  it("does not count towards the next player's points", () => {
    const players = [1, 2, 3].map(
      (playerNumber) =>
        ({
          id: `p${playerNumber}`,
          username: `Player ${playerNumber}`,
          playerNumber,
          type: 'human',
          isReady: true,
          timeRemaining: 0,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        }) as Player
    );
    const state = createInitialGameState(
      'three',
      'square8',
      players,
      { type: 'rapid', initialTime: 600, increment: 0 },
      false,
      1,
      rulesForNewGame('square8', 3)
    );
    state.gameStatus = 'active';
    state.players[0].eliminatedRings = 5;
    state.players[1].eliminatedRings = 2;
    state.turnPoints = { points: [10, 4, 0], ringsAtTurnStart: 5 };
    const next = applyRecordedDeparture(state, {
      id: 'leave',
      type: 'resign',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    });
    expect(next.currentPlayer).toBe(2);
    expect(next.turnPoints).toEqual({ points: [10, 4, 0], ringsAtTurnStart: 2 });
  });
});

describe('the rules of a new game', () => {
  const boards = ['square8', 'square19', 'hex8', 'hexagonal'] as const;

  it('score points on every board, with these rings and targets for 2, 3 and 4 players', () => {
    const table = boards.map((board) =>
      [2, 3, 4].map((players) => {
        const rules = rulesForNewGame(board, players);
        expect(rules.scoring).toBe('multiplier');
        return [rules.ringsPerPlayer, rules.pointsTarget];
      })
    );
    expect(Object.fromEntries(boards.map((board, i) => [board, table[i]]))).toEqual({
      square8: [
        [24, 72],
        [24, 30],
        [24, 27],
      ],
      square19: [
        [72, 192],
        [72, 144],
        [72, 108],
      ],
      hex8: [
        [24, 96],
        [15, 30],
        [15, 30],
      ],
      hexagonal: [
        [120, 720],
        [96, 360],
        [96, 240],
      ],
    });
    expect(rulesForNewGame('square8', 2, { leaveRing: false })).toEqual({
      swapRuleEnabled: false,
      ringsPerPlayer: 24,
      scoring: 'multiplier',
      pointsTarget: 48,
      territoryClaim: 'keep-a-stack',
    });
    expect(rulesForNewGame('square8', 4)).toMatchObject({
      departureProtocol: 'play-on-v1',
      ringsPerPlayer: 24,
      pointsTarget: 27,
      landTarget: 'alone',
      claimStacks: 'one-player',
      realMoves: 'played',
    });
  });

  it('keep a stack on every board, with sudden death as the other choice', () => {
    for (const board of boards) {
      const keeps = (claim?: 'keep-a-stack' | 'last-stack') =>
        rulesForNewGame(board, 2, { claim }).territoryClaim === 'keep-a-stack';
      expect(keeps()).toBe(true);
      expect(keeps('last-stack')).toBe(false);
      expect(keeps('keep-a-stack')).toBe(true);
    }
  });

  it('are the earlier rules when a classic game is asked for', () => {
    expect(rulesForNewGame('square8', 2, { classic: true })).toEqual({ swapRuleEnabled: false });
    expect(rulesForNewGame('hex8', 3, { classic: true, claim: 'keep-a-stack' })).toEqual({
      departureProtocol: 'play-on-v1',
    });
  });

  it('are written into the notation and read back', () => {
    for (const choice of [{}, { claim: 'last-stack' as const }, { classic: true }]) {
      const rulesOptions = rulesForNewGame('square8', 2, choice);
      const text = serializeGameNotation({
        boardType: 'square8',
        numPlayers: 2,
        moves: [],
        rulesOptions,
      });
      expect(replayGameNotation(text).finalState.rulesOptions).toEqual(rulesOptions);
    }
    expect(() =>
      replayGameNotation('[Board "square8"]\n[Players "2"]\n[Scoring "multiplier"]\n\n*')
    ).toThrow(/belong together/);
  });
});
