/**
 * @jest-environment node
 *
 * One game of the orchestrator soak: how it ends, and which fault in the game
 * program leads to which violation.
 */
import fs from 'fs';
import path from 'path';

import {
  createBackendHost,
  createBackendHostFromVectorState,
  disposeBackendHost,
  playSoakGame,
  vectorLoadFailure,
  type GameRunResult,
  type SoakGame,
  type SoakHost,
} from '../../../scripts/utils/soakGame';
import type { GameEngine } from '../../../src/server/game/GameEngine';
import * as sharedEngine from '../../../src/shared/engine';
import type { GameState, Move } from '../../../src/shared/types/game';

jest.mock('../../../src/shared/engine', () => {
  const actual = jest.requireActual('../../../src/shared/engine');
  return { ...actual, isANMState: jest.fn(actual.isANMState) };
});

const GAME: SoakGame = {
  gameId: 'soak-test',
  boardType: 'square8',
  gameIndex: 3,
  seed: 21,
};
/** The planted faults begin after this many moves. */
const MOVES_BEFORE_FAULT = 7;

const engines: GameEngine[] = [];

function startEngine(): GameEngine {
  const engine = createBackendHost(GAME.gameId, GAME.boardType, GAME.seed);
  engines.push(engine);
  return engine;
}

afterEach(() => {
  engines.splice(0).forEach(disposeBackendHost);
});

interface Fault {
  state?: (state: GameState) => void;
  moves?: (moves: Move[], host: { status?: GameState['gameStatus'] }) => Move[];
  makeMove?: () => Promise<{ success: boolean; error?: string }>;
}

/** A real game that goes wrong in one way after a few moves. */
function hostWithFault(fault: Fault): SoakHost {
  const engine = startEngine();
  const forced: { status?: GameState['gameStatus'] } = {};
  let played = 0;
  const late = () => played >= MOVES_BEFORE_FAULT;
  return {
    getGameState: () => {
      const state = engine.getGameState();
      if (late()) fault.state?.(state);
      if (forced.status) state.gameStatus = forced.status;
      return state;
    },
    getValidMoves: (player) => {
      const moves = engine.getValidMoves(player);
      return late() && fault.moves ? fault.moves(moves, forced) : moves;
    },
    makeMove: (move) => {
      if (late() && fault.makeMove) return fault.makeMove();
      played += 1;
      return engine.makeMove(move);
    },
  };
}

function play(host: SoakHost, maxTurns = 40, log = (_: string) => {}): Promise<GameRunResult> {
  return playSoakGame(host, GAME, { maxTurns, onTurn: () => {}, log });
}

function firstStack(state: GameState) {
  return [...state.board.stacks.values()][0];
}

function endWith(
  state: GameState,
  winner: number | undefined,
  rings: number,
  spaces: number
): void {
  state.gameStatus = 'completed';
  state.winner = winner;
  state.players[0].eliminatedRings = rings;
  state.players[0].territorySpaces = spaces;
}

describe('a soak game without faults', () => {
  it('stops after the largest number of turns', async () => {
    const onTurn = jest.fn();
    const result = await playSoakGame(startEngine(), GAME, { maxTurns: 12, onTurn, log: () => {} });

    expect(result).toEqual({
      boardType: 'square8',
      hostMode: 'backend',
      gameIndex: 3,
      seed: 21,
      turns: 12,
      completed: false,
      hitMaxTurns: true,
      invariantViolations: [],
      victoryType: 'timeout',
    });
    expect(onTurn).toHaveBeenCalledTimes(12);
  });

  it('plays the same moves again for the same seed and reaches the end', async () => {
    const logs: string[][] = [[], []];
    const first = await play(startEngine(), 2000, (m) => logs[0].push(m));
    const second = await play(startEngine(), 2000, (m) => logs[1].push(m));

    expect(first.completed).toBe(true);
    expect(first.hitMaxTurns).toBe(false);
    expect(first.invariantViolations).toEqual([]);
    expect(second).toEqual(first);
    expect(logs[1]).toEqual(logs[0]);
    expect(logs[0][0]).toBe('[soak-test] Turn 0: Phase START -> ring_placement (player 1)');
    expect(logs[0].at(-1)).toMatch(/^\[soak-test\] Game completed: winner=[12], victoryType=/);
  });
});

describe('the kind of victory', () => {
  it.each<[string, GameRunResult['victoryType'], (state: GameState) => void]>([
    ['rings', 'elimination', (s) => endWith(s, 1, 99, 99)],
    ['territory', 'territory', (s) => endWith(s, 1, 0, 99)],
    ['anything else', 'unknown', (s) => endWith(s, 1, 0, 0)],
    ['no winner', undefined, (s) => endWith(s, undefined, 99, 99)],
  ])('by %s is %s', async (_name, victoryType, state) => {
    const result = await play(hostWithFault({ state }));

    expect(result).toMatchObject({ completed: true, hitMaxTurns: false, turns: 7 });
    expect(result.invariantViolations).toEqual([]);
    expect(result.victoryType).toBe(victoryType);
  });
});

describe('a fault in the game program', () => {
  const cases: Array<[id: string, message: RegExp, fault: Fault]> = [
    [
      'S_INVARIANT_DECREASED',
      /^S-invariant decreased from \d+ to -5$/,
      {
        state: (s) => {
          s.board.markers = new Map();
          s.board.collapsedSpaces = new Map();
          s.totalRingsEliminated = -5;
        },
      },
    ],
    [
      'TOTAL_RINGS_ELIMINATED_DECREASED',
      /^totalRingsEliminated decreased from 0 to -1$/,
      {
        state: (s) => {
          const marker = { player: 1, position: { x: 0, y: 0 }, type: 'regular' as const };
          s.board.markers = new Map([...Array(20).keys()].map((n) => [`planted ${n}`, marker]));
          s.totalRingsEliminated = -1;
        },
      },
    ],
    [
      'NEGATIVE_STACK_HEIGHT',
      /^Stack height < 0 at \d,\d$/,
      { state: (s) => void (firstStack(s).stackHeight = -1) },
    ],
    [
      'STACK_HEIGHT_MISMATCH',
      /^stackHeight \(9\) !== rings\.length \(\d\) at \d,\d$/,
      { state: (s) => void (firstStack(s).stackHeight = 9) },
    ],
    [
      'INVALID_CAP_HEIGHT',
      /^capHeight \(99\) out of range at \d,\d$/,
      { state: (s) => void (firstStack(s).capHeight = 99) },
    ],
    [
      'NEGATIVE_ELIMINATED_RINGS',
      /^Negative eliminatedRings for player 1: -1$/,
      { state: (s) => void (s.board.eliminatedRings = { 1: -1 }) },
    ],
    [
      'UNEXPECTED_GAME_STATUS',
      /gameStatus=paused$/,
      { state: (s) => void (s.gameStatus = 'paused') },
    ],
    [
      'ORCHESTRATOR_VALIDATE_MOVE_FAILED',
      /^orchestrator validateMove rejected move of type move_stack for player [12] in phase \w+: /,
      {
        moves: (moves) => [
          ...moves,
          { ...moves[0], type: 'move_stack', from: { x: 0, y: 0 }, to: { x: 99, y: 99 } },
        ],
      },
    ],
    ['ACTIVE_NO_CANDIDATE_MOVES', /no candidate moves were available/, { moves: () => [] }],
    [
      'HOST_REJECTED_MOVE',
      /^GameEngine\.makeMove rejected move of type \w+: planted$/,
      { makeMove: async () => ({ success: false, error: 'planted' }) },
    ],
    [
      'HOST_REJECTED_MOVE',
      /^GameEngine\.makeMove rejected move of type \w+: no error message$/,
      { makeMove: async () => ({ success: false }) },
    ],
    [
      'UNHANDLED_EXCEPTION',
      /^Exception while applying move of type \w+: planted$/,
      { makeMove: () => Promise.reject(new Error('planted')) },
    ],
  ];

  it.each(cases)('ends the game with %s (%s)', async (id, message, fault) => {
    const result = await play(hostWithFault(fault));

    expect(result).toMatchObject({ turns: 7, completed: false, hitMaxTurns: false });
    expect(result.victoryType).toBeUndefined();
    expect(result.invariantViolations).toHaveLength(1);
    expect(result.invariantViolations[0]).toMatchObject({
      id,
      message: expect.stringMatching(message),
      boardType: 'square8',
      hostMode: 'backend',
      gameId: 'soak-test',
      gameIndex: 3,
      turnIndex: 7,
      seed: 21,
      sBeforeTurn: expect.any(Number),
    });
    expect(result.invariantViolations[0]).not.toHaveProperty('vectorId');
  });

  it('reports a broken stack and a negative ring count together', async () => {
    const result = await play(
      hostWithFault({
        state: (s) => {
          firstStack(s).capHeight = 99;
          s.board.eliminatedRings = { 1: -1 };
        },
      })
    );

    expect(result.invariantViolations.map((v) => v.id)).toEqual([
      'INVALID_CAP_HEIGHT',
      'NEGATIVE_ELIMINATED_RINGS',
    ]);
  });

  it('reports an active game in which the player can do nothing', async () => {
    jest.mocked(sharedEngine.isANMState).mockReturnValueOnce(true);
    const result = await play(startEngine());

    expect(result.turns).toBe(0);
    expect(result.invariantViolations).toHaveLength(1);
    expect(result.invariantViolations[0].id).toBe('ACTIVE_NO_MOVES');
    expect(result.invariantViolations[0]).not.toHaveProperty('sBeforeTurn');
  });

  it('lists the last moves, the refused one included', async () => {
    const result = await play(
      hostWithFault({ makeMove: async () => ({ success: false, error: 'planted' }) })
    );

    expect(result.invariantViolations[0].movesTail).toHaveLength(8);
  });
});

describe('a game that ends while the host is asked for moves', () => {
  it.each<[GameState['gameStatus'], boolean]>([
    ['completed', true],
    ['abandoned', false],
  ])('with status %s counts as completed: %s', async (status, completed) => {
    const result = await play(
      hostWithFault({
        moves: (_moves, host) => {
          host.status = status;
          return [];
        },
      })
    );

    expect(result).toMatchObject({ turns: 7, completed, hitMaxTurns: false });
    expect(result.invariantViolations).toEqual([]);
    expect(result.victoryType).toBeUndefined();
  });
});

describe('a game from a contract vector', () => {
  const bundle = JSON.parse(
    fs.readFileSync(
      path.join(__dirname, '../../fixtures/contract-vectors/v2/forced_elimination.vectors.json'),
      'utf8'
    )
  );
  const vector = bundle.vectors.find(
    (v: { input: { state: { players: unknown[] } } }) => v.input.state.players.length === 2
  );
  const game: SoakGame = {
    ...GAME,
    boardType: vector.input.state.board.type,
    vector: { id: vector.id, family: 'forced_elimination' },
  };

  it('starts from the position of the vector', () => {
    const engine = createBackendHostFromVectorState(game.gameId, vector.input.state, game.seed);
    engines.push(engine);
    const state = engine.getGameState();

    expect(state).toMatchObject({
      currentPlayer: vector.input.state.currentPlayer,
      currentPhase: vector.input.state.currentPhase,
      gameStatus: vector.input.state.gameStatus,
      victoryThreshold: vector.input.state.victoryThreshold,
      rngSeed: 21,
    });
    expect([...state.board.stacks.keys()].sort()).toEqual(
      Object.keys(vector.input.state.board.stacks).sort()
    );
    expect(state.players.map((p) => p.ringsInHand)).toEqual(
      vector.input.state.players.map((p: { ringsInHand: number }) => p.ringsInHand)
    );
  });

  it('names the vector in the result, the violation and the log', async () => {
    const log = jest.fn();
    const result = await playSoakGame(
      hostWithFault({ makeMove: async () => ({ success: false }) }),
      game,
      { maxTurns: 40, onTurn: () => {}, log }
    );
    const named = { vectorId: vector.id, vectorFamily: 'forced_elimination' };

    expect(result).toMatchObject(named);
    expect(result.invariantViolations[0]).toMatchObject(named);
    expect(log.mock.calls[0][0]).toContain(`[${vector.id}] Turn 0: Phase START -> `);
  });

  it('becomes a violation when its position cannot be loaded', () => {
    expect(vectorLoadFailure(game, new Error('planted'))).toMatchObject({
      turns: 0,
      completed: false,
      hitMaxTurns: false,
      vectorId: vector.id,
      invariantViolations: [
        {
          id: 'VECTOR_STATE_LOAD_FAILED',
          message: 'Failed to load vector state: planted',
          vectorId: vector.id,
          vectorFamily: 'forced_elimination',
        },
      ],
    });
  });
});
