import type { GameState, Move, BoardState } from '../../src/shared/types/game';
import {
  extractChainCapturePath,
  deriveMustMoveFrom,
  canInteract,
  type GameFacade,
} from '../../src/client/facades/GameFacade';

function makeBoard(): BoardState {
  return {
    type: 'square8',
    size: 8,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
  };
}

function makeState(overrides: Partial<GameState> = {}): GameState {
  return {
    id: 'g1',
    boardType: 'square8',
    board: makeBoard(),
    players: [],
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { initialTime: 300, increment: 5, type: 'rapid' },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 0,
    totalRingsEliminated: 0,
    victoryThreshold: 12,
    territoryVictoryThreshold: 33,
    ...overrides,
  } as GameState;
}

function makeMove(overrides: Partial<Move>): Move {
  return {
    id: 'm1',
    type: 'move_stack',
    from: { x: 0, y: 0 },
    to: { x: 1, y: 1 },
    player: 1,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    ...overrides,
  } as Move;
}

function makeFacade(overrides: Partial<GameFacade> = {}): GameFacade {
  return {
    gameState: makeState(),
    validMoves: [],
    victoryState: null,
    gameEndExplanation: null,
    mode: 'backend',
    connectionStatus: 'connected',
    isPlayer: true,
    isMyTurn: true,
    boardType: 'square8',
    currentUserId: 'p1',
    decisionState: {
      pendingChoice: null,
      choiceDeadline: null,
      choiceTimeRemainingMs: null,
    },
    chainCaptureState: null,
    mustMoveFrom: undefined,
    players: [],
    submitMove: jest.fn(),
    respondToChoice: jest.fn(),
    ...overrides,
  };
}

describe('GameFacade edge cases', () => {
  it('stops extractChainCapturePath at the opening overtaking_capture instead of stitching an earlier turn chain', () => {
    const state = makeState({
      currentPhase: 'chain_capture',
      currentPlayer: 1,
      moveHistory: [
        makeMove({
          type: 'overtaking_capture',
          from: { x: 0, y: 0 },
          to: { x: 2, y: 0 },
          player: 1,
        }),
        makeMove({
          type: 'overtaking_capture',
          from: { x: 5, y: 5 },
          to: { x: 5, y: 3 },
          player: 1,
        }),
        makeMove({
          type: 'continue_capture_segment',
          from: { x: 5, y: 3 },
          to: { x: 3, y: 3 },
          player: 1,
        }),
      ],
    });

    expect(extractChainCapturePath(state)).toEqual([
      { x: 5, y: 5 },
      { x: 5, y: 3 },
      { x: 3, y: 3 },
    ]);
  });

  it('derives mustMoveFrom during chain_capture for continue_capture_segment moves and matches 2D/3D hex coords', () => {
    const chainState = makeState({ currentPhase: 'chain_capture', boardType: 'hex8' });
    const chainMoves = [
      makeMove({
        type: 'continue_capture_segment',
        from: { x: 1, y: -1 },
        to: { x: 1, y: 1, z: -2 },
      }),
      makeMove({
        type: 'continue_capture_segment',
        from: { x: 1, y: -1, z: 0 },
        to: { x: -1, y: -1, z: 2 },
      }),
    ];

    expect(deriveMustMoveFrom(chainMoves, chainState)).toEqual({ x: 1, y: -1 });
  });

  it('blocks canInteract when gameStatus is not active or viewer is not a player', () => {
    const completedFacade = makeFacade({
      gameState: makeState({ gameStatus: 'completed' }),
    });
    expect(canInteract(completedFacade)).toBe(false);

    const nonPlayerFacade = makeFacade({
      mode: 'backend',
      isPlayer: false,
    });
    expect(canInteract(nonPlayerFacade)).toBe(false);
  });
});
