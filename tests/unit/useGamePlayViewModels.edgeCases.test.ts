import { renderHook } from '@testing-library/react';
import type { BoardState, GameState, Move } from '../../src/shared/types/game';
import type { GameFacade } from '../../src/client/facades/GameFacade';
import {
  useGamePlayViewModels,
  useInstructionText,
} from '../../src/client/facades/useGamePlayViewModels';

jest.mock('../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({ colorVisionMode: 'normal' }),
}));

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
    players: [
      {
        id: 'p1',
        username: '   ',
        playerNumber: 1,
        type: 'human',
        isReady: true,
        timeRemaining: 300,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
    ],
    currentPhase: 'capture',
    currentPlayer: 2,
    moveHistory: [],
    history: [],
    timeControl: { initialTime: 300, increment: 5, type: 'rapid' },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 18,
    totalRingsEliminated: 0,
    victoryThreshold: 12,
    territoryVictoryThreshold: 33,
    ...overrides,
  } as GameState;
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

describe('useGamePlayViewModels & useInstructionText edge cases', () => {
  it('does not advertise optional capture or skip capture when gameStatus is completed', () => {
    const captureMove = {
      id: 'm1',
      type: 'overtaking_capture',
      from: { x: 0, y: 0 },
      captureTarget: { x: 1, y: 0 },
      to: { x: 2, y: 0 },
      player: 1,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;
    const skipMove = {
      id: 'm2',
      type: 'skip_capture',
      to: { x: 0, y: 0 },
      player: 1,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as Move;

    const facade = makeFacade({
      gameState: makeState({ gameStatus: 'completed', currentPhase: 'capture', currentPlayer: 1 }),
      validMoves: [captureMove, skipMove],
    });

    const { result } = renderHook(() => useGamePlayViewModels(facade));
    expect(result.current.hasOptionalCapture).toBe(false);
    expect(result.current.hasSkipCapture).toBe(false);
    expect(result.current.hudViewModel?.decisionPhase).toBeUndefined();
  });

  it('guards against nullish validMoves without throwing', () => {
    const facade = makeFacade({
      validMoves: undefined as unknown as Move[],
    });
    expect(() => renderHook(() => useGamePlayViewModels(facade))).not.toThrow();
  });

  it('never displays Player undefined or blank usernames in useInstructionText', () => {
    const spectatorFacade = makeFacade({
      isPlayer: false,
      isMyTurn: false,
      gameState: makeState({ currentPlayer: 2 }),
    });
    const { result: spectatorRes } = renderHook(() => useInstructionText(spectatorFacade));
    expect(spectatorRes.current).toBe("Spectating: Player 2's turn");

    const waitingFacade = makeFacade({
      isPlayer: true,
      isMyTurn: false,
      gameState: makeState({ currentPlayer: 1 }),
    });
    const { result: waitingRes } = renderHook(() => useInstructionText(waitingFacade));
    expect(waitingRes.current).toBe('Waiting for Player 1...');
  });
});
