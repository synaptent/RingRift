jest.mock('../../src/shared/engine', () => {
  const actual = jest.requireActual('../../src/shared/engine');
  return {
    ...actual,
    chooseLocalMoveFromCandidates: jest.fn((...args: unknown[]) =>
      actual.chooseLocalMoveFromCandidates(...args)
    ),
  };
});

import * as sharedEngine from '../../src/shared/engine';
import {
  maybeRunAITurnSandbox,
  resetSandboxAIStallCounters,
  type SandboxAIHooks,
} from '../../src/client/sandbox/sandboxAI';
import {
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
  posStr,
} from '../utils/fixtures';
import type { BoardState, Move, RingStack } from '../../src/shared/types/game';

function addStack(board: BoardState, x: number, y: number, rings: number[]): RingStack {
  const controllingPlayer = rings[0];
  let capHeight = 0;
  for (const r of rings) {
    if (r === controllingPlayer) capHeight++;
    else break;
  }
  const stack: RingStack = {
    position: pos(x, y),
    rings,
    stackHeight: rings.length,
    capHeight,
    controllingPlayer,
  };
  board.stacks.set(posStr(x, y), stack);
  return stack;
}

function createHooksForBoard(board: BoardState, options: { ringsInHand: number }): SandboxAIHooks {
  const state = createTestGameState({
    boardType: 'square8',
    board,
    currentPlayer: 1,
    currentPhase: 'ring_placement',
    gameStatus: 'active',
    players: [
      createTestPlayer(1, { type: 'ai', ringsInHand: options.ringsInHand }),
      createTestPlayer(2, { type: 'human', ringsInHand: 10 }),
    ],
  });
  const p1Stacks = Array.from(board.stacks.values()).filter((s) => s.controllingPlayer === 1);
  return {
    getPlayerStacks: jest.fn((playerNum: number) =>
      playerNum === 1
        ? p1Stacks
        : Array.from(board.stacks.values()).filter((s) => s.controllingPlayer === playerNum)
    ),
    hasAnyLegalMoveOrCaptureFrom: jest.fn().mockReturnValue(true),
    enumerateLegalRingPlacements: jest.fn().mockReturnValue([pos(7, 7)]),
    getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
    createHypotheticalBoardWithPlacement: jest.fn((b) => b),
    tryPlaceRings: jest.fn().mockResolvedValue(true),
    enumerateCaptureSegmentsFrom: jest.fn().mockReturnValue([]),
    enumerateSimpleMovementLandings: jest.fn().mockReturnValue([]),
    maybeProcessForcedEliminationForCurrentPlayer: jest.fn().mockReturnValue(false),
    handleMovementClick: jest.fn().mockResolvedValue(undefined),
    appendHistoryEntry: jest.fn(),
    getGameState: jest.fn().mockReturnValue(state),
    setGameState: jest.fn(),
    setLastAIMove: jest.fn(),
    setSelectedStackKey: jest.fn(),
    getMustMoveFromStackKey: jest.fn().mockReturnValue(undefined),
    applyCanonicalMove: jest.fn().mockResolvedValue(undefined),
    hasPendingTerritorySelfElimination: jest.fn().mockReturnValue(false),
    hasPendingLineRewardElimination: jest.fn().mockReturnValue(false),
    canCurrentPlayerSwapSides: jest.fn().mockReturnValue(false),
    applySwapSidesForCurrentPlayer: jest.fn().mockReturnValue(false),
  };
}

describe('sandboxAI ring count at the ring cap', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetSandboxAIStallCounters();
  });

  it('counts own rings by color across mixed/buried stacks under stock cap 18 instead of controlled stack height', async () => {
    // Five [1,1,1] stacks (15), one [1,2,2] (1 own + 2 opponent),
    // and one [2,1] (1 buried own). Controlled height = 18, own rings on board = 17.
    const board = createTestBoard('square8');
    addStack(board, 0, 0, [1, 1, 1]);
    addStack(board, 0, 2, [1, 1, 1]);
    addStack(board, 0, 4, [1, 1, 1]);
    addStack(board, 2, 0, [1, 1, 1]);
    addStack(board, 2, 2, [1, 1, 1]);
    addStack(board, 2, 4, [1, 2, 2]);
    addStack(board, 4, 0, [2, 1]);

    const hooks = createHooksForBoard(board, { ringsInHand: 1 });
    await maybeRunAITurnSandbox(hooks, () => 0.5);

    // Counting stack height gives 18, the cap, so the AI would skip without considering a placement.
    const mockedChoose = sharedEngine.chooseLocalMoveFromCandidates as jest.Mock;
    expect(mockedChoose).toHaveBeenCalledTimes(1);
    const candidates = mockedChoose.mock.calls[0][2] as Move[];
    expect(candidates.some((m) => m.type === 'place_ring' && m.placementCount === 1)).toBe(true);
    expect(candidates.some((m) => m.type === 'skip_placement')).toBe(true);
  });

  it('still takes the skip_placement shortcut when own rings genuinely equal the cap', async () => {
    const board = createTestBoard('square8');
    addStack(board, 0, 0, [1, 1, 1]);
    addStack(board, 0, 2, [1, 1, 1]);
    addStack(board, 0, 4, [1, 1, 1]);
    addStack(board, 2, 0, [1, 1, 1]);
    addStack(board, 2, 2, [1, 1, 1]);
    addStack(board, 2, 4, [1, 1, 1]);

    const hooks = createHooksForBoard(board, { ringsInHand: 1 });
    await maybeRunAITurnSandbox(hooks, () => 0.5);

    const mockedChoose = sharedEngine.chooseLocalMoveFromCandidates as jest.Mock;
    expect(mockedChoose).not.toHaveBeenCalled();
    expect(hooks.createHypotheticalBoardWithPlacement).not.toHaveBeenCalled();
  });
});
