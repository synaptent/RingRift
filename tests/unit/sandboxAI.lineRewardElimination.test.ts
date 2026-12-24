import {
  maybeRunAITurnSandbox,
  resetSandboxAIStallCounters,
  type SandboxAIHooks,
} from '../../src/client/sandbox/sandboxAI';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
  posStr,
} from '../utils/fixtures';
import type { BoardState, GameState, Move, RingStack } from '../../src/shared/types/game';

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

function createLineEliminationHooks(state: GameState, applied: Move[]): SandboxAIHooks {
  return {
    getPlayerStacks: jest.fn((playerNum: number, board: BoardState) =>
      Array.from(board.stacks.values()).filter((s) => s.controllingPlayer === playerNum)
    ),
    hasAnyLegalMoveOrCaptureFrom: jest.fn().mockReturnValue(false),
    enumerateLegalRingPlacements: jest.fn().mockReturnValue([]),
    getValidMovesForCurrentPlayer: jest.fn().mockReturnValue([]),
    createHypotheticalBoardWithPlacement: jest.fn((b) => b),
    tryPlaceRings: jest.fn().mockResolvedValue(false),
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
    applyCanonicalMove: jest.fn(async (move: Move) => {
      applied.push(move);
    }),
    hasPendingTerritorySelfElimination: jest.fn().mockReturnValue(false),
    hasPendingLineRewardElimination: jest.fn().mockReturnValue(true),
    canCurrentPlayerSwapSides: jest.fn().mockReturnValue(false),
    applySwapSidesForCurrentPlayer: jest.fn().mockReturnValue(false),
  };
}

describe('sandboxAI line-reward elimination context regression (EXT24-RR-03)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    resetSandboxAIStallCounters();
  });

  it('emits eliminationContext="line" and eliminates exactly 1 ring per RR-CANON-R122, clearing pendingLineRewardElimination', async () => {
    const board = createTestBoard('square8');
    addStack(board, 2, 2, [1, 1, 1]);
    addStack(board, 5, 5, [2, 2]);
    const state = createTestGameState({
      boardType: 'square8',
      board,
      currentPlayer: 1,
      currentPhase: 'line_processing',
      gameStatus: 'active',
      pendingLineRewardElimination: true,
      players: [
        createTestPlayer(1, { type: 'ai', ringsInHand: 10, eliminatedRings: 0 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 10, eliminatedRings: 0 }),
      ],
    });

    const applied: Move[] = [];
    const hooks = createLineEliminationHooks(state, applied);
    await maybeRunAITurnSandbox(hooks, () => 0.5);

    expect(applied).toHaveLength(1);
    const move = applied[0];
    expect(move.type).toBe('eliminate_rings_from_stack');
    expect((move as Move & { eliminationContext?: string }).eliminationContext).toBe('line');
    expect(move.eliminatedRings).toEqual([{ player: 1, count: 1 }]);

    // Applying the emitted move through the canonical orchestrator must remove only 1 ring
    // from the height-3 cap and clear pendingLineRewardElimination.
    const turn = processTurn(state, move);
    const remaining = turn.nextState.board.stacks.get(posStr(2, 2));
    expect(remaining?.stackHeight).toBe(2);
    expect(remaining?.capHeight).toBe(2);
    expect(turn.nextState.players.find((p) => p.playerNumber === 1)?.eliminatedRings).toBe(1);
    expect(turn.nextState.pendingLineRewardElimination).toBe(false);
  });

  it('fallback branch also emits eliminationContext="line" and count=1 when primary candidate list is empty', async () => {
    const board = createTestBoard('square8');
    addStack(board, 2, 2, [1, 1, 1]);
    const state = createTestGameState({
      boardType: 'square8',
      board,
      currentPlayer: 1,
      currentPhase: 'line_processing',
      gameStatus: 'active',
      pendingLineRewardElimination: true,
      players: [
        createTestPlayer(1, { type: 'ai', ringsInHand: 10, eliminatedRings: 0 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 10, eliminatedRings: 0 }),
      ],
    });

    const applied: Move[] = [];
    const hooks = createLineEliminationHooks(state, applied);
    // First getPlayerStacks call returns [] so primary branch leaves decisionCandidates empty,
    // exercising the line_processing fallback branch on the second getPlayerStacks call.
    (hooks.getPlayerStacks as jest.Mock)
      .mockReturnValueOnce([])
      .mockReturnValue(Array.from(board.stacks.values()).filter((s) => s.controllingPlayer === 1));

    await maybeRunAITurnSandbox(hooks, () => 0.5);

    expect(applied).toHaveLength(1);
    const move = applied[0];
    expect(move.type).toBe('eliminate_rings_from_stack');
    expect((move as Move & { eliminationContext?: string }).eliminationContext).toBe('line');
    expect(move.eliminatedRings).toEqual([{ player: 1, count: 1 }]);
  });

  it('goes on with a game loaded while the AI owes a ring for a line', async () => {
    const fetchBefore = global.fetch;
    global.fetch = jest.fn().mockRejectedValue(new Error('offline'));
    try {
      const board = createTestBoard('square8');
      addStack(board, 2, 2, [1, 1, 1]);
      addStack(board, 5, 5, [2, 2]);
      const state = createTestGameState({
        boardType: 'square8',
        board,
        currentPlayer: 1,
        currentPhase: 'line_processing',
        gameStatus: 'active',
        pendingLineRewardElimination: true,
        players: [
          createTestPlayer(1, { type: 'ai', ringsInHand: 10, eliminatedRings: 0 }),
          createTestPlayer(2, { type: 'human', ringsInHand: 10, eliminatedRings: 0 }),
        ],
      });
      const handler = { requestChoice: jest.fn() };
      const engine = new ClientSandboxEngine({
        config: { boardType: 'square8', numPlayers: 2, playerKinds: ['ai', 'human'] },
        interactionHandler: handler,
        traceMode: false,
      });
      engine.initFromSerializedState(serializeGameState(state), ['ai', 'human'], handler);

      await engine.maybeRunAITurn(() => 0.5);

      const after = engine.getGameState();
      expect(after.board.stacks.get(posStr(2, 2))?.rings).toEqual([1, 1]);
      expect(after.players[0].eliminatedRings).toBe(1);
      expect(after.pendingLineRewardElimination).toBeFalsy();
      expect(after.currentPlayer).toBe(2);
    } finally {
      global.fetch = fetchBefore;
    }
  });
});
