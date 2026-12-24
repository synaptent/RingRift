import { renderHook, act } from '@testing-library/react';
import { createTestPlayer } from '../utils/fixtures';
import {
  useBackendBoardHandlers,
  type UseBackendBoardHandlersDeps,
} from '../../src/client/hooks/useBackendBoardHandlers';
import type { BoardState, GameState, Move, MoveType, Position } from '../../src/shared/types/game';

jest.mock('react-hot-toast', () => {
  const toast = jest.fn() as jest.Mock & { success: jest.Mock; error: jest.Mock };
  toast.success = jest.fn();
  toast.error = jest.fn();
  return { toast };
});

jest.mock('../../src/client/hooks/useInvalidMoveFeedback', () => ({
  analyzeInvalidMove: jest.fn(() => 'no_valid_move_here'),
}));

const makeMove = (
  type: MoveType,
  player: number,
  to: Position,
  from?: Position,
  extra?: Partial<Move>
): Move =>
  ({
    id: `m-${type}-${player}-${to.x}-${to.y}-${extra?.placementCount ?? 0}`,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    type,
    player,
    to,
    from,
    ...extra,
  }) as Move;

const makeBoard = (type: BoardState['type'] = 'square8'): BoardState =>
  ({
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: type === 'hex8' ? 5 : 8,
    type,
  }) as BoardState;

const makeState = (overrides: Partial<GameState> = {}): GameState =>
  ({
    id: 'game-1',
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [createTestPlayer(1), createTestPlayer(2)],
    board: makeBoard(overrides.boardType === 'hex8' ? 'hex8' : 'square8'),
    moveHistory: [],
    gameStatus: 'active',
    ...overrides,
  }) as GameState;

const makeDeps = (
  overrides: Partial<UseBackendBoardHandlersDeps> = {}
): UseBackendBoardHandlersDeps => ({
  gameState: makeState(),
  validMoves: [],
  selected: undefined,
  validTargets: [],
  mustMoveFrom: undefined,
  setSelected: jest.fn(),
  setValidTargets: jest.fn(),
  submitMove: jest.fn(),
  submitMoveById: jest.fn(),
  isPlayer: true,
  isConnectionActive: true,
  isMyTurn: true,
  triggerInvalidMove: jest.fn(),
  ...overrides,
});

describe('useBackendBoardHandlers edge cases', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('aborts stale async requestRecoveryChoice resolution after turn change or unmount', async () => {
    const from: Position = { x: 3, y: 2 };
    const to: Position = { x: 3, y: 3 };
    const recoveryMoves = ['0,0', '7,7'].map((key) =>
      makeMove('recovery_slide', 1, to, from, {
        recoveryMode: 'fallback',
        extractionStacks: [key],
      })
    );

    let resolveChoice!: (move: Move | null) => void;
    const requestRecoveryChoice = jest.fn(
      () =>
        new Promise<Move | null>((res) => {
          resolveChoice = res;
        })
    );

    const submitMove = jest.fn();
    const deps = makeDeps({
      gameState: makeState({ currentPhase: 'movement' }),
      selected: from,
      validMoves: recoveryMoves,
      submitMove,
      requestRecoveryChoice,
    });

    const { result, rerender } = renderHook((p) => useBackendBoardHandlers(p), {
      initialProps: deps,
    });

    act(() => {
      result.current.handleCellClick(to, makeBoard());
    });
    expect(requestRecoveryChoice).toHaveBeenCalledTimes(1);

    // Turn advances to opponent before modal resolves
    rerender({
      ...deps,
      isMyTurn: false,
      gameState: makeState({ currentPhase: 'movement', currentPlayer: 2 }),
    });

    await act(async () => {
      resolveChoice(recoveryMoves[1]);
      await Promise.resolve();
    });

    expect(submitMove).not.toHaveBeenCalled();
  });

  it('blocks handleCellDoubleClick when not my turn, game is completed, or move belongs to another player', () => {
    const pos: Position = { x: 2, y: 2 };
    const submitMove = jest.fn();
    const state = makeState({ currentPhase: 'ring_placement' });
    const validMoves = [
      makeMove('place_ring', 1, pos, undefined, { placementCount: 1 }),
      makeMove('place_ring', 1, pos, undefined, { placementCount: 2 }),
    ];

    const { result, rerender } = renderHook((p) => useBackendBoardHandlers(p), {
      initialProps: makeDeps({ gameState: state, validMoves, submitMove, isMyTurn: false }),
    });

    act(() => {
      result.current.handleCellDoubleClick(pos, state.board);
    });
    expect(submitMove).not.toHaveBeenCalled();

    rerender(
      makeDeps({
        gameState: makeState({ currentPhase: 'ring_placement', gameStatus: 'completed' }),
        validMoves,
        submitMove,
        isMyTurn: true,
      })
    );
    act(() => {
      result.current.handleCellDoubleClick(pos, state.board);
    });
    expect(submitMove).not.toHaveBeenCalled();

    rerender(
      makeDeps({
        gameState: state,
        validMoves: [makeMove('place_ring', 2, pos, undefined, { placementCount: 2 })],
        submitMove,
        isMyTurn: true,
      })
    );
    act(() => {
      result.current.handleCellDoubleClick(pos, state.board);
    });
    expect(submitMove).not.toHaveBeenCalled();
  });

  it('ignores stale or duplicate confirmPendingRingPlacement callbacks after retirement', () => {
    const pos: Position = { x: 3, y: 4 };
    const state = makeState({ currentPhase: 'ring_placement' });
    const validMoves = [1, 2].map((placementCount) =>
      makeMove('place_ring', 1, pos, undefined, { placementCount })
    );
    const submitMove = jest.fn();
    const deps = makeDeps({ gameState: state, validMoves, submitMove });

    const { result, rerender } = renderHook((p) => useBackendBoardHandlers(p), {
      initialProps: deps,
    });

    act(() => {
      result.current.handleCellClick(pos, state.board);
    });
    const staleConfirm = result.current.confirmPendingRingPlacement;

    // Retire via turn change, then invoke stale captured confirm callback
    rerender({ ...deps, isMyTurn: false });
    act(() => {
      staleConfirm();
    });
    expect(submitMove).not.toHaveBeenCalled();
  });

  it('deduplicates place_ring targets in clearPendingRingPlacement and clears outside ring_placement', () => {
    const setValidTargets = jest.fn();
    const pos: Position = { x: 1, y: 1 };
    const validMoves = [1, 2, 3].map((placementCount) =>
      makeMove('place_ring', 1, pos, undefined, { placementCount })
    );
    const deps = makeDeps({
      gameState: makeState({ currentPhase: 'ring_placement' }),
      validMoves,
      setValidTargets,
    });

    const { result, rerender } = renderHook((p) => useBackendBoardHandlers(p), {
      initialProps: deps,
    });

    act(() => {
      result.current.clearPendingRingPlacement();
    });
    expect(setValidTargets).toHaveBeenLastCalledWith([pos]);

    rerender({ ...deps, gameState: makeState({ currentPhase: 'movement' }) });
    act(() => {
      result.current.clearPendingRingPlacement();
    });
    expect(setValidTargets).toHaveBeenLastCalledWith([]);
  });

  it('prefers selected stack origin when multiple stacks can capture to the same landing square', () => {
    const submitMove = jest.fn();
    const landing: Position = { x: 4, y: 4 };
    const fromA: Position = { x: 2, y: 4 };
    const fromB: Position = { x: 4, y: 2 };
    const moveA = makeMove('overtaking_capture', 1, landing, fromA, {
      captureTarget: { x: 3, y: 4 },
    });
    const moveB = makeMove('overtaking_capture', 1, landing, fromB, {
      captureTarget: { x: 4, y: 3 },
    });

    const deps = makeDeps({
      gameState: makeState({ currentPhase: 'capture' }),
      validMoves: [moveA, moveB],
      selected: fromB,
      submitMove,
    });

    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    act(() => {
      result.current.handleCellClick(landing, makeBoard());
    });

    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'overtaking_capture',
        from: fromB,
        to: landing,
        captureTarget: { x: 4, y: 3 },
      })
    );
  });

  it('matches mixed 2D/3D hex capture origins in auto-select and skips auto-select for spectators', () => {
    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const captureMoves = [
      makeMove('continue_capture_segment', 1, { x: 1, y: 1, z: -2 }, { x: 1, y: -1 }),
      makeMove('continue_capture_segment', 1, { x: -1, y: -1, z: 2 }, { x: 1, y: -1, z: 0 }),
    ];

    renderHook(() =>
      useBackendBoardHandlers(
        makeDeps({
          gameState: makeState({ boardType: 'hex8', currentPhase: 'chain_capture' }),
          validMoves: captureMoves,
          setSelected,
          setValidTargets,
        })
      )
    );
    expect(setValidTargets).toHaveBeenCalledWith([
      { x: 1, y: 1, z: -2 },
      { x: -1, y: -1, z: 2 },
    ]);

    setSelected.mockClear();
    setValidTargets.mockClear();

    renderHook(() =>
      useBackendBoardHandlers(
        makeDeps({
          gameState: makeState({ boardType: 'hex8', currentPhase: 'chain_capture' }),
          validMoves: captureMoves,
          isPlayer: false,
          isMyTurn: false,
          setSelected,
          setValidTargets,
        })
      )
    );
    expect(setSelected).not.toHaveBeenCalled();
    expect(setValidTargets).not.toHaveBeenCalled();
  });
});
