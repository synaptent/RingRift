/**
 * Unit tests for useBackendBoardHandlers hook
 *
 * Tests cover:
 * - Cell click handling across different phases
 * - Double-click for 2-ring placement
 * - Context menu for ring placement count
 * - Ring placement prompt state management
 * - Spectator and connection restrictions
 *
 * @jest-environment jsdom
 */

import { addStack, createTestGameState, createTestPlayer } from '../utils/fixtures';
import { renderHook, act } from '@testing-library/react';
import { useBackendBoardHandlers } from '../../src/client/hooks/useBackendBoardHandlers';
import type { UseBackendBoardHandlersDeps } from '../../src/client/hooks/useBackendBoardHandlers';
import type { GameState, Move, Position, BoardState, MoveType } from '../../src/shared/types/game';

// Mock react-hot-toast
jest.mock('react-hot-toast', () => {
  const toast = jest.fn() as jest.Mock & {
    success: jest.Mock;
    error: jest.Mock;
  };
  toast.success = jest.fn();
  toast.error = jest.fn();
  return { toast };
});

import { toast as mockToast } from 'react-hot-toast';

// Mock useInvalidMoveFeedback
jest.mock('../../src/client/hooks/useInvalidMoveFeedback', () => ({
  analyzeInvalidMove: jest.fn(() => 'no_valid_move_here'),
}));

// Helper to create minimal valid Move objects
const createMove = (
  type: MoveType,
  player: number,
  to: Position,
  from?: Position,
  extra?: Partial<Move>
): Move =>
  ({
    id: `move-${Math.random().toString(36).substring(7)}`,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    type,
    player,
    to,
    from,
    ...extra,
  }) as Move;

// Helper to create minimal game state
const createGameState = (overrides: Partial<GameState> = {}): GameState =>
  ({
    id: 'test-game',
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [createTestPlayer(1), createTestPlayer(2)],
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8' as const,
    },
    moveHistory: [],
    gameStatus: 'active' as const,
    ...overrides,
  }) as GameState;

// Helper to create minimal board state
const createBoardState = (stackPositions: Position[] = []): BoardState => {
  const stacks = new Map();
  stackPositions.forEach((pos) => {
    stacks.set(`${pos.x},${pos.y}`, {
      position: pos,
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 1,
    });
  });

  return {
    stacks,
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8' as const,
  } as BoardState;
};

// Helper to create default deps
const createDeps = (
  overrides: Partial<UseBackendBoardHandlersDeps> = {}
): UseBackendBoardHandlersDeps => ({
  gameState: createGameState(),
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

describe('useBackendBoardHandlers', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('Initial state', () => {
    it('should initialize with null ring placement prompt', () => {
      const deps = createDeps();
      const { result } = renderHook(() => useBackendBoardHandlers(deps));

      expect(result.current.ringPlacementCountPrompt).toBeNull();
    });

    it('should provide all expected handlers', () => {
      const deps = createDeps();
      const { result } = renderHook(() => useBackendBoardHandlers(deps));

      expect(result.current.handleCellClick).toBeInstanceOf(Function);
      expect(result.current.handleCellDoubleClick).toBeInstanceOf(Function);
      expect(result.current.handleCellContextMenu).toBeInstanceOf(Function);
      expect(result.current.handleConfirmRingPlacementCount).toBeInstanceOf(Function);
      expect(result.current.closeRingPlacementPrompt).toBeInstanceOf(Function);
    });
  });

  describe('Spectator restrictions', () => {
    it('should show error toast when spectator clicks', () => {
      const deps = createDeps({ isPlayer: false });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(mockToast.error).toHaveBeenCalledWith(
        'Spectators cannot submit moves',
        expect.any(Object)
      );
    });

    it('should not submit move when spectator clicks', () => {
      const submitMove = jest.fn();
      const deps = createDeps({ isPlayer: false, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).not.toHaveBeenCalled();
    });
  });

  describe('Connection restrictions', () => {
    it('should show error toast when disconnected', () => {
      const deps = createDeps({ isConnectionActive: false });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(mockToast.error).toHaveBeenCalledWith(
        'Moves paused while disconnected',
        expect.any(Object)
      );
    });
  });

  describe.each(['hex8', 'hexagonal'] as const)('offered hex placement on %s', (boardType) => {
    const cell = { x: -1, y: 0, z: 1 };
    const axial = { x: -1, y: 0 };
    const offer = (to: Position, ...counts: number[]) =>
      counts.map((placementCount) =>
        createMove('place_ring', 1, to, undefined, { placementCount })
      );
    const open = (validMoves: Move[]) => {
      const gameState = createTestGameState({
        boardType,
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        numPlayers: 2,
      });
      const deps = createDeps({ gameState, validMoves });
      const { result, rerender } = renderHook(useBackendBoardHandlers, { initialProps: deps });
      return {
        result,
        board: gameState.board,
        send: deps.submitMove,
        targets: deps.setValidTargets,
        refresh: (moves: Move[]) => rerender({ ...deps, validMoves: moves }),
      };
    };
    it.each(['tap', 'double', 'dialog'] as const)('submits the server cell by %s', (gesture) => {
      const { result, board, send } = open(
        gesture === 'tap' ? offer(axial, 2) : offer(axial, 3, 2, 1)
      );
      act(() => {
        if (gesture === 'tap') result.current.handleCellClick(cell, board);
        if (gesture === 'double') result.current.handleCellDoubleClick(cell, board);
        if (gesture === 'dialog') result.current.handleCellContextMenu(cell, board);
      });
      if (gesture === 'dialog') {
        expect(result.current.ringPlacementCountPrompt?.maxCount).toBe(3);
        act(() => result.current.handleConfirmRingPlacementCount(2));
      }
      expect(send).toHaveBeenCalledTimes(1);
      expect(send).toHaveBeenCalledWith(
        expect.objectContaining({ type: 'place_ring', to: axial, placementCount: 2 })
      );
    });
    it('preserves a held press across equivalent cells but invalidates a withdrawn count', () => {
      const { result, refresh } = open(offer(axial, 2, 1));
      const key = () => result.current.placementTouchKey(cell);
      const original = key();
      expect(original).not.toBeNull();
      refresh([...offer(cell, 1), ...offer(axial, 2, 2)]);
      expect(key()).toBe(original);
      refresh(offer(cell, 1));
      expect(key()).not.toBe(original);
    });
    it.each(['preview', 'dialog'] as const)('retains the %s and uses the reissued cell', (mode) => {
      const { result, board, send, refresh } = open(offer(cell, 1, 2, 3));
      const tap = () => act(() => result.current.handleCellClick(cell, board));
      if (mode === 'preview') {
        tap();
        tap();
      } else act(() => result.current.handleCellContextMenu(cell, board));
      refresh(offer(axial, 3, 1, 2));
      expect(send).not.toHaveBeenCalled();
      if (mode === 'preview') {
        expect(result.current.pendingRingPlacement?.currentCount).toBe(2);
        act(() => result.current.confirmPendingRingPlacement());
      } else {
        expect(result.current.ringPlacementCountPrompt?.maxCount).toBe(3);
        act(() => result.current.handleConfirmRingPlacementCount(2));
      }
      expect(send).toHaveBeenCalledTimes(1);
      expect(send).toHaveBeenCalledWith(expect.objectContaining({ to: axial, placementCount: 2 }));
    });
    it('drops the old intent if a count disappeared on refresh', () => {
      const { result, board, send, refresh } = open(offer(cell, 1, 2));
      act(() => result.current.handleCellClick(cell, board));
      act(() => result.current.handleCellClick(cell, board));
      const old = result.current.confirmPendingRingPlacement;
      refresh([...offer(axial, 1), ...offer({ x: -1, y: 1 }, 2)]);
      act(() => old());
      expect(result.current.pendingRingPlacement).toBeNull();
      expect(send).not.toHaveBeenCalled();
    });
    it('restores distinct available cells on cancellation', () => {
      const { result, targets } = open([
        ...offer(axial, 1, 2),
        ...offer(cell, 3),
        createMove('place_ring', 2, { x: 1, y: 1 }),
      ]);
      act(() => result.current.clearPendingRingPlacement());
      expect(targets).toHaveBeenLastCalledWith([cell]);
    });
  });

  describe('queued movement ownership', () => {
    it.each([
      ['hex8', 'place_ring', 'axial action'],
      ['hexagonal', 'place_ring', 'axial action'],
      ['hex8', 'place_ring', 'axial placement'],
      ['hex8', 'skip_placement', 'axial action'],
      ['hexagonal', 'no_placement_action', 'axial action'],
      ['hex8', 'place_ring', 'different count'],
      ['hex8', 'place_ring', 'different board'],
    ] as const)(
      'completes a queued hex landing only for its %s %s (%s)',
      (boardType, type, scenario) => {
        const gameState = createTestGameState({
          boardType,
          currentPlayer: 1,
          currentPhase: 'ring_placement',
          numPlayers: 2,
        });
        const { board } = gameState;
        const from = { x: -1, y: 0, z: 1 };
        const to = { x: 2, y: 0, z: -2 };
        const placing = type === 'place_ring';
        if (!placing) addStack(board, from, 1, 1);
        const deps = createDeps({
          gameState,
          selected: placing ? undefined : from,
          validMoves: placing
            ? [1, 2].map((placementCount) =>
                createMove(type, 1, from, undefined, { placementCount })
              )
            : [createMove(type, 1, from)],
        });
        const view = renderHook(useBackendBoardHandlers, { initialProps: deps });
        if (placing) act(() => view.result.current.handleCellClick(from, board));
        act(() => view.result.current.handleCellClick(to, board));
        expect(deps.submitMove).toHaveBeenCalledTimes(1);
        expect(deps.submitMove).toHaveBeenCalledWith(
          expect.objectContaining({ type }),
          expect.any(Function)
        );

        const recorded = createMove(
          type,
          1,
          scenario === 'axial placement' ? { x: -1, y: 0 } : from,
          undefined,
          { placementCount: scenario === 'different count' ? 2 : 1 }
        );
        const nextBoard = scenario === 'different board' ? 'hexagonal' : boardType;
        const next = createTestGameState({
          boardType: nextBoard,
          currentPlayer: 1,
          currentPhase: 'movement',
          numPlayers: 2,
        });
        addStack(next.board, from, 1, 1);
        const follow = {
          ...deps,
          gameState: { ...next, id: gameState.id, moveHistory: [recorded] },
        };
        view.rerender({ ...follow, validMoves: null });
        expect(deps.submitMove).toHaveBeenCalledTimes(1);
        const axial = scenario === 'axial action';
        const landing = createMove(
          'move_stack',
          1,
          axial ? { x: 2, y: 0 } : to,
          axial ? { x: -1, y: 0 } : from
        );
        view.rerender({ ...follow, validMoves: [landing] });
        view.rerender({ ...follow, validMoves: [landing] });
        if (scenario === 'different count' || scenario === 'different board') {
          expect(deps.submitMove).toHaveBeenCalledTimes(1);
          return;
        }
        expect(deps.submitMove).toHaveBeenCalledTimes(2);
        expect(deps.submitMove).toHaveBeenLastCalledWith(
          expect.objectContaining({ type: 'move_stack', from: landing.from, to: landing.to })
        );
      }
    );

    it.each([
      ['place_ring', 'place_ring', 1, true],
      ['place_ring', 'place_ring', 2, false],
      ['skip_placement', 'place_ring', 1, false],
      ['skip_placement', 'no_placement_action', 1, false],
      ['no_placement_action', 'skip_placement', 1, false],
      ['no_placement_action', 'no_placement_action', 1, true],
      ['skip_placement', 'skip_placement', 1, true],
    ] as const)(
      'queues %s, receives %s (count %i), should complete the landing: %s',
      (requested, accepted, count, complete) => {
        const from = { x: 2, y: 2 };
        const to = { x: 4, y: 2 };
        const placing = requested === 'place_ring';
        const board = createBoardState(placing ? [] : [from]);
        const deps = createDeps({
          gameState: createGameState({ board, currentPhase: 'ring_placement' }),
          selected: placing ? undefined : from,
          validMoves: placing
            ? [1, 2].map((placementCount) =>
                createMove(requested, 1, from, undefined, { placementCount })
              )
            : [createMove(requested, 1, from)],
        });
        const view = renderHook(useBackendBoardHandlers, { initialProps: deps });
        if (placing) act(() => view.result.current.handleCellClick(from, board));
        act(() => view.result.current.handleCellClick(to, board));
        expect(deps.submitMove).toHaveBeenCalledTimes(1);
        expect(deps.submitMove).toHaveBeenCalledWith(
          expect.objectContaining({ type: requested }),
          expect.any(Function)
        );

        // Another tab may have won the race. The same landing can still be legal.
        const recorded =
          accepted === 'place_ring'
            ? createMove(accepted, 1, from, undefined, { placementCount: count })
            : createMove(accepted, 1, { x: 0, y: 0 });
        const next = createGameState({ board: createBoardState([from]), moveHistory: [recorded] });
        const landing = createMove('move_stack', 1, to, from);
        view.rerender({ ...deps, gameState: next, validMoves: [landing] });
        view.rerender({ ...deps, gameState: next, validMoves: [landing] });
        expect(deps.submitMove).toHaveBeenCalledTimes(complete ? 2 : 1);
        if (!complete) {
          // The player can still deliberately choose that landing on the new board.
          view.rerender({ ...deps, selected: from, gameState: next, validMoves: [landing] });
          act(() => view.result.current.handleCellClick(to, next.board));
          expect(deps.submitMove).toHaveBeenCalledTimes(2);
        }
        expect(deps.submitMove).toHaveBeenLastCalledWith(
          expect.objectContaining({ type: 'move_stack', from, to })
        );
      }
    );

    it.each(['skip_placement', 'place_ring'] as const)(
      'limits a %s shortcut to its immediate follow-up',
      (type) => {
        for (const scenario of [
          'next',
          'different game',
          'later turn',
          'disconnected',
          'spectator',
          'other turn',
        ]) {
          const from = { x: 2, y: 2 };
          const to = { x: 4, y: 2 };
          const skip = type === 'skip_placement';
          const board = createBoardState(skip ? [from] : []);
          const gameState = createGameState({ board, currentPhase: 'ring_placement' });
          const initial = createMove(type, 1, from, undefined, { placementCount: 1 });
          const deps = createDeps({
            gameState,
            selected: skip ? from : undefined,
            validMoves: skip
              ? [initial]
              : [initial, createMove(type, 1, from, undefined, { placementCount: 2 })],
          });
          const view = renderHook(useBackendBoardHandlers, { initialProps: deps });
          if (!skip) act(() => view.result.current.handleCellClick(from, board));
          act(() => view.result.current.handleCellClick(to, board));
          expect(deps.submitMove).toHaveBeenCalledWith(
            expect.objectContaining({ type }),
            expect.any(Function)
          );
          const landing = createMove('move_stack', 1, to, from);
          view.rerender({
            ...deps,
            isPlayer: scenario !== 'spectator',
            isMyTurn: scenario !== 'other turn',
            isConnectionActive: scenario !== 'disconnected',
            gameState: createGameState({
              id: scenario === 'different game' ? 'different' : gameState.id,
              moveHistory: scenario === 'later turn' ? [initial, landing, initial] : [initial],
            }),
            validMoves: [landing],
          });
          expect(deps.submitMove).toHaveBeenCalledTimes(scenario === 'next' ? 2 : 1);
          view.unmount();
        }
      }
    );
  });

  describe('Ring placement phase handling', () => {
    it('should submit place_ring move immediately when only 1 ring can be placed', () => {
      // When ringsInHand is 1, maxCount is 1, so immediate submission is triggered
      const submitMove = jest.fn();
      const gameState = createGameState({
        currentPhase: 'ring_placement',
        players: [
          createTestPlayer(1, { ringsInHand: 1, eliminatedRings: 17 }),
          createTestPlayer(2),
        ],
      });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
      ];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState(); // No stacks

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          to: { x: 3, y: 4 },
        })
      );
    });

    it('should enter pending state on empty cell click when multiple rings can be placed', () => {
      // When ringsInHand > 1, clicks enter pending state for click-to-accumulate
      const submitMove = jest.fn();
      const setSelected = jest.fn();
      const setValidTargets = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [1, 2, 3].map((placementCount) =>
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount })
      );
      const deps = createDeps({ gameState, validMoves, submitMove, setSelected, setValidTargets });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState(); // No stacks

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      // Should NOT submit immediately - enters pending state instead
      expect(submitMove).not.toHaveBeenCalled();
      // Should have pending ring placement state
      expect(result.current.pendingRingPlacement).toBeDefined();
      expect(result.current.pendingRingPlacement?.position).toEqual({ x: 3, y: 4 });
      expect(result.current.pendingRingPlacement?.currentCount).toBe(1);
      expect(result.current.pendingRingPlacement?.maxCount).toBe(3);
    });

    it('submits a unique legal count immediately without opening a choice', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const to = { x: 3, y: 4 };
      const validMoves = [createMove('place_ring', 1, to, undefined, { placementCount: 1 })];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      act(() => result.current.handleCellClick(to, createBoardState()));
      expect(result.current.pendingRingPlacement).toBeNull();
      expect(submitMove).toHaveBeenCalledTimes(1);
      expect(submitMove).toHaveBeenCalledWith(expect.objectContaining({ to, placementCount: 1 }));
    });

    it('should confirm a pending one-ring placement when the same cell is double-clicked', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 2 }),
      ];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });
      expect(result.current.pendingRingPlacement?.currentCount).toBe(1);

      act(() => {
        result.current.handleCellDoubleClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          to: { x: 3, y: 4 },
          placementCount: 1,
        })
      );
      expect(result.current.pendingRingPlacement).toBeNull();
    });

    it('should trigger invalid move feedback when no valid moves at position', () => {
      const triggerInvalidMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 0, y: 0 }, undefined, { placementCount: 1 }),
      ];
      const deps = createDeps({ gameState, validMoves, triggerInvalidMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(triggerInvalidMove).toHaveBeenCalledWith({ x: 3, y: 4 }, expect.any(String));
    });

    it('should select stack when clicking on existing stack in placement phase', () => {
      const setSelected = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [createMove('place_ring', 1, { x: 0, y: 0 })];
      const deps = createDeps({ gameState, validMoves, setSelected });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState([{ x: 3, y: 4 }]);

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(setSelected).toHaveBeenCalledWith({ x: 3, y: 4 });
    });
  });

  describe('Movement/Capture phase handling', () => {
    it('should select cell with valid moves when no prior selection', () => {
      const setSelected = jest.fn();
      const setValidTargets = jest.fn();
      const origin: Position = { x: 3, y: 3 };
      const gameState = createGameState({ currentPhase: 'movement' });
      const validMoves = [
        createMove('move_stack', 1, { x: 3, y: 4 }, origin),
        createMove('move_stack', 1, { x: 3, y: 5 }, origin),
      ];
      const deps = createDeps({ gameState, validMoves, setSelected, setValidTargets });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState([origin]);

      act(() => {
        result.current.handleCellClick(origin, board);
      });

      expect(setSelected).toHaveBeenCalledWith(origin);
      expect(setValidTargets).toHaveBeenCalledWith([
        { x: 3, y: 4 },
        { x: 3, y: 5 },
      ]);
    });

    it('should submit move when clicking valid target with selection', () => {
      const submitMove = jest.fn();
      const origin: Position = { x: 3, y: 3 };
      const target: Position = { x: 3, y: 4 };
      const gameState = createGameState({ currentPhase: 'movement' });
      const validMoves = [createMove('move_stack', 1, target, origin)];
      const deps = createDeps({
        gameState,
        validMoves,
        selected: origin,
        submitMove,
      });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState([origin]);

      act(() => {
        result.current.handleCellClick(target, board);
      });

      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'move_stack',
          from: origin,
          to: target,
        })
      );
    });

    it('should clear selection when clicking same cell', () => {
      const setSelected = jest.fn();
      const setValidTargets = jest.fn();
      const origin: Position = { x: 3, y: 3 };
      const gameState = createGameState({ currentPhase: 'movement' });
      const deps = createDeps({
        gameState,
        validMoves: [],
        selected: origin,
        setSelected,
        setValidTargets,
      });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState([origin]);

      act(() => {
        result.current.handleCellClick(origin, board);
      });

      expect(setSelected).toHaveBeenCalledWith(undefined);
      expect(setValidTargets).toHaveBeenCalledWith([]);
    });
  });

  it('prefers the selected axial origin when two jumps reach the same hex landing', () => {
    const gameState = createTestGameState({
      boardType: 'hex8',
      currentPhase: 'capture',
      currentPlayer: 1,
    });
    const selected = { x: 2, y: -3, z: 1 };
    const landing = { x: 2, y: 0, z: -2 };
    const from = { x: 2, y: -3 };
    const captureTarget = { x: 2, y: -1 };
    const deps = createDeps({
      gameState,
      selected,
      validMoves: [
        createMove(
          'overtaking_capture',
          1,
          landing,
          { x: -1, y: 0, z: 1 },
          { captureTarget: { x: 1, y: 0, z: -1 } }
        ),
        createMove('overtaking_capture', 1, landing, from, { captureTarget }),
      ],
    });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    act(() => result.current.handleCellClick(landing, gameState.board));
    expect(deps.submitMove).toHaveBeenCalledWith({
      type: 'overtaking_capture',
      from,
      captureTarget,
      to: landing,
    });
  });

  it('combines mixed 2D/3D hex capture offers at a nonzero third coordinate', () => {
    const gameState = createTestGameState({
      boardType: 'hex8',
      currentPhase: 'chain_capture',
      currentPlayer: 1,
    });
    const from = { x: -1, y: 0, z: 1 };
    const axial = { x: -1, y: 0 };
    const to = { x: 2, y: 0, z: -2 };
    const deps = createDeps({
      gameState,
      validMoves: [
        createMove('continue_capture_segment', 1, { x: 2, y: 0 }, axial),
        createMove('continue_capture_segment', 1, to, from),
        createMove('continue_capture_segment', 1, { x: 3, y: 0 }, from),
        createMove('continue_capture_segment', 1, { x: 4, y: 0 }, { x: -1, y: 0, z: 3 }),
      ],
    });
    renderHook(() => useBackendBoardHandlers(deps));
    expect(deps.setSelected).toHaveBeenCalledWith(from);
    expect(deps.setValidTargets).toHaveBeenCalledWith([to, { x: 3, y: 0, z: -3 }]);
  });

  it('keeps overlapping line segments distinct on Hex8 and accepts a unique end', () => {
    const positions = Array.from({ length: 5 }, (_, i) => ({ x: i - 2, y: 0, z: 2 - i }));
    const gameState = createGameState({ boardType: 'hex8', currentPhase: 'line_processing' });
    gameState.board.type = 'hex8';
    const respond = jest.fn();
    const choice = {
      type: 'line_reward_option',
      id: 'line',
      gameId: gameState.id,
      playerNumber: 1,
      prompt: 'Choose a segment',
      options: ['option_2_min_collapse_no_elimination', 'option_2_min_collapse_no_elimination'],
      segments: [
        { optionId: 'left', positions: positions.slice(0, 4), isCollapseAll: false },
        { optionId: 'right', positions: positions.slice(1), isCollapseAll: false },
      ],
    } satisfies NonNullable<UseBackendBoardHandlersDeps['pendingChoice']>;
    const deps = createDeps({ gameState, pendingChoice: choice, onRespondToChoice: respond });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    const click = (pos: Position) =>
      act(() => result.current.handleCellClick(pos, gameState.board));
    click(positions[2]);
    expect(respond).not.toHaveBeenCalled();
    expect(mockToast).toHaveBeenCalledWith(expect.stringMatching(/buttons/i), expect.any(Object));
    click(positions[4]);
    expect(respond).toHaveBeenCalledTimes(1);
    expect(respond).toHaveBeenCalledWith(choice, 'right');
  });

  it.each([true, false])(
    'blocks unrelated eliminations during a pending line choice (segments %s)',
    (segments) => {
      const to = { x: 0, y: 0 };
      const gameState = createGameState({
        currentPhase: 'line_processing',
        board: createBoardState([to]),
      });
      const deps = createDeps({
        gameState,
        validMoves: [createMove('eliminate_rings_from_stack', 1, to)],
        pendingChoice: {
          id: 'reward',
          gameId: gameState.id,
          playerNumber: 1,
          prompt: 'Choose',
          type: 'line_reward_option',
          options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
          ...(segments
            ? {
                segments: [{ optionId: 'free', positions: [{ x: 3, y: 3 }], isCollapseAll: false }],
              }
            : {}),
        },
        onRespondToChoice: jest.fn(),
      });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      act(() => result.current.handleCellClick(to, gameState.board));
      expect(deps.onRespondToChoice).not.toHaveBeenCalled();
      expect(deps.submitMove).not.toHaveBeenCalled();
      expect(deps.submitMoveById).not.toHaveBeenCalled();
    }
  );

  describe('territory dialog ownership', () => {
    const cell = { x: 2, y: 2 };
    const other = { x: 5, y: 5 };
    function setupDialog(mapOnly = false) {
      const board = createBoardState();
      const gameState = createGameState({ currentPhase: 'territory_processing', board });
      const options = ['left', 'right', 'away'].map((regionId, i) => {
        const position = i === 2 ? other : cell;
        board.territories.set(regionId, {
          spaces: [position],
          controllingPlayer: 1,
          isDisconnected: true,
        });
        return {
          regionId,
          size: 1,
          moveId: regionId,
          representativePosition: position,
          ...(!mapOnly && { spaces: [position] }),
        };
      });
      const choice = {
        id: 'choice',
        gameId: gameState.id,
        playerNumber: 1,
        type: 'region_order' as const,
        prompt: 'Choose',
        options,
      };
      const respond = jest.fn();
      const deps = createDeps({ gameState, pendingChoice: choice, onRespondToChoice: respond });
      const view = renderHook(useBackendBoardHandlers, { initialProps: deps });
      const click = (where = cell) => act(() => view.result.current.handleCellClick(where, board));
      return { ...view, click, respond, deps, choice, options };
    }

    it.each(['square8', 'hex8'] as const)(
      'never interprets an unrelated cell as skip on %s',
      (boardType) => {
        const origin = boardType === 'square8' ? { x: 0, y: 0 } : { x: 0, y: 0, z: 0 };
        const target = boardType === 'square8' ? cell : { x: 2, y: 0, z: -2 };
        const board = createBoardState();
        board.type = boardType;
        const gameState = createGameState({
          currentPhase: 'territory_processing',
          board,
          boardType,
        });
        const skip = {
          regionId: 'skip',
          size: 0,
          moveId: 'decline',
          representativePosition: { x: 0, y: 0 },
        };
        const claim = {
          regionId: 'area',
          size: 1,
          moveId: 'take',
          representativePosition: target,
          spaces: [target],
        };
        const choice = {
          id: 'choose',
          gameId: gameState.id,
          playerNumber: 1,
          type: 'region_order' as const,
          prompt: 'Claim?',
          options: [skip, claim],
        };
        const respond = jest.fn();
        const deps = createDeps({
          gameState,
          pendingChoice: choice,
          onRespondToChoice: respond,
          validMoves: [createMove('eliminate_rings_from_stack', 1, origin)],
        });
        const { result } = renderHook(() => useBackendBoardHandlers(deps));
        act(() => result.current.handleCellClick(origin, board));
        expect(respond).not.toHaveBeenCalled();
        expect(deps.submitMoveById).not.toHaveBeenCalled();
        expect(deps.submitMove).not.toHaveBeenCalled();
        act(() => result.current.handleCellClick(target, board));
        expect(respond.mock.calls).toEqual([[choice, claim]]);
      }
    );

    it('answers a region offered to this player during another turn', () => {
      const h = setupDialog();
      h.rerender({ ...h.deps, isMyTurn: false });
      h.click(other);
      expect(h.respond).toHaveBeenCalledWith(h.choice, h.options[2]);
      expect(h.deps.triggerInvalidMove).not.toHaveBeenCalled();
    });

    it('still claims the origin when it belongs to a real area sharing the skip placeholder', () => {
      const h = setupDialog();
      const origin = { x: 0, y: 0 };
      const claim = { ...h.options[2], representativePosition: origin, spaces: [origin] };
      const skip = { ...claim, regionId: 'skip', moveId: 'decline', size: 0, spaces: [] };
      const choice = { ...h.choice, options: [skip, claim] };
      h.rerender({ ...h.deps, pendingChoice: choice });
      h.click(origin);
      expect(h.respond.mock.calls).toEqual([[choice, claim]]);
    });

    it('uses current region geometry even if the previous area reused its ID', () => {
      const h = setupDialog();
      const stale = { x: 0, y: 1 };
      const old = h.deps.gameState?.board.territories.get('away');
      if (!old) throw new Error('Missing prior region');
      old.spaces.push(stale);
      h.click(stale);
      expect(h.respond).not.toHaveBeenCalled();
      h.click(other);
      expect(h.respond.mock.calls).toEqual([[h.choice, h.options[2]]]);
    });

    it('asks about both painted regions when only one includes explicit spaces', () => {
      const h = setupDialog();
      const right = { ...h.options[1], spaces: [] };
      const replacement = { ...h.choice, options: [h.options[0], right] };
      h.rerender({ ...h.deps, pendingChoice: replacement });
      h.click();
      expect(h.respond).not.toHaveBeenCalled();
      expect(h.result.current.territoryRegionPrompt?.options).toEqual(replacement.options);
    });

    it.each([false, true])(
      'retires a replaced prompt and ignores delayed clicks (map only %s)',
      (mapOnly) => {
        const h = setupDialog(mapOnly);
        h.click();
        const old = h.result.current;
        expect(old.territoryRegionPrompt?.options).toHaveLength(2);
        const replacement = {
          ...h.choice,
          id: 'next',
          options: h.options.map((o) => ({ ...o, moveId: 'new-' + o.moveId })),
        };
        h.rerender({ ...h.deps, pendingChoice: replacement });
        expect(h.result.current.territoryRegionPrompt).toBeNull();
        h.click();
        act(() => old.handleConfirmTerritoryRegion(h.options[0]));
        expect(h.respond).not.toHaveBeenCalled();
        expect(h.result.current.territoryRegionPrompt?.options[0]).toBe(replacement.options[0]);
        act(() => h.result.current.handleConfirmTerritoryRegion(replacement.options[1]));
        expect(h.respond).toHaveBeenCalledWith(replacement, replacement.options[1]);
      }
    );

    it.each(['cancel', 'reissue', 'leave', 'disconnect'])('retires choices on %s', (event) => {
      const h = setupDialog();
      h.click();
      const confirm = h.result.current.handleConfirmTerritoryRegion;
      h.rerender({
        ...h.deps,
        ...(event === 'cancel' && { pendingChoice: null }),
        ...(event === 'reissue' && { pendingChoice: { ...h.choice } }),
        ...(event === 'leave' && { gameState: createGameState({ id: 'new' }) }),
        ...(event === 'disconnect' && { isConnectionActive: false }),
      });
      act(() => confirm(h.options[0]));
      expect(h.respond).not.toHaveBeenCalled();
      expect(h.result.current.territoryRegionPrompt).toBeNull();
    });

    it('only accepts a displayed option, once', () => {
      const h = setupDialog();
      h.click();
      act(() => h.result.current.handleConfirmTerritoryRegion(h.options[2]));
      expect(h.respond).not.toHaveBeenCalled();
      h.click();
      const confirm = h.result.current.handleConfirmTerritoryRegion;
      act(() => {
        confirm(h.options[1]);
        confirm(h.options[0]);
      });
      expect(h.respond.mock.calls).toEqual([[h.choice, h.options[1]]]);
    });

    it('still answers a single matching region immediately', () => {
      const h = setupDialog();
      h.click(other);
      expect(h.respond.mock.calls).toEqual([[h.choice, h.options[2]]]);
      expect(h.result.current.territoryRegionPrompt).toBeNull();
    });
  });

  describe('Territory processing phase handling', () => {
    it('submits the canonical territory option containing the clicked cell', () => {
      const submitMoveById = jest.fn();
      const target: Position = { x: 4, y: 4 };
      const territoryMove = createMove('choose_territory_option', 1, target, undefined, {
        disconnectedRegions: [
          {
            spaces: [target],
            controllingPlayer: 1,
            isDisconnected: true,
          },
        ],
      });
      const gameState = createGameState({ currentPhase: 'territory_processing' });
      const deps = createDeps({ gameState, validMoves: [territoryMove], submitMoveById });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));

      act(() => {
        result.current.handleCellClick(target, gameState.board);
      });

      expect(submitMoveById).toHaveBeenCalledWith(territoryMove.id);
    });

    it('submits the canonical elimination option containing the clicked stack', () => {
      const submitMoveById = jest.fn();
      const target: Position = { x: 7, y: 7 };
      const eliminationMove = createMove('eliminate_rings_from_stack', 1, target, undefined, {
        eliminationContext: 'territory',
      });
      const gameState = createGameState({ currentPhase: 'territory_processing' });
      const deps = createDeps({ gameState, validMoves: [eliminationMove], submitMoveById });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));

      act(() => {
        result.current.handleCellClick(target, gameState.board);
      });

      expect(submitMoveById).toHaveBeenCalledWith(eliminationMove.id);
    });
  });

  describe('Double-click handling', () => {
    it('should submit 2-ring placement when double-clicking empty cell', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 2 }),
      ];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellDoubleClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          to: { x: 3, y: 4 },
          placementCount: 2,
        })
      );
    });

    it('should do nothing when not in ring_placement phase', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'movement' });
      const deps = createDeps({ gameState, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellDoubleClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).not.toHaveBeenCalled();
    });

    it('should show error when spectator double-clicks', () => {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const deps = createDeps({ gameState, isPlayer: false });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellDoubleClick({ x: 3, y: 4 }, board);
      });

      expect(mockToast.error).toHaveBeenCalled();
    });
  });

  describe('Context menu handling', () => {
    it('should open ring placement prompt when multiple counts available', () => {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 2 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 3 }),
      ];
      const deps = createDeps({ gameState, validMoves });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellContextMenu({ x: 3, y: 4 }, board);
      });

      expect(result.current.ringPlacementCountPrompt).not.toBeNull();
      expect(result.current.ringPlacementCountPrompt?.maxCount).toBe(3);
    });

    it('should submit directly when only 1-ring placement available', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
      ];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellContextMenu({ x: 3, y: 4 }, board);
      });

      expect(submitMove).toHaveBeenCalled();
      expect(result.current.ringPlacementCountPrompt).toBeNull();
    });
  });

  describe('count dialog ownership', () => {
    const pos = { x: 3, y: 4 };
    function openDialog() {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [1, 2].map((placementCount) =>
        createMove('place_ring', 1, pos, undefined, { placementCount })
      );
      const deps = createDeps({ gameState, validMoves });
      const view = renderHook(useBackendBoardHandlers, { initialProps: deps });
      act(() => view.result.current.handleCellContextMenu(pos, gameState.board));
      expect(view.result.current.ringPlacementCountPrompt?.maxCount).toBe(2);
      return { ...view, deps, gameState, validMoves };
    }

    it.each(['room', 'turn', 'history', 'phase', 'seat', 'connection', 'count', 'actor', 'stack'])(
      'dismisses expired options on a change of %s',
      (change) => {
        const { result, rerender, deps, gameState, validMoves } = openDialog();
        const confirm = result.current.handleConfirmRingPlacementCount;
        const next = { ...gameState };
        if (change === 'room') next.id = 'other';
        if (change === 'turn') next.currentPlayer = 2;
        if (change === 'history') next.moveHistory = [validMoves[0]];
        if (change === 'phase') next.currentPhase = 'movement';
        const moves = validMoves.map((m) => ({ ...m }));
        if (change === 'count') moves.pop();
        if (change === 'actor') moves[1].player = 2;
        if (change === 'stack') moves[1].placedOnStack = true;
        rerender({
          ...deps,
          gameState: next,
          validMoves: moves,
          isPlayer: change !== 'seat',
          isConnectionActive: change !== 'connection',
        });
        expect(result.current.ringPlacementCountPrompt).toBeNull();
        act(() => confirm(2));
        expect(deps.submitMove).not.toHaveBeenCalled();
      }
    );

    it('retains equivalent options and consumes the answer only once', () => {
      const { result, rerender, deps, gameState, validMoves } = openDialog();
      rerender({
        ...deps,
        gameState: { ...gameState },
        validMoves: validMoves.map((m) => ({ ...m, id: m.id + '-new' })).reverse(),
      });
      const confirm = result.current.handleConfirmRingPlacementCount;
      act(() => {
        confirm(2);
        confirm(1);
      });
      expect(deps.submitMove).toHaveBeenCalledTimes(1);
      expect(deps.submitMove).toHaveBeenCalledWith(
        expect.objectContaining({ to: pos, placementCount: 2 })
      );
    });

    it('ignores dismissed handlers when a replacement dialog is open', () => {
      const { result, gameState, deps } = openDialog();
      const previous = result.current;
      act(() => previous.closeRingPlacementPrompt());
      act(() => result.current.handleCellContextMenu(pos, gameState.board));
      act(() => {
        previous.closeRingPlacementPrompt();
        previous.handleConfirmRingPlacementCount(1);
      });
      expect(deps.submitMove).not.toHaveBeenCalled();
      expect(result.current.ringPlacementCountPrompt).not.toBeNull();
    });

    it('will not auto-submit an out-of-turn or foreign placement', () => {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const deps = createDeps({ gameState, validMoves: [createMove('place_ring', 1, pos)] });
      const { result, rerender } = renderHook(useBackendBoardHandlers, {
        initialProps: { ...deps, isMyTurn: false },
      });
      act(() => result.current.handleCellContextMenu(pos, gameState.board));
      rerender({ ...deps, isMyTurn: true, validMoves: [createMove('place_ring', 2, pos)] });
      act(() => result.current.handleCellContextMenu(pos, gameState.board));
      expect(deps.submitMove).not.toHaveBeenCalled();
    });
  });

  describe('Ring placement count confirmation', () => {
    it('should submit move with specified count', () => {
      const submitMove = jest.fn();
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 2 }),
      ];
      const deps = createDeps({ gameState, validMoves, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      // First open the prompt
      act(() => {
        result.current.handleCellContextMenu({ x: 3, y: 4 }, board);
      });

      expect(result.current.ringPlacementCountPrompt).not.toBeNull();

      // Then confirm with count 2
      act(() => {
        result.current.handleConfirmRingPlacementCount(2);
      });

      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          placementCount: 2,
        })
      );
      expect(result.current.ringPlacementCountPrompt).toBeNull();
    });

    it('should do nothing when no prompt is open', () => {
      const submitMove = jest.fn();
      const deps = createDeps({ submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));

      act(() => {
        result.current.handleConfirmRingPlacementCount(2);
      });

      expect(submitMove).not.toHaveBeenCalled();
    });
  });

  describe('closeRingPlacementPrompt', () => {
    it('should close the ring placement prompt', () => {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const validMoves = [
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 1 }),
        createMove('place_ring', 1, { x: 3, y: 4 }, undefined, { placementCount: 2 }),
      ];
      const deps = createDeps({ gameState, validMoves });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      // Open prompt
      act(() => {
        result.current.handleCellContextMenu({ x: 3, y: 4 }, board);
      });

      expect(result.current.ringPlacementCountPrompt).not.toBeNull();

      // Close it
      act(() => {
        result.current.closeRingPlacementPrompt();
      });

      expect(result.current.ringPlacementCountPrompt).toBeNull();
    });
  });

  describe('No game state handling', () => {
    it('should do nothing when gameState is null', () => {
      const submitMove = jest.fn();
      const deps = createDeps({ gameState: null, submitMove });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      const board = createBoardState();

      act(() => {
        result.current.handleCellClick({ x: 3, y: 4 }, board);
      });

      expect(submitMove).not.toHaveBeenCalled();
    });
  });
});

it('cycles only legal placement counts and confirms the selected count', () => {
  const pos = { x: 0, y: 0 };
  const gameState = createGameState({ currentPhase: 'ring_placement' });
  const validMoves = [2, 3].map((placementCount) =>
    createMove('place_ring', 1, pos, undefined, { placementCount })
  );
  const submitMove = jest.fn();
  const deps = createDeps({ gameState, validMoves, submitMove });
  const { result } = renderHook(() => useBackendBoardHandlers(deps));
  for (const n of [2, 3, 2]) {
    act(() => result.current.handleCellClick(pos, gameState.board));
    expect(result.current.pendingRingPlacement?.currentCount).toBe(n);
  }
  act(() => result.current.confirmPendingRingPlacement());
  expect(submitMove).toHaveBeenCalledWith(expect.objectContaining({ placementCount: 2 }));
});

it('cycles unsorted placements once per count for the current player', () => {
  const pos = { x: 3, y: 4 };
  const gameState = createGameState({ currentPhase: 'ring_placement' });
  const validMoves = [
    createMove('place_ring', 2, pos, undefined, { placementCount: 2 }),
    ...[3, 1, 1].map((placementCount) =>
      createMove('place_ring', 1, pos, undefined, { placementCount })
    ),
  ];
  const submitMove = jest.fn();
  const deps = createDeps({ gameState, validMoves, submitMove });
  const { result } = renderHook(() => useBackendBoardHandlers(deps));
  for (const n of [1, 3, 1, 3]) {
    act(() => result.current.handleCellClick(pos, gameState.board));
    expect(result.current.pendingRingPlacement?.currentCount).toBe(n);
  }
  act(() => result.current.confirmPendingRingPlacement());
  expect(submitMove).toHaveBeenCalledWith(expect.objectContaining({ placementCount: 3 }));
  expect(validMoves.map((move) => move.placementCount)).toEqual([2, 3, 1, 1]);
});

it('submits the sole legal count on double click, including three', () => {
  const pos = { x: 0, y: 0 };
  const gameState = createGameState({ currentPhase: 'ring_placement' });
  const validMoves = [createMove('place_ring', 1, pos, undefined, { placementCount: 3 })];
  const submitMove = jest.fn();
  const deps = createDeps({ gameState, validMoves, submitMove });
  const { result } = renderHook(() => useBackendBoardHandlers(deps));
  act(() => result.current.handleCellDoubleClick(pos, gameState.board));
  expect(submitMove).toHaveBeenCalledWith(expect.objectContaining({ placementCount: 3 }));
});

it.each([false, true])(
  'asks which buried ring to extract or keeps the selection (cancel %s)',
  async (cancel) => {
    const from = { x: 3, y: 2 },
      to = { x: 3, y: 3 };
    const validMoves = ['0,0', '7,7'].map((key) =>
      createMove('recovery_slide', 1, to, from, {
        recoveryMode: 'fallback',
        extractionStacks: [key],
      })
    );
    const deps = createDeps({
      gameState: createGameState({ currentPhase: 'movement' }),
      selected: from,
      validMoves,
      requestRecoveryChoice: jest.fn().mockResolvedValue(cancel ? null : validMoves[1]),
    });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    await act(async () => {
      result.current.handleCellClick(to, createBoardState());
    });
    expect(deps.requestRecoveryChoice).toHaveBeenCalledWith(validMoves);
    if (cancel) {
      expect(deps.submitMove).not.toHaveBeenCalled();
      expect(deps.setSelected).not.toHaveBeenCalled();
    } else {
      expect(deps.submitMove).toHaveBeenCalledTimes(1);
      expect(deps.submitMove).toHaveBeenCalledWith(validMoves[1]);
    }
  }
);

it.each([undefined, { x: 2, y: 3 }])(
  'selects a recovery marker and shows one target per destination (previous %p)',
  (selected) => {
    const from = { x: 3, y: 2 },
      to = { x: 3, y: 3 };
    const validMoves = ['0,0', '7,7'].map((key) =>
      createMove('recovery_slide', 1, to, from, {
        recoveryMode: 'fallback',
        extractionStacks: [key],
      })
    );
    const deps = createDeps({
      gameState: createGameState({ currentPhase: 'movement' }),
      selected,
      validMoves,
    });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    const board = createBoardState();
    board.markers.set('3,2', { player: 1, type: 'regular', position: from });
    act(() => {
      result.current.handleCellClick(from, board);
    });
    expect(deps.setSelected).toHaveBeenCalledWith(from);
    expect(deps.setValidTargets).toHaveBeenCalledWith([to]);
    expect(deps.triggerInvalidMove).not.toHaveBeenCalled();
  }
);

it.each(['new position', 'new game', 'disconnected', 'other player', 'finished'])(
  'retires an unconfirmed placement on %s',
  (kind) => {
    const pos = { x: 3, y: 4 };
    const state = createGameState({ currentPhase: 'ring_placement' });
    const validMoves = [1, 2, 3].map((placementCount) =>
      createMove('place_ring', 1, pos, undefined, { placementCount })
    );
    const deps = createDeps({ gameState: state, validMoves });
    const { result, rerender } = renderHook((props) => useBackendBoardHandlers(props), {
      initialProps: deps,
    });
    act(() => result.current.handleCellClick(pos, state.board));
    expect(result.current.pendingRingPlacement?.currentCount).toBe(1);
    const updated = { ...state };
    if (kind === 'new game') updated.id = 'new';
    if (kind === 'new position') updated.moveHistory = [validMoves[0]];
    if (kind === 'finished') updated.gameStatus = 'completed';
    rerender({
      ...deps,
      gameState: updated,
      isMyTurn: kind !== 'other player',
      isConnectionActive: kind !== 'disconnected',
    });
    expect(result.current.pendingRingPlacement).toBeNull();
    act(() => result.current.confirmPendingRingPlacement());
    expect(deps.submitMove).not.toHaveBeenCalled();
  }
);

describe('online board turn ownership', () => {
  const from = { x: 3, y: 4 };
  const to = { x: 5, y: 4 };

  it('explains repeated movement taps on another turn without picking or playing', () => {
    const board = createBoardState([from]);
    const deps = createDeps({
      gameState: createGameState({ board, currentPlayer: 2 }),
      isMyTurn: false,
      validMoves: [createMove('move_stack', 2, to, from)],
    });
    const { result } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    act(() => result.current.handleCellClick(from, board));
    act(() => result.current.handleCellClick(to, board));
    expect(deps.submitMove).not.toHaveBeenCalled();
    expect(deps.submitMoveById).not.toHaveBeenCalled();
    expect(deps.setSelected).not.toHaveBeenCalled();
    expect(deps.setValidTargets).not.toHaveBeenCalled();
    expect(deps.triggerInvalidMove).toHaveBeenLastCalledWith(to, 'not_your_turn');
  });

  it('does not tell a player to wait for a turn after the game is over', () => {
    const gameState = createGameState({ gameStatus: 'completed' });
    const deps = createDeps({ gameState, isMyTurn: false });
    const { result } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    act(() => result.current.handleCellClick(from, gameState.board));
    expect(deps.triggerInvalidMove).not.toHaveBeenCalled();
  });

  it.each(['other turn', 'finished game'])('ignores one-click placements during %s', (reason) => {
    const gameState = createGameState({
      currentPhase: 'ring_placement',
      gameStatus: reason === 'finished game' ? 'completed' : 'active',
    });
    const deps = createDeps({
      gameState,
      isMyTurn: reason !== 'other turn',
      validMoves: [createMove('place_ring', 1, to)],
    });
    const { result } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    act(() => result.current.handleCellClick(to, gameState.board));
    expect(deps.submitMove).not.toHaveBeenCalled();
  });

  it.each([1, 2])('uses only the acting player’s placement on player %i’s stack', (owner) => {
    const board = createBoardState();
    board.stacks.set('3,4', {
      position: from,
      rings: [owner],
      controllingPlayer: owner,
      stackHeight: 1,
      capHeight: 1,
    });
    const place = (player: number) =>
      createMove('place_ring', player, from, undefined, {
        placementCount: 1,
        placedOnStack: true,
      });
    const deps = createDeps({
      gameState: createGameState({ board, currentPhase: 'ring_placement' }),
      selected: owner === 1 ? from : undefined,
      validMoves: [place(2)],
    });
    const { result, rerender } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    const tap = () => act(() => result.current.handleCellClick(from, board));
    tap();
    expect(deps.submitMove).not.toHaveBeenCalled();
    rerender({ ...deps, validMoves: [place(2), place(1)] });
    tap();
    expect(deps.submitMove).toHaveBeenCalledTimes(1);
    expect(deps.submitMove).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'place_ring',
        to: from,
        placementCount: 1,
        placedOnStack: true,
      })
    );
  });

  it('does not offer movement from an opponent stack without a placement there', () => {
    const board = createBoardState();
    board.stacks.set('3,4', {
      position: from,
      rings: [2],
      controllingPlayer: 2,
      stackHeight: 1,
      capHeight: 1,
    });
    const deps = createDeps({
      gameState: createGameState({ board, currentPhase: 'ring_placement' }),
      validMoves: [createMove('place_ring', 1, to)],
    });
    const { result } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    act(() => result.current.handleCellClick(from, board));
    expect(deps.setSelected).not.toHaveBeenCalledWith(from);
    expect(deps.submitMove).not.toHaveBeenCalled();
    expect(deps.triggerInvalidMove).toHaveBeenCalledWith(from, expect.any(String));
  });

  it.each(['skip_placement', 'no_placement_action'] as const)(
    'does not chain another player’s %s into a landing',
    (type) => {
      const board = createBoardState([from]);
      const deps = createDeps({
        gameState: createGameState({ board, currentPhase: 'ring_placement' }),
        selected: from,
        validMoves: [createMove(type, 2, from)],
      });
      const { result, rerender } = renderHook(useBackendBoardHandlers, { initialProps: deps });
      const land = () => act(() => result.current.handleCellClick(to, board));
      land();
      expect(deps.submitMove).not.toHaveBeenCalled();
      rerender({
        ...deps,
        validMoves: [createMove('skip_placement', 2, from), createMove(type, 1, from)],
      });
      land();
      expect(deps.submitMove).toHaveBeenCalledWith(
        expect.objectContaining({ type }),
        expect.any(Function)
      );
    }
  );

  it.each([
    ['movement', 'move_stack'],
    ['capture', 'overtaking_capture'],
    ['chain_capture', 'continue_capture_segment'],
    ['territory_processing', 'choose_territory_option'],
    ['line_processing', 'eliminate_rings_from_stack'],
    ['territory_processing', 'eliminate_rings_from_stack'],
  ] as const)('%s ignores another player’s %s', (currentPhase, type) => {
    const gameState = createGameState({
      currentPhase,
      board: createBoardState(type === 'eliminate_rings_from_stack' ? [to] : [from]),
    });
    const deps = createDeps({
      gameState,
      selected: from,
      validMoves: [createMove(type, 2, to, from)],
    });
    const { result, rerender } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    const click = () => act(() => result.current.handleCellClick(to, gameState.board));
    click();
    expect(deps.submitMove).not.toHaveBeenCalled();
    expect(deps.submitMoveById).not.toHaveBeenCalled();

    const own = createMove(type, 1, to, from);
    rerender({ ...deps, validMoves: [own] });
    click();
    if (type === 'choose_territory_option' || type === 'eliminate_rings_from_stack') {
      expect(deps.submitMoveById).toHaveBeenCalledWith(own.id);
    } else {
      expect(deps.submitMove).toHaveBeenCalledWith(expect.objectContaining({ type, from, to }));
    }
  });
});

describe('online forced elimination', () => {
  it.each([
    ['square8', { x: 2, y: 3 }],
    ['hex8', { x: -2, y: 1, z: 1 }],
  ] as const)('submits only the current %s cap by its server ID', (boardType, to) => {
    const gameState = createTestGameState({
      boardType,
      currentPlayer: 1,
      currentPhase: 'forced_elimination',
    });
    addStack(gameState.board, to, 1);
    const forced = createMove('forced_elimination', 1, to, undefined, { id: 'pay-cap' });
    const deps = createDeps({
      gameState,
      validMoves: [
        createMove('eliminate_rings_from_stack', 1, to),
        createMove('forced_elimination', 2, to),
        forced,
      ],
    });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    act(() => result.current.handleCellClick(to, gameState.board));
    expect(deps.submitMoveById).toHaveBeenCalledTimes(1);
    expect(deps.submitMoveById).toHaveBeenCalledWith(forced.id);
    expect(deps.submitMove).not.toHaveBeenCalled();
  });

  it.each(['line_processing', 'territory_processing'] as const)(
    'does not take a forced cap during %s',
    (currentPhase) => {
      const to = { x: 1, y: 1 };
      const gameState = createGameState({ currentPhase });
      const deps = createDeps({ gameState, validMoves: [createMove('forced_elimination', 1, to)] });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      act(() => result.current.handleCellClick(to, gameState.board));
      expect(deps.submitMoveById).not.toHaveBeenCalled();
      expect(deps.submitMove).not.toHaveBeenCalled();
    }
  );
});

describe('same-turn placement refresh', () => {
  const pos = { x: 3, y: 4 };
  const offer = (...counts: number[]) =>
    counts.map((placementCount) => createMove('place_ring', 1, pos, undefined, { placementCount }));
  function preview() {
    const gameState = createGameState({ currentPhase: 'ring_placement' });
    const deps = createDeps({ gameState, validMoves: offer(1, 2, 3) });
    const { result, rerender } = renderHook(useBackendBoardHandlers, { initialProps: deps });
    const tap = () => act(() => result.current.handleCellClick(pos, gameState.board));
    tap();
    tap();
    expect(result.current.pendingRingPlacement?.currentCount).toBe(2);
    const refresh = (validMoves: Move[] | null) => rerender({ ...deps, validMoves });
    return { result, refresh, board: gameState.board, submitMove: deps.submitMove };
  }

  it('keeps the selected count when only IDs, order or other cells change', () => {
    const { result, refresh, submitMove } = preview();
    refresh([
      ...offer(3, 1, 2, 2).map((m, i) => ({ ...m, id: 'new-' + i })),
      createMove('place_ring', 1, { x: 0, y: 0 }),
    ]);
    act(() => result.current.confirmPendingRingPlacement());
    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({ to: pos, placementCount: 2 })
    );
  });

  it.each(['Enter', 'second click', 'landing', 'double click'])(
    'ignores a retained %s handler after a count is withdrawn',
    (action) => {
      const { result, refresh, board, submitMove } = preview();
      const old = result.current;
      refresh([...offer(1, 3), createMove('place_ring', 2, pos, undefined, { placementCount: 2 })]);
      act(() => {
        if (action === 'Enter') old.confirmPendingRingPlacement();
        if (action === 'landing') old.handleCellClick({ x: 5, y: 4 }, board);
        if (action === 'second click') old.handleCellClick(pos, board);
        if (action === 'double click') old.handleCellDoubleClick(pos, board);
      });
      expect(submitMove).not.toHaveBeenCalled();
      expect(result.current.pendingRingPlacement).toBeNull();
    }
  );

  it.each(['missing list', 'different stack', 'changed alternatives'])(
    'clears the old count and dialog on %s',
    (change) => {
      const { result, refresh, board, submitMove } = preview();
      act(() => result.current.handleCellContextMenu(pos, board));
      expect(result.current.ringPlacementCountPrompt).not.toBeNull();
      const changed = offer(1, 2, 3);
      if (change === 'different stack') changed[1].placedOnStack = true;
      if (change === 'changed alternatives') changed.pop();
      refresh(change === 'missing list' ? null : changed);
      expect(result.current.ringPlacementCountPrompt).toBeNull();
      expect(result.current.pendingRingPlacement).toBeNull();
      expect(submitMove).not.toHaveBeenCalled();
    }
  );
});

describe('missing a stack while paying for a line', () => {
  it.each(['square8', 'hex8'] as const)(
    'keeps the %s question open and explains the missed press',
    (boardType) => {
      const gameState = createTestGameState({
        boardType,
        currentPhase: 'line_processing',
        currentPlayer: 1,
      });
      const stackPosition = boardType === 'hex8' ? { x: -4, y: 0, z: 4 } : { x: 1, y: 0 };
      const rival = boardType === 'hex8' ? { x: -3, y: -1, z: 4 } : { x: 2, y: 0 };
      addStack(gameState.board, stackPosition, 1, 2);
      addStack(gameState.board, rival, 2, 2);
      const option = {
        moveId: 'pay',
        stackPosition,
        capHeight: 2,
        totalHeight: 2,
        ringsToEliminate: 1,
      };
      const deps = createDeps({
        gameState,
        pendingChoice: {
          type: 'ring_elimination',
          id: 'pick',
          gameId: gameState.id,
          playerNumber: 1,
          eliminationContext: 'line',
          prompt: 'Pay for your line',
          options: [option],
        },
        onRespondToChoice: jest.fn(),
      });
      const { result } = renderHook(() => useBackendBoardHandlers(deps));
      act(() => result.current.handleCellClick(rival, gameState.board));
      expect(deps.triggerInvalidMove).toHaveBeenCalledWith(rival, 'must_choose_payment_stack');
      expect(deps.onRespondToChoice).not.toHaveBeenCalled();
      act(() => result.current.handleCellClick(stackPosition, gameState.board));
      expect(deps.onRespondToChoice).toHaveBeenCalledTimes(1);
      expect(deps.onRespondToChoice).toHaveBeenCalledWith(deps.pendingChoice, option);
      expect(deps.triggerInvalidMove).toHaveBeenCalledTimes(1);
      expect(deps.submitMoveById).not.toHaveBeenCalled();
      expect(deps.submitMove).not.toHaveBeenCalled();
    }
  );

  it('gives the same hint after reconnect with only the payment moves', () => {
    const gameState = createTestGameState({ currentPhase: 'line_processing', currentPlayer: 1 });
    const stack = { x: 1, y: 0 };
    const empty = { x: 0, y: 0 };
    addStack(gameState.board, stack, 1, 2);
    const payment = createMove('eliminate_rings_from_stack', 1, stack);
    const deps = createDeps({ gameState, validMoves: [payment] });
    const { result } = renderHook(() => useBackendBoardHandlers(deps));
    act(() => result.current.handleCellClick(empty, gameState.board));
    expect(deps.triggerInvalidMove).toHaveBeenCalledWith(empty, 'must_choose_payment_stack');
    expect(deps.submitMoveById).not.toHaveBeenCalled();
    act(() => result.current.handleCellClick(stack, gameState.board));
    expect(deps.submitMoveById).toHaveBeenCalledTimes(1);
    expect(deps.submitMoveById).toHaveBeenCalledWith(payment.id);
  });
});
