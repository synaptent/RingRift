/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useBackendBoardSelection.ts
 * - src/client/hooks/useReplayService.ts
 * - src/client/hooks/useReplayAnimation.ts
 *
 * @jest-environment jsdom
 */

import React from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderHook, waitFor } from '@testing-library/react';
import { useBackendBoardSelection } from '../../../src/client/hooks/useBackendBoardSelection';
import {
  useAllMoves,
  useChoices,
  useGame,
  useMoves,
  usePrefetchGame,
  usePrefetchState,
  useReplayStateAt,
} from '../../../src/client/hooks/useReplayService';
import { useReplayAnimation } from '../../../src/client/hooks/useReplayAnimation';
import type { GameState, Move, MoveType, Position } from '../../../src/shared/types/game';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';

const mockService = {
  isAvailable: jest.fn(),
  getStats: jest.fn(),
  listGames: jest.fn(),
  getGame: jest.fn(),
  getStateAtMove: jest.fn(),
  getMoves: jest.fn(),
  getChoices: jest.fn(),
  storeGame: jest.fn(),
};

jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => mockService,
}));

function makeMove(type: MoveType, player: number, to: Position, from?: Position): Move {
  return {
    id: `m-${type}-${player}-${to.x}-${to.y}`,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    type,
    player,
    to,
    from,
  } as Move;
}

function makeState(overrides: Partial<GameState> = {}): GameState {
  return {
    id: 'test-game',
    boardType: 'hex8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [
      { playerNumber: 1, type: 'human' as const },
      { playerNumber: 2, type: 'human' as const },
    ],
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 9,
      type: 'hex8' as const,
    },
    moveHistory: [],
    gameStatus: 'active' as const,
    ...overrides,
  } as GameState;
}

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const wrapper: React.FC<React.PropsWithChildren> = ({ children }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  return { wrapper, queryClient };
}

describe('useBackendBoardSelection safety regressions', () => {
  it('preserves hex z-coordinate on mustMoveFromStackKey and auto-highlights hex landings', () => {
    const hexOrigin: Position = { x: 1, y: -2, z: 1 };
    const hexLanding: Position = { x: 2, y: -2, z: 0 };
    const gameState = makeState({
      boardType: 'hex8',
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,-2,1',
    });
    const validMoves = [makeMove('move_stack', 1, hexLanding, hexOrigin)];

    const { result } = renderHook(() => useBackendBoardSelection(gameState, validMoves));

    expect(result.current.mustMoveFrom).toEqual(hexOrigin);
    expect(result.current.selected).toEqual(hexOrigin);
    expect(result.current.validTargets).toEqual([hexLanding]);
  });

  it('rejects malformed mustMoveFromStackKey values and stops chainCapturePath at opening capture', () => {
    const malformedState = makeState({
      boardType: 'square8',
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,',
    });
    const { result: malformedRes } = renderHook(() => useBackendBoardSelection(malformedState, []));
    expect(malformedRes.current.mustMoveFrom).toBeUndefined();

    // Two consecutive overtaking_capture moves from distinct chains by player 1
    const chainState = makeState({
      boardType: 'square8',
      currentPhase: 'chain_capture',
      currentPlayer: 1,
      moveHistory: [
        makeMove('overtaking_capture', 1, { x: 2, y: 0 }, { x: 0, y: 0 }),
        makeMove('overtaking_capture', 1, { x: 5, y: 5 }, { x: 3, y: 5 }),
        makeMove('continue_capture_segment', 1, { x: 7, y: 5 }, { x: 5, y: 5 }),
      ],
    });
    const { result: chainRes } = renderHook(() => useBackendBoardSelection(chainState, []));
    expect(chainRes.current.chainCapturePath).toEqual([
      { x: 3, y: 5 },
      { x: 5, y: 5 },
      { x: 7, y: 5 },
    ]);
  });
});

describe('useReplayService safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('includes totalMoves in useAllMoves cache key so growing totals refetch instead of returning stale cache', async () => {
    mockService.getMoves
      .mockResolvedValueOnce({
        moves: [{ moveNumber: 0 }],
        hasMore: false,
      })
      .mockResolvedValueOnce({
        moves: [{ moveNumber: 0 }, { moveNumber: 1 }],
        hasMore: false,
      });

    const { wrapper } = createWrapper();
    const { result, rerender } = renderHook(
      ({ totalMoves }: { totalMoves: number }) => useAllMoves('g-grow', totalMoves),
      { initialProps: { totalMoves: 1 }, wrapper }
    );

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(result.current.data?.moves).toHaveLength(1);

    rerender({ totalMoves: 2 });

    await waitFor(() => expect(result.current.data?.moves).toHaveLength(2));
    expect(mockService.getMoves).toHaveBeenCalledTimes(2);
  });

  it('guards empty/whitespace gameId and non-integer/negative/non-finite move indices across hooks & prefetchers', () => {
    const { wrapper } = createWrapper();

    renderHook(() => useGame('   '), { wrapper });
    renderHook(() => useReplayStateAt('g1', Number.NaN), { wrapper });
    renderHook(() => useReplayStateAt('g1', -1), { wrapper });
    renderHook(() => useReplayStateAt('', 0), { wrapper });
    renderHook(() => useMoves('g1', -2, 5), { wrapper });
    renderHook(() => useMoves('g1', 10, 5), { wrapper });
    renderHook(() => useChoices('g1', 1.5), { wrapper });
    renderHook(() => useAllMoves('g1', Number.POSITIVE_INFINITY), { wrapper });

    const { result: prefetchGameRes, rerender: rerenderPrefetchGame } = renderHook(
      () => usePrefetchGame(),
      { wrapper }
    );
    const firstPrefetchGame = prefetchGameRes.current;
    rerenderPrefetchGame();
    expect(prefetchGameRes.current).toBe(firstPrefetchGame);
    prefetchGameRes.current('   ');

    const { result: prefetchStateRes, rerender: rerenderPrefetchState } = renderHook(
      () => usePrefetchState(),
      { wrapper }
    );
    const firstPrefetchState = prefetchStateRes.current;
    rerenderPrefetchState();
    expect(prefetchStateRes.current).toBe(firstPrefetchState);
    prefetchStateRes.current('g1', -3);
    prefetchStateRes.current('', 1);

    expect(mockService.getGame).not.toHaveBeenCalled();
    expect(mockService.getStateAtMove).not.toHaveBeenCalled();
    expect(mockService.getMoves).not.toHaveBeenCalled();
    expect(mockService.getChoices).not.toHaveBeenCalled();
  });
});

describe('useReplayAnimation safety regressions', () => {
  it('guards null move payloads and rejects NaN/Infinity coordinates without crashing', () => {
    const malformedMoves = [
      {
        moveNumber: 1,
        turnNumber: 1,
        player: 1,
        phase: 'movement',
        moveType: 'move_stack',
        move: null,
        timestamp: null,
        thinkTimeMs: null,
      } as unknown as ReplayMoveRecord,
      {
        moveNumber: 2,
        turnNumber: 2,
        player: 1,
        phase: 'movement',
        moveType: 'move_stack',
        move: {
          from: { x: 0, y: 0 },
          to: { x: Number.NaN, y: Number.POSITIVE_INFINITY },
        },
        timestamp: null,
        thinkTimeMs: null,
      } as ReplayMoveRecord,
    ];

    const { result, rerender } = renderHook(
      ({ currentMoveNumber }: { currentMoveNumber: number }) =>
        useReplayAnimation({
          currentMoveNumber,
          moves: malformedMoves,
          isPlaying: false,
          enabled: true,
        }),
      { initialProps: { currentMoveNumber: 0 } }
    );

    // Must not throw on null move payload
    expect(() => rerender({ currentMoveNumber: 1 })).not.toThrow();
    expect(result.current.pendingAnimation).toBeNull();

    // Must reject NaN/Infinity coordinates instead of animating to NaN
    rerender({ currentMoveNumber: 2 });
    expect(result.current.pendingAnimation).toBeNull();
  });
});
