import { renderHook, act } from '@testing-library/react';
import type { BoardState, Move, Position } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { useCellInteractions } from '../../src/client/facades/useCellInteractions';
import type { GameFacade } from '../../src/client/facades/GameFacade';

function makeBoard(stacks: Array<{ pos: Position; player: number }> = []): BoardState {
  const map = new Map();
  for (const s of stacks) {
    map.set(positionToString(s.pos), {
      position: s.pos,
      rings: [s.player],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: s.player,
    });
  }
  return {
    type: 'square8',
    size: 8,
    stacks: map,
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
  };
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
  const board = makeBoard();
  return {
    gameState: {
      id: 'g1',
      boardType: 'square8',
      board,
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
    } as GameFacade['gameState'],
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

describe('useCellInteractions edge cases', () => {
  it('preserves captureTarget when submitting overtaking_capture moves', () => {
    const submitMove = jest.fn();
    const captureMove = makeMove({
      type: 'overtaking_capture',
      from: { x: 1, y: 1 },
      captureTarget: { x: 2, y: 2 },
      to: { x: 3, y: 3 },
    });
    const board = makeBoard([
      { pos: { x: 1, y: 1 }, player: 1 },
      { pos: { x: 2, y: 2 }, player: 2 },
    ]);
    const facade = makeFacade({ validMoves: [captureMove], submitMove });
    const { result } = renderHook(() => useCellInteractions(facade));

    act(() => {
      result.current.handleCellClick({ x: 1, y: 1 }, board);
    });
    act(() => {
      result.current.handleCellClick({ x: 3, y: 3 }, board);
    });

    expect(submitMove).toHaveBeenCalledWith({
      type: 'overtaking_capture',
      from: { x: 1, y: 1 },
      captureTarget: { x: 2, y: 2 },
      to: { x: 3, y: 3 },
    });
  });

  it('submits direct landing click from mustMoveFrom without requiring a redundant origin click', () => {
    const submitMove = jest.fn();
    const onInvalidMove = jest.fn();
    const forcedMove = makeMove({
      type: 'continue_capture_segment',
      from: { x: 2, y: 2 },
      captureTarget: { x: 3, y: 2 },
      to: { x: 4, y: 2 },
    });
    const board = makeBoard([
      { pos: { x: 2, y: 2 }, player: 1 },
      { pos: { x: 3, y: 2 }, player: 2 },
    ]);
    const facade = makeFacade({
      mustMoveFrom: { x: 2, y: 2 },
      validMoves: [forcedMove],
      submitMove,
    });
    const { result } = renderHook(() => useCellInteractions(facade, { onInvalidMove }));

    act(() => {
      result.current.handleCellClick({ x: 4, y: 2 }, board);
    });

    expect(onInvalidMove).not.toHaveBeenCalled();
    expect(submitMove).toHaveBeenCalledWith({
      type: 'continue_capture_segment',
      from: { x: 2, y: 2 },
      captureTarget: { x: 3, y: 2 },
      to: { x: 4, y: 2 },
    });
  });

  it('aborts stale async requestRingPlacementCount after unmount and handles rejections safely', async () => {
    const submitMove = jest.fn();
    let resolveCount!: (v: number | null) => void;
    const requestRingPlacementCount = jest.fn(
      () =>
        new Promise<number | null>((res) => {
          resolveCount = res;
        })
    );
    const place1 = makeMove({ type: 'place_ring', to: { x: 1, y: 1 }, placementCount: 1 });
    const place2 = makeMove({ type: 'place_ring', to: { x: 1, y: 1 }, placementCount: 2 });
    const facade = makeFacade({
      gameState: {
        ...makeFacade().gameState,
        currentPhase: 'ring_placement',
      } as GameFacade['gameState'],
      validMoves: [place1, place2],
      submitMove,
    });
    const board = makeBoard();

    const { result, unmount } = renderHook(() =>
      useCellInteractions(facade, { requestRingPlacementCount })
    );

    act(() => {
      result.current.handleCellContextMenu({ x: 1, y: 1 }, board);
    });
    unmount();

    await act(async () => {
      resolveCount(2);
      await Promise.resolve();
    });

    expect(submitMove).not.toHaveBeenCalled();
  });

  it('treats non-positive count from requestRingPlacementCount as cancel instead of placing 1 ring', async () => {
    const submitMove = jest.fn();
    const requestRingPlacementCount = jest.fn().mockResolvedValue(0);
    const place1 = makeMove({ type: 'place_ring', to: { x: 1, y: 1 }, placementCount: 1 });
    const place2 = makeMove({ type: 'place_ring', to: { x: 1, y: 1 }, placementCount: 2 });
    const facade = makeFacade({
      gameState: {
        ...makeFacade().gameState,
        currentPhase: 'ring_placement',
      } as GameFacade['gameState'],
      validMoves: [place1, place2],
      submitMove,
    });
    const board = makeBoard();
    const { result } = renderHook(() => useCellInteractions(facade, { requestRingPlacementCount }));

    await act(async () => {
      result.current.handleCellContextMenu({ x: 1, y: 1 }, board);
      await Promise.resolve();
    });

    expect(submitMove).not.toHaveBeenCalled();
  });
});
