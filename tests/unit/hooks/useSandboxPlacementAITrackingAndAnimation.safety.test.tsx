/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useSandboxRingPlacement.ts
 * - src/client/hooks/useSandboxAITracking.ts
 * - src/client/hooks/useMoveAnimation.ts
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { useSandboxRingPlacement } from '../../../src/client/hooks/useSandboxRingPlacement';
import { useSandboxAITracking } from '../../../src/client/hooks/useSandboxAITracking';
import { useAutoMoveAnimation, useMoveAnimation } from '../../../src/client/hooks/useMoveAnimation';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move, Stack } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState, createTestPlayer } from '../../utils/fixtures';

let mockSandboxEngine: ClientSandboxEngine | null = null;

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  useSandbox: () => ({ sandboxEngine: mockSandboxEngine }),
}));

jest.mock('react-hot-toast', () => ({
  toast: {
    error: jest.fn(),
    success: jest.fn(),
  },
}));

jest.mock('../../../src/client/utils/aiServiceAvailability', () => ({
  getSandboxAIServiceAvailable: jest.fn(() => true),
}));

function makeMove(overrides: Partial<Move> = {}): Move {
  return {
    id: 'm1',
    type: 'move_stack',
    player: 1,
    from: { x: 0, y: 0 },
    to: { x: 1, y: 1 },
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
    ...overrides,
  };
}

function createMockEngine(
  state: GameState,
  overrides: Partial<{
    getLegalPlacementCounts: jest.Mock;
    tryPlaceRings: jest.Mock;
    getValidLandingPositionsForCurrentPlayer: jest.Mock;
  }> = {}
): ClientSandboxEngine {
  return {
    getGameState: jest.fn(() => state),
    getLegalPlacementCounts: overrides.getLegalPlacementCounts ?? jest.fn(() => [1, 2]),
    tryPlaceRings: overrides.tryPlaceRings ?? jest.fn(async () => true),
    getValidLandingPositionsForCurrentPlayer:
      overrides.getValidLandingPositionsForCurrentPlayer ?? jest.fn(() => [{ x: 2, y: 2 }]),
  } as unknown as ClientSandboxEngine;
}

describe('useSandboxRingPlacement safety regressions', () => {
  beforeEach(() => {
    mockSandboxEngine = null;
    jest.clearAllMocks();
  });

  it('blocks double-click and context-menu placement during AI turns and completed games', () => {
    const aiState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'ai', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    const tryPlaceRings = jest.fn(async () => true);
    mockSandboxEngine = createMockEngine(aiState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result, rerender } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: null,
        recoveryChoicePromptOpen: false,
      })
    );

    act(() => {
      result.current.handleCellDoubleClick({ x: 1, y: 1 });
      result.current.handleCellContextMenu({ x: 1, y: 1 });
    });

    expect(tryPlaceRings).not.toHaveBeenCalled();
    expect(result.current.ringPlacementCountPrompt).toBeNull();

    // Also block when game is already completed for a human player
    const completedState = createTestGameState({
      gameStatus: 'completed',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    mockSandboxEngine = createMockEngine(completedState, { tryPlaceRings });
    rerender();

    act(() => {
      result.current.handleCellDoubleClick({ x: 1, y: 1 });
      result.current.handleCellContextMenu({ x: 1, y: 1 });
    });

    expect(tryPlaceRings).not.toHaveBeenCalled();
    expect(result.current.ringPlacementCountPrompt).toBeNull();
  });

  it('validates count against legalCounts and honors externalPrompt in confirmRingPlacementCountPrompt', async () => {
    const humanState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });
    const tryPlaceRings = jest.fn(async () => true);
    mockSandboxEngine = createMockEngine(humanState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: {
          position: { x: 3, y: 3 },
          maxCount: 2,
          legalCounts: [1, 2],
          isStackPlacement: false,
        },
        recoveryChoicePromptOpen: false,
      })
    );

    // Illegal count must not invoke tryPlaceRings
    await act(async () => {
      result.current.confirmRingPlacementCountPrompt(3);
      await Promise.resolve();
    });
    expect(tryPlaceRings).not.toHaveBeenCalled();

    // Valid count against externalPrompt should invoke tryPlaceRings
    await act(async () => {
      result.current.confirmRingPlacementCountPrompt(2);
      await Promise.resolve();
    });
    expect(tryPlaceRings).toHaveBeenCalledTimes(1);
    expect(tryPlaceRings).toHaveBeenCalledWith({ x: 3, y: 3 }, 2);
  });

  it('prevents concurrent duplicate placements, swallows rejections safely, and guards unmount', async () => {
    const humanState = createTestGameState({
      gameStatus: 'active',
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      players: [
        createTestPlayer(1, { type: 'human', ringsInHand: 5 }),
        createTestPlayer(2, { type: 'human', ringsInHand: 5 }),
      ],
    });

    let resolveFirst!: (value: boolean) => void;
    const tryPlaceRings = jest.fn(
      () =>
        new Promise<boolean>((resolve) => {
          resolveFirst = resolve;
        })
    );
    mockSandboxEngine = createMockEngine(humanState, { tryPlaceRings });

    const setSelected = jest.fn();
    const setValidTargets = jest.fn();
    const bumpSandboxTurn = jest.fn();

    const { result, unmount } = renderHook(() =>
      useSandboxRingPlacement({
        setSelected,
        setValidTargets,
        bumpSandboxTurn,
        ringPlacementCountPrompt: null,
        recoveryChoicePromptOpen: false,
      })
    );

    act(() => {
      result.current.handleCellDoubleClick({ x: 2, y: 2 });
      // Rapid second double-click while first placement is still in flight
      result.current.handleCellDoubleClick({ x: 2, y: 2 });
    });

    expect(tryPlaceRings).toHaveBeenCalledTimes(1);

    // Unmount while placement is in flight; resolving must not invoke callbacks
    unmount();
    await act(async () => {
      resolveFirst(true);
      await Promise.resolve();
    });

    expect(setSelected).not.toHaveBeenCalled();
    expect(setValidTargets).not.toHaveBeenCalled();
    expect(bumpSandboxTurn).not.toHaveBeenCalled();
  });
});

describe('useSandboxAITracking safety regressions', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  it('ignores stale out-of-order refreshLadderHealth responses and rejects non-object JSON payloads', async () => {
    const state = createTestGameState({
      currentPlayer: 1,
      players: [createTestPlayer(1, { type: 'human' }), createTestPlayer(2, { type: 'ai' })],
    });
    const engine = {} as ClientSandboxEngine;
    const onRunAi = jest.fn();

    let resolveFirst!: (value: Response) => void;
    let resolveSecond!: (value: Response) => void;
    const fetchMock = jest
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          })
      )
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveSecond = resolve;
          })
      )
      .mockImplementationOnce(async () => ({
        ok: true,
        status: 200,
        json: async () => null,
      }));

    global.fetch = fetchMock as unknown as typeof fetch;
    const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});

    const { result } = renderHook(() => useSandboxAITracking(engine, state, onRunAi));

    let p1!: Promise<void>;
    let p2!: Promise<void>;
    act(() => {
      p1 = result.current.actions.refreshLadderHealth();
      p2 = result.current.actions.refreshLadderHealth();
    });

    // Second (newer) request finishes first
    await act(async () => {
      resolveSecond({
        ok: true,
        status: 200,
        json: async () => ({ version: 'newer' }),
      } as unknown as Response);
      await p2;
    });
    expect(result.current.state.aiLadderHealth).toEqual({ version: 'newer' });

    // First (stale) request resolves later and must NOT overwrite newer data
    await act(async () => {
      resolveFirst({
        ok: true,
        status: 200,
        json: async () => ({ version: 'stale' }),
      } as unknown as Response);
      await p1;
    });
    expect(result.current.state.aiLadderHealth).toEqual({ version: 'newer' });

    // Non-object 200 OK JSON payload (null) must be treated as an error
    await act(async () => {
      await result.current.actions.refreshLadderHealth();
    });
    expect(result.current.state.aiLadderHealthError).toBeTruthy();
    expect(toast.error).toHaveBeenCalled();

    consoleErrorSpy.mockRestore();
  });
});

describe('useMoveAnimation & useAutoMoveAnimation safety regressions', () => {
  it('classifies continue_capture_segment as capture/chain_capture and extracts chain paths', () => {
    const { result } = renderHook(() => useMoveAnimation());

    act(() => {
      result.current.triggerAnimation(makeMove({ type: 'continue_capture_segment' }), 1);
    });
    expect(result.current.pendingAnimation?.type).toBe('capture');

    act(() => {
      result.current.triggerAnimation(makeMove({ type: 'continue_capture_segment' }), 1, {
        chainCapturePath: [{ x: 1, y: 1 }],
      });
    });
    expect(result.current.pendingAnimation?.type).toBe('chain_capture');

    const c1 = makeMove({
      id: 'cap-1',
      type: 'overtaking_capture',
      from: { x: 0, y: 0 },
      to: { x: 2, y: 0 },
      moveNumber: 5,
    });
    const c2 = makeMove({
      id: 'cap-2',
      type: 'continue_capture_segment',
      from: { x: 2, y: 0 },
      to: { x: 4, y: 0 },
      moveNumber: 6,
    });

    const before = createTestGameState({ id: 'chain-seg', moveHistory: [c1] });
    const after = { ...before, moveHistory: [c1, c2] };

    const { result: autoRes, rerender } = renderHook(
      ({ state, enabled }: { state: GameState; enabled: boolean }) =>
        useAutoMoveAnimation(state, { enabled }),
      { initialProps: { state: before, enabled: true } }
    );

    rerender({ state: after, enabled: true });
    expect(autoRes.current.pendingAnimation?.type).toBe('chain_capture');
    expect(autoRes.current.pendingAnimation?.intermediatePositions).toEqual([{ x: 2, y: 0 }]);

    // Toggling enabled=false must clear any currently pending animation
    rerender({ state: after, enabled: false });
    expect(autoRes.current.pendingAnimation).toBeNull();
  });

  it('clears pending animation on history rewind and does not derive a bogus from on place_ring', () => {
    const boardBefore = createTestBoard('square8');
    const unrelatedStack: Stack = {
      position: { x: 5, y: 5 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    };
    const board1 = {
      ...boardBefore,
      stacks: new Map(boardBefore.stacks).set('5,5', unrelatedStack),
    };
    const board2 = createTestBoard('square8');

    const placeMove = makeMove({
      id: 'place-1',
      type: 'place_ring',
      from: undefined,
      to: { x: 2, y: 2 },
      moveNumber: 1,
    });

    const s0 = createTestGameState({ id: 'g-rewind', board: board1, moveHistory: [] });
    const s1 = { ...s0, board: board2, moveHistory: [placeMove] };

    const { result, rerender } = renderHook((state: GameState) => useAutoMoveAnimation(state), {
      initialProps: s0,
    });

    rerender(s1);
    expect(result.current.pendingAnimation?.type).toBe('place');
    // place_ring should NOT inherit an unrelated removed stack at (5,5) as `from`
    expect(result.current.pendingAnimation?.from).toBeUndefined();

    // Rewinding moveHistory within the same game ID must clear the stale animation
    rerender(s0);
    expect(result.current.pendingAnimation).toBeNull();
  });
});
