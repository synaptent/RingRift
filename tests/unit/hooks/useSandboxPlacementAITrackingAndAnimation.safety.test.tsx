/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useSandboxAITracking.ts
 * - src/client/hooks/useMoveAnimation.ts
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { useSandboxAITracking } from '../../../src/client/hooks/useSandboxAITracking';
import { useAutoMoveAnimation, useMoveAnimation } from '../../../src/client/hooks/useMoveAnimation';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move, Stack } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState, createTestPlayer } from '../../utils/fixtures';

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
