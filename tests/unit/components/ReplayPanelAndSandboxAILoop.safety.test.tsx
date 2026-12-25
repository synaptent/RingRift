/**
 * Safety & correctness regression tests for:
 * - src/client/hooks/useSandboxAILoop.ts
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { useSandboxAILoop } from '../../../src/client/hooks/useSandboxAILoop';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

let mockSandboxEngine: ClientSandboxEngine | null = null;
const mockSetLastProgress = jest.fn();
const mockSetStallWarning = jest.fn();
const mockSetStateVersion = jest.fn();

jest.mock('../../../src/client/contexts/SandboxContext', () => ({
  useSandbox: () => ({
    sandboxEngine: mockSandboxEngine,
    setSandboxLastProgressAt: mockSetLastProgress,
    setSandboxStallWarning: mockSetStallWarning,
    setSandboxStateVersion: mockSetStateVersion,
  }),
}));

jest.mock('../../../src/client/utils/freezeDebugger', () => ({
  FreezeDebugger: {
    beforeAITurn: jest.fn(),
    afterAITurn: jest.fn(),
  },
}));

describe('useSandboxAILoop safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('clears pending inter-move delay timer immediately on unmount instead of leaving dangling timers', async () => {
    const clearTimeoutSpy = jest.spyOn(window, 'clearTimeout');
    let turnCount = 0;
    const mockEngine = {
      getGameState: () => ({
        gameStatus: 'active',
        boardType: 'square8',
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai' }],
        board: { stacks: new Map(), markers: new Map() },
      }),
      maybeRunAITurn: jest.fn(async () => {
        turnCount += 1;
      }),
      cancelPendingAI: jest.fn(),
    } as unknown as ClientSandboxEngine;
    mockSandboxEngine = mockEngine;

    const { result, unmount } = renderHook(() =>
      useSandboxAILoop({ setSelected: jest.fn(), setValidTargets: jest.fn() })
    );

    const loopPromise = result.current.runSandboxAiTurnLoop(mockEngine);

    // Let yieldToBrowser (setTimeout 0) fire and maybeRunAITurn resolve so we enter baseDelay sleep
    await act(async () => {
      jest.advanceTimersByTime(10);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(turnCount).toBe(1);
    const timersBeforeUnmount = jest.getTimerCount();
    expect(timersBeforeUnmount).toBeGreaterThan(0);

    unmount();

    // Unmount should immediately cancel the active inter-move delay timer and settle loopPromise!
    expect(jest.getTimerCount()).toBe(timersBeforeUnmount - 1);
    expect(clearTimeoutSpy).toHaveBeenCalled();
    await act(async () => {
      await loopPromise;
    });
    clearTimeoutSpy.mockRestore();
  });
});
