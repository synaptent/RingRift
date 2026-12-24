/**
 * Safety & correctness regression tests for src/client/hooks/useSandboxAITracking.ts
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { useSandboxAITracking } from '../../../src/client/hooks/useSandboxAITracking';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';

jest.mock('react-hot-toast', () => ({
  toast: {
    error: jest.fn(),
    success: jest.fn(),
  },
}));

jest.mock('../../../src/client/utils/aiServiceAvailability', () => ({
  getSandboxAIServiceAvailable: jest.fn(() => true),
}));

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
