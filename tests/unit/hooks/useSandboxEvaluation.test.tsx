import { renderHook, act, waitFor } from '@testing-library/react';
import { useSandboxEvaluation } from '../../../src/client/hooks/useSandboxEvaluation';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

// Mock fetch globally
const mockFetch = jest.fn();
global.fetch = mockFetch;

// Hook under test has no timers: flush queued promise callbacks instead of sleeping on the real clock.
const flushMicrotasks = async (): Promise<void> => {
  for (let i = 0; i < 20; i++) {
    await Promise.resolve();
  }
};

describe('useSandboxEvaluation', () => {
  // Create mock engine
  const createMockEngine = (overrides: Partial<ClientSandboxEngine> = {}): ClientSandboxEngine =>
    ({
      getGameState: jest.fn().mockReturnValue({
        gameId: 'test-game-id',
        currentPlayer: 1,
        moveHistory: [{ type: 'place_ring' }, { type: 'move' }],
        gameStatus: 'active',
      }),
      getSerializedState: jest.fn().mockReturnValue({
        gameId: 'test-game-id',
        boardType: 'square8',
        players: [],
        board: { type: 'square8', cells: {} },
      }),
      ...overrides,
    }) as unknown as ClientSandboxEngine;

  beforeEach(() => {
    jest.clearAllMocks();
    mockFetch.mockReset();
  });

  describe('initial state', () => {
    it('returns correct default state with no engine', () => {
      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: null,
          developerToolsEnabled: false,
        })
      );

      expect(result.current.evaluationHistory).toEqual([]);
      expect(result.current.evaluationError).toBeNull();
      expect(result.current.isEvaluating).toBe(false);
      expect(typeof result.current.requestEvaluation).toBe('function');
      expect(typeof result.current.clearHistory).toBe('function');
    });

    it('returns correct default state with engine', () => {
      const mockEngine = createMockEngine();

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      expect(result.current.evaluationHistory).toEqual([]);
      expect(result.current.evaluationError).toBeNull();
      expect(result.current.isEvaluating).toBe(false);
    });
  });

  it('says that the 10x10 board has no estimate, and sends nothing', async () => {
    const state = { boardType: 'square10', moveHistory: [{ type: 'place_ring' }] };
    const engine = createMockEngine({ getGameState: jest.fn().mockReturnValue(state) });
    const { result } = renderHook(() =>
      useSandboxEvaluation({ engine, developerToolsEnabled: true })
    );
    await act(flushMicrotasks);
    await act(() => result.current.requestEvaluation());
    expect(mockFetch).not.toHaveBeenCalled();
    expect(result.current.evaluationError).toMatch(/no estimate for this board/);
    expect(result.current.isEvaluating).toBe(false);
  });

  describe('requestEvaluation', () => {
    it('does nothing when engine is null', async () => {
      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: null,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(mockFetch).not.toHaveBeenCalled();
      expect(result.current.isEvaluating).toBe(false);
    });

    it('makes API call with serialized state', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: () =>
          Promise.resolve({
            gameId: 'test-game-id',
            moveNumber: 2,
            playerNumber: 1,
            evaluation: 0.5,
            breakdown: { material: 0.3, position: 0.2 },
            timestamp: Date.now(),
          }),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(mockFetch).toHaveBeenCalledWith('/api/games/sandbox/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: expect.any(String),
      });

      // Verify serialized state was sent
      const callBody = JSON.parse(mockFetch.mock.calls[0][1].body);
      expect(callBody.state).toBeDefined();
      expect(callBody.state.gameId).toBe('test-game-id');
    });

    it('adds successful evaluation to history', async () => {
      const mockEngine = createMockEngine();
      const evalData = {
        gameId: 'test-game-id',
        moveNumber: 2,
        playerNumber: 1,
        evaluation: 0.5,
        breakdown: { material: 0.3 },
        timestamp: Date.now(),
      };

      mockFetch.mockResolvedValueOnce({
        ok: true,
        json: () => Promise.resolve(evalData),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      expect(result.current.evaluationHistory).toHaveLength(0);

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationHistory).toHaveLength(1);
      expect(result.current.evaluationHistory[0]).toEqual(evalData);
    });

    it('sets isEvaluating during request', async () => {
      const mockEngine = createMockEngine();
      let resolvePromise: (value: unknown) => void;
      const fetchPromise = new Promise((resolve) => {
        resolvePromise = resolve;
      });

      mockFetch.mockReturnValueOnce(fetchPromise);

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      expect(result.current.isEvaluating).toBe(false);

      // Start evaluation
      let evalPromise: Promise<void>;
      act(() => {
        evalPromise = result.current.requestEvaluation();
      });

      // Should be evaluating now
      expect(result.current.isEvaluating).toBe(true);

      // Resolve the fetch
      await act(async () => {
        resolvePromise!({
          ok: true,
          json: () => Promise.resolve({ evaluation: 0.5 }),
        });
        await evalPromise;
      });

      expect(result.current.isEvaluating).toBe(false);
    });
  });

  describe('error handling', () => {
    it('sets error message on 404 response', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValueOnce({
        ok: false,
        status: 404,
        json: () => Promise.resolve({ error: 'Not found' }),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationError).toContain('AI evaluation is not enabled');
      expect(result.current.evaluationHistory).toHaveLength(0);
    });

    it('sets error message on 503 response', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValueOnce({
        ok: false,
        status: 503,
        json: () => Promise.resolve({ error: 'Service unavailable' }),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationError).toContain('AI evaluation service is unavailable');
    });

    it('sets error message on network failure', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockRejectedValueOnce(new Error('Network error'));

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationError).toContain('Sandbox evaluation failed');
      expect(result.current.evaluationError).toContain('Network error');
    });

    it('handles non-JSON error response', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValueOnce({
        ok: false,
        status: 500,
        json: () => Promise.reject(new Error('Not JSON')),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationError).toContain('HTTP 500');
    });
  });

  describe('clearHistory', () => {
    it('clears evaluation history', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValue({
        ok: true,
        json: () =>
          Promise.resolve({
            gameId: 'test',
            moveNumber: 1,
            playerNumber: 1,
            evaluation: 0.5,
            breakdown: {},
            timestamp: Date.now(),
          }),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      // Add some evaluations
      await act(async () => {
        await result.current.requestEvaluation();
      });
      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationHistory).toHaveLength(2);

      // Clear history
      act(() => {
        result.current.clearHistory();
      });

      expect(result.current.evaluationHistory).toHaveLength(0);
    });

    it('clears error when clearing history', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockRejectedValueOnce(new Error('Failed'));

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      // Trigger an error
      await act(async () => {
        await result.current.requestEvaluation();
      });

      expect(result.current.evaluationError).not.toBeNull();

      // Clear history should also clear error
      act(() => {
        result.current.clearHistory();
      });

      expect(result.current.evaluationError).toBeNull();
    });
  });

  describe('engine change', () => {
    it('clears history when engine changes', async () => {
      const mockEngine1 = createMockEngine();
      const mockEngine2 = createMockEngine();

      mockFetch.mockResolvedValue({
        ok: true,
        json: () =>
          Promise.resolve({
            gameId: 'test',
            moveNumber: 1,
            playerNumber: 1,
            evaluation: 0.5,
            breakdown: {},
            timestamp: Date.now(),
          }),
      });

      const { result, rerender } = renderHook(
        ({ engine }) =>
          useSandboxEvaluation({
            engine,
            developerToolsEnabled: false,
          }),
        { initialProps: { engine: mockEngine1 } }
      );

      // Add an evaluation with first engine
      await act(async () => {
        await result.current.requestEvaluation();
      });

      // Verify evaluation was added
      expect(result.current.evaluationHistory.length).toBeGreaterThan(0);

      // Change engine
      rerender({ engine: mockEngine2 });

      // History should be cleared by the engine change effect
      expect(result.current.evaluationHistory).toHaveLength(0);
    });
  });

  describe('evaluation request lifecycle', () => {
    function view(engine = createMockEngine()) {
      const initialProps = {
        engine: engine as ClientSandboxEngine | null,
        developerToolsEnabled: false,
      };
      return renderHook(useSandboxEvaluation, { initialProps });
    }
    function pending(request: () => Promise<void>) {
      let finish!: (value: unknown) => void;
      mockFetch.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      );
      let done: Promise<void>;
      act(() => {
        done = request();
      });
      return async (moveNumber: number | null) => {
        await act(async () => {
          finish(
            moveNumber === null
              ? { ok: false, status: 503, json: async () => ({ error: 'Old failure' }) }
              : { ok: true, json: async () => ({ moveNumber }) }
          );
          await done;
        });
      };
    }

    it.each(['replace', 'remove', 'clear'] as const)(
      'drops a late score after %s',
      async (change) => {
        const { result, rerender } = view();
        const finish = pending(result.current.requestEvaluation);
        if (change === 'clear') act(() => result.current.clearHistory());
        else
          rerender({
            engine: change === 'replace' ? createMockEngine() : null,
            developerToolsEnabled: false,
          });
        const busy = result.current.isEvaluating;
        await finish(1);
        expect(result.current.evaluationHistory).toEqual([]);
        expect(busy).toBe(false);
      }
    );

    it('ignores failures after returning to the same engine', async () => {
      const engine = createMockEngine();
      const { result, rerender } = view(engine);
      const finish = pending(result.current.requestEvaluation);
      rerender({ engine: null, developerToolsEnabled: false });
      rerender({ engine, developerToolsEnabled: false });
      await finish(null);
      expect(result.current.evaluationError).toBeNull();
    });

    it('keeps loading while the newer evaluation is pending', async () => {
      const { result } = view();
      const older = pending(result.current.requestEvaluation);
      const newer = pending(result.current.requestEvaluation);
      await older(1);
      expect(result.current.isEvaluating).toBe(true);
      await newer(2);
      expect(result.current.isEvaluating).toBe(false);
      expect(result.current.evaluationHistory).toEqual([{ moveNumber: 1 }, { moveNumber: 2 }]);
    });

    it('shows scores in request order even when responses arrive backwards', async () => {
      const { result } = view();
      const older = pending(result.current.requestEvaluation);
      const newer = pending(result.current.requestEvaluation);
      await newer(2);
      expect(result.current.evaluationHistory).toEqual([{ moveNumber: 2 }]);
      expect(result.current.isEvaluating).toBe(false);
      await older(1);
      expect(result.current.evaluationHistory).toEqual([{ moveNumber: 1 }, { moveNumber: 2 }]);
    });

    it('does not display an old error over a newer score', async () => {
      const { result } = view();
      const older = pending(result.current.requestEvaluation);
      const newer = pending(result.current.requestEvaluation);
      await newer(2);
      await older(null);
      expect(result.current.evaluationError).toBeNull();
    });

    it('discards responses cleared while decoding their body', async () => {
      const { result } = view();
      let resolveBody!: (data: unknown) => void;
      const body = new Promise((resolve) => {
        resolveBody = resolve;
      });
      const json = jest.fn(() => body);
      mockFetch.mockResolvedValueOnce({ ok: true, json });
      let done: Promise<void>;
      await act(async () => {
        done = result.current.requestEvaluation();
      });
      expect(json).toHaveBeenCalled();
      act(() => result.current.clearHistory());
      await act(async () => {
        resolveBody({ moveNumber: 3 });
        await done;
      });
      expect(result.current.evaluationHistory).toEqual([]);
    });

    it('does not let old controls request or clear the replacement engine', async () => {
      const { result, rerender } = view();
      const old = result.current;
      rerender({ engine: createMockEngine(), developerToolsEnabled: false });
      await pending(result.current.requestEvaluation)(2);
      mockFetch.mockResolvedValueOnce({ ok: true, json: async () => ({ moveNumber: 1 }) });
      await act(async () => {
        old.clearHistory();
        await old.requestEvaluation();
      });
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(result.current.evaluationHistory).toEqual([{ moveNumber: 2 }]);
    });

    it('hides existing scores immediately when the evaluation source changes', async () => {
      const engine = createMockEngine();
      const counts: number[] = [];
      const { result, rerender } = renderHook(
        (evaluationEndpoint: string) => {
          const evaluation = useSandboxEvaluation({
            engine,
            developerToolsEnabled: false,
            evaluationEndpoint,
          });
          counts.push(evaluation.evaluationHistory.length);
          return evaluation;
        },
        { initialProps: '/one' }
      );
      await pending(result.current.requestEvaluation)(1);
      expect(result.current.evaluationHistory).toHaveLength(1);
      counts.length = 0;
      rerender('/two');
      expect(counts[0]).toBe(0);
      expect(result.current.evaluationHistory).toEqual([]);
    });

    it('does not request the same move again when history is cleared during auto-evaluation', async () => {
      const getGameState = jest.fn().mockImplementation(() => ({ id: 'room', moveHistory: [{}] }));
      const engine = createMockEngine({ getGameState });
      mockFetch.mockImplementation(async () => ({
        ok: true,
        json: async () => ({ moveNumber: 1 }),
      }));
      const { result, rerender } = renderHook(() =>
        useSandboxEvaluation({ engine, developerToolsEnabled: true })
      );
      await act(async () => {
        result.current.clearHistory();
      });
      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(result.current.evaluationHistory).toEqual([]);
      getGameState.mockReturnValue({ id: 'room', moveHistory: [{}, {}] });
      await act(async () => {
        rerender();
      });
      expect(mockFetch).toHaveBeenCalledTimes(2);
    });

    it('invalidates controls after unmount', async () => {
      const { result, unmount } = view();
      const old = result.current;
      unmount();
      mockFetch.mockResolvedValueOnce({ ok: true, json: async () => ({ moveNumber: 1 }) });
      await old.requestEvaluation();
      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  describe('auto-evaluation', () => {
    it('does not auto-evaluate when developerToolsEnabled is false', async () => {
      const mockEngine = createMockEngine();

      renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: false,
        })
      );

      // Wait a bit to ensure no auto-evaluation happens
      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockFetch).not.toHaveBeenCalled();
    });

    it('auto-evaluates when developerToolsEnabled is true and moves exist', async () => {
      const mockEngine = createMockEngine();
      mockFetch.mockResolvedValue({
        ok: true,
        json: () =>
          Promise.resolve({
            gameId: 'test',
            moveNumber: 2,
            playerNumber: 1,
            evaluation: 0.5,
            breakdown: {},
            timestamp: Date.now(),
          }),
      });

      const { result } = renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: true,
        })
      );

      // Wait for auto-evaluation effect to complete
      await waitFor(() => {
        expect(result.current.evaluationHistory.length).toBeGreaterThan(0);
      });

      expect(mockFetch).toHaveBeenCalled();
    });

    it('skips auto-evaluation in replay mode', async () => {
      const mockEngine = createMockEngine();

      renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: true,
          isInReplayMode: true,
        })
      );

      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockFetch).not.toHaveBeenCalled();
    });

    it('skips auto-evaluation in history viewing mode', async () => {
      const mockEngine = createMockEngine();

      renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: true,
          isViewingHistory: true,
        })
      );

      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockFetch).not.toHaveBeenCalled();
    });

    it('skips auto-evaluation when no moves in history', async () => {
      const mockEngine = createMockEngine({
        getGameState: jest.fn().mockReturnValue({
          gameId: 'test',
          currentPlayer: 1,
          moveHistory: [], // Empty move history
          gameStatus: 'active',
        }),
      });

      renderHook(() =>
        useSandboxEvaluation({
          engine: mockEngine,
          developerToolsEnabled: true,
        })
      );

      await act(async () => {
        await flushMicrotasks();
      });

      expect(mockFetch).not.toHaveBeenCalled();
    });
  });

  describe('callback stability', () => {
    it('requestEvaluation and clearHistory have stable references', () => {
      // Use null engine to avoid auto-evaluation effect and engine change issues
      const { result, rerender } = renderHook(() =>
        useSandboxEvaluation({
          engine: null,
          developerToolsEnabled: false,
        })
      );

      // Ensure result.current is valid
      expect(result.current).not.toBeNull();

      const requestEvaluation1 = result.current.requestEvaluation;
      const clearHistory1 = result.current.clearHistory;

      rerender();

      // Callbacks should maintain reference stability
      expect(result.current.requestEvaluation).toBe(requestEvaluation1);
      expect(result.current.clearHistory).toBe(clearHistory1);
    });
  });
});
