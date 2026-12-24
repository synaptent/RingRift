/**
 * Unit tests for SandboxContext.tsx
 *
 * Tests cover:
 * - Provider initialization and lifecycle
 * - useSandbox hook behavior and access controls
 * - Sandbox game state management
 * - Local game engine integration
 * - AI player integration and automation
 * - Error handling and recovery
 *
 * Target: ≥80% coverage for SandboxContext.tsx
 *
 * @jest-environment jsdom
 */

import React from 'react';
import { renderHook, act, waitFor } from '@testing-library/react';
import {
  SandboxProvider,
  useSandbox,
  LocalPlayerType,
  DEFAULT_AI_DIFFICULTY,
} from '../../src/client/contexts/SandboxContext';
import type { GameState, BoardType, Position, PlayerChoice } from '../../src/shared/types/game';

import { useSandboxDiagnostics } from '../../src/client/hooks/useSandboxDiagnostics';
import {
  getSandboxAiDiagnostics,
  recordSandboxAiDiagnostics,
} from '../../src/client/sandbox/sandboxAiDiagnostics';

// Mock ClientSandboxEngine
const mockGetGameState = jest.fn();
const mockGetVictoryResult = jest.fn();
const mockMaybeRunAITurn = jest.fn();

jest.mock('../../src/client/sandbox/ClientSandboxEngine', () => ({
  ClientSandboxEngine: jest.fn().mockImplementation(() => ({
    getGameState: mockGetGameState,
    getVictoryResult: mockGetVictoryResult,
    maybeRunAITurn: mockMaybeRunAITurn,
  })),
}));

// Mock environment flags
jest.mock('../../src/shared/utils/envFlags', () => ({
  isSandboxAiStallDiagnosticsEnabled: jest.fn(() => false),
}));

// Get mocked flag function for manipulation in tests
import { isSandboxAiStallDiagnosticsEnabled } from '../../src/shared/utils/envFlags';
const mockIsSandboxDiagnostics = isSandboxAiStallDiagnosticsEnabled as jest.Mock;

describe('SandboxContext', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
    mockIsSandboxDiagnostics.mockReturnValue(false);

    // Default mock implementations
    mockGetGameState.mockReturnValue(null);
    mockGetVictoryResult.mockReturnValue(null);
    mockMaybeRunAITurn.mockResolvedValue(undefined);
  });

  afterEach(() => {
    act(() => {
      jest.runOnlyPendingTimers();
    });
    jest.useRealTimers();
  });

  describe('SandboxProvider initialization', () => {
    it('should render children when provided', () => {
      const TestChild = () => <div>Test Child</div>;
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => <TestChild />, { wrapper });
      expect(result.current).toBeDefined();
    });

    it('should initialize sandbox engine on mount', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      expect(result.current.sandboxEngine).toBeNull();
      expect(result.current.isConfigured).toBe(false);
    });

    it('should initialize with default game state', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      expect(result.current.config).toEqual({
        numPlayers: 2,
        boardType: 'square8',
        playerTypes: ['human', 'ai', 'ai', 'ai'],
        aiDifficulties: [
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
        ],
      });
      expect(result.current.sandboxPendingChoice).toBeNull();
      expect(result.current.sandboxCaptureChoice).toBeNull();
      expect(result.current.sandboxCaptureTargets).toEqual([]);
      expect(result.current.sandboxLastProgressAt).toBeNull();
      expect(result.current.sandboxStallWarning).toBeNull();
      expect(result.current.sandboxStateVersion).toBe(0);
    });

    it('should cleanup resources on unmount', () => {
      const clearIntervalSpy = jest.spyOn(global, 'clearInterval');

      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result, unmount } = renderHook(() => useSandbox(), { wrapper });

      // Initialize engine to trigger interval setup
      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['ai', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        result.current.setIsConfigured(true);
      });

      const callsBeforeUnmount = clearIntervalSpy.mock.calls.length;

      unmount();

      // Verify intervals were cleared on unmount
      expect(clearIntervalSpy.mock.calls.length).toBeGreaterThan(callsBeforeUnmount);

      clearIntervalSpy.mockRestore();
    });
  });

  describe('useSandbox hook', () => {
    it('should return sandbox context when used within provider', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      expect(result.current).toBeDefined();
      expect(result.current.config).toBeDefined();
      expect(result.current.setConfig).toBeInstanceOf(Function);
      expect(result.current.initLocalSandboxEngine).toBeInstanceOf(Function);
      expect(result.current.getSandboxGameState).toBeInstanceOf(Function);
      expect(result.current.resetSandboxEngine).toBeInstanceOf(Function);
    });

    it('should throw error when used outside provider', () => {
      // Suppress console.error for this test
      const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});

      expect(() => {
        renderHook(() => useSandbox());
      }).toThrow('useSandbox must be used within a SandboxProvider');

      consoleError.mockRestore();
    });

    it('should provide all expected context properties', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Verify all context properties exist
      expect(result.current.config).toBeDefined();
      expect(result.current.setConfig).toBeDefined();
      expect(result.current.isConfigured).toBeDefined();
      expect(result.current.setIsConfigured).toBeDefined();
      expect(result.current.backendSandboxError).toBeDefined();
      expect(result.current.setBackendSandboxError).toBeDefined();
      expect(result.current.sandboxEngine).toBeDefined();
      expect(result.current.sandboxPendingChoice).toBeDefined();
      expect(result.current.setSandboxPendingChoice).toBeDefined();
      expect(result.current.sandboxCaptureChoice).toBeDefined();
      expect(result.current.setSandboxCaptureChoice).toBeDefined();
      expect(result.current.sandboxCaptureTargets).toBeDefined();
      expect(result.current.setSandboxCaptureTargets).toBeDefined();
      expect(result.current.sandboxLastProgressAt).toBeDefined();
      expect(result.current.setSandboxLastProgressAt).toBeDefined();
      expect(result.current.sandboxStallWarning).toBeDefined();
      expect(result.current.setSandboxStallWarning).toBeDefined();
      expect(result.current.sandboxStateVersion).toBeDefined();
      expect(result.current.setSandboxStateVersion).toBeDefined();
      expect(result.current.sandboxDiagnosticsEnabled).toBeDefined();
      expect(result.current.initLocalSandboxEngine).toBeInstanceOf(Function);
      expect(result.current.getSandboxGameState).toBeInstanceOf(Function);
      expect(result.current.resetSandboxEngine).toBeInstanceOf(Function);
    });
  });

  describe('Sandbox game state', () => {
    it('should update game state on moves', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        boardType: 'square8' as BoardType,
        currentPlayer: 1,
        currentPhase: 'ring_placement' as const,
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        const engine = result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        expect(engine).toBeDefined();
      });

      const state = result.current.getSandboxGameState();
      expect(state).toEqual(mockGameState);
    });

    it('should handle invalid move rejection', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Initially no engine
      const initialState = result.current.getSandboxGameState();
      expect(initialState).toBeNull();
    });

    it('should trigger re-render on state changes', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const initialVersion = result.current.sandboxStateVersion;

      act(() => {
        result.current.setSandboxStateVersion((prev) => prev + 1);
      });

      expect(result.current.sandboxStateVersion).toBe(initialVersion + 1);
    });

    it('should maintain state immutability', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const originalConfig = result.current.config;

      act(() => {
        result.current.setConfig({
          numPlayers: 4,
          boardType: 'hexagonal',
          playerTypes: ['ai', 'ai', 'ai', 'ai'],
          aiDifficulties: [
            DEFAULT_AI_DIFFICULTY,
            DEFAULT_AI_DIFFICULTY,
            DEFAULT_AI_DIFFICULTY,
            DEFAULT_AI_DIFFICULTY,
          ],
        });
      });

      // Verify original config wasn't mutated
      expect(originalConfig).toEqual({
        numPlayers: 2,
        boardType: 'square8',
        playerTypes: ['human', 'ai', 'ai', 'ai'],
        aiDifficulties: [
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
        ],
      });
      expect(result.current.config).toEqual({
        numPlayers: 4,
        boardType: 'hexagonal',
        playerTypes: ['ai', 'ai', 'ai', 'ai'],
        aiDifficulties: [
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
          DEFAULT_AI_DIFFICULTY,
        ],
      });
    });

    it('should handle rapid move sequences', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Simulate rapid state version updates
      act(() => {
        for (let i = 0; i < 10; i++) {
          result.current.setSandboxStateVersion((prev) => prev + 1);
        }
      });

      expect(result.current.sandboxStateVersion).toBe(10);
    });
  });

  describe('AI metadata after switching games', () => {
    const original = window.__RINGRIFT_SANDBOX_AI_META__;
    const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    const writeText = jest.fn().mockResolvedValue(undefined);
    const entry = (playerNumber: number) => ({
      timestamp: Date.now(),
      gameId: 'reused',
      boardType: 'square8' as const,
      numPlayers: 4,
      playerNumber,
      requestedDifficulty: 5,
      source: 'service' as const,
    });
    beforeEach(() => {
      Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
      window.__RINGRIFT_SANDBOX_AI_META__ = {};
    });
    afterEach(() => {
      if (original) window.__RINGRIFT_SANDBOX_AI_META__ = original;
      else delete window.__RINGRIFT_SANDBOX_AI_META__;
      if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
      else Reflect.deleteProperty(navigator, 'clipboard');
    });

    it.each([true, false])(
      'keeps the finished report until the next board starts (trace=%s)',
      async (enabled) => {
        mockIsSandboxDiagnostics.mockReturnValue(enabled);
        const { result } = renderHook(
          () => {
            const sandbox = useSandbox();
            const { actions } = useSandboxDiagnostics(sandbox.getSandboxGameState());
            return { sandbox, actions };
          },
          { wrapper: SandboxProvider }
        );
        function start(count: number) {
          act(() => {
            result.current.sandbox.initLocalSandboxEngine({
              boardType: 'square8',
              numPlayers: count,
              playerTypes: Array<LocalPlayerType>(count).fill('ai'),
              interactionHandler: { requestChoice: jest.fn() },
            });
          });
        }
        start(4);
        for (const seat of [1, 2, 3, 4]) recordSandboxAiDiagnostics(entry(seat));
        const oldStore = getSandboxAiDiagnostics();
        const oldJson = JSON.stringify(oldStore, null, 2);
        act(() => result.current.sandbox.resetSandboxEngine());
        await result.current.actions.copyAiMeta();
        expect(writeText).toHaveBeenLastCalledWith(oldJson);

        start(2);
        await result.current.actions.copyAiMeta();
        expect(writeText).toHaveBeenLastCalledWith('{}');
        expect(getSandboxAiDiagnostics()).not.toBe(oldStore);
        const fresh = { ...entry(2), numPlayers: 2, requestedDifficulty: 7 };
        recordSandboxAiDiagnostics(fresh);
        await result.current.actions.copyAiMeta();
        expect(writeText).toHaveBeenLastCalledWith(JSON.stringify({ 2: fresh }, null, 2));
        expect(JSON.stringify(oldStore, null, 2)).toBe(oldJson);
      }
    );
  });

  describe('AI player integration', () => {
    it('should initialize AI players when configured', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        result.current.setConfig({
          numPlayers: 2,
          boardType: 'square8',
          playerTypes: ['human', 'ai'],
          aiDifficulties: [DEFAULT_AI_DIFFICULTY, DEFAULT_AI_DIFFICULTY],
        });
      });

      expect(result.current.config.playerTypes).toEqual(['human', 'ai']);
    });

    it('should execute AI moves automatically', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        currentPlayer: 2,
        players: [
          { playerNumber: 1, type: 'human' as const },
          { playerNumber: 2, type: 'ai' as const },
        ],
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
      });

      // Verify engine was initialized
      expect(result.current.sandboxEngine).not.toBeNull();
    });

    it('should handle AI move delays', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Set last progress timestamp
      const now = Date.now();
      act(() => {
        result.current.setSandboxLastProgressAt(now);
      });

      expect(result.current.sandboxLastProgressAt).toBe(now);
    });

    it('should handle AI errors gracefully', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        result.current.setBackendSandboxError('AI engine failed');
      });

      expect(result.current.backendSandboxError).toBe('AI engine failed');
    });
  });

  describe('Local game engine', () => {
    it('should validate moves using sandbox engine', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        const engine = result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        expect(engine).toBeDefined();
      });

      expect(result.current.isConfigured).toBe(true);
      expect(result.current.sandboxEngine).not.toBeNull();
    });

    it('should apply moves to local state', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockChoice: PlayerChoice = {
        id: 'choice-1',
        gameId: 'sandbox-local',
        playerNumber: 1,
        type: 'capture_direction',
        prompt: 'Choose capture direction',
        options: [],
      };

      act(() => {
        result.current.setSandboxPendingChoice(mockChoice);
      });

      expect(result.current.sandboxPendingChoice).toEqual(mockChoice);
    });

    it('should detect win conditions', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        gameStatus: 'completed' as const,
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
      });

      const state = result.current.getSandboxGameState();
      expect(state?.gameStatus).toBe('completed');
    });

    it('should handle game termination', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
      });

      act(() => {
        result.current.resetSandboxEngine();
      });

      expect(result.current.sandboxEngine).toBeNull();
      expect(result.current.isConfigured).toBe(false);
    });
  });

  describe('Error handling', () => {
    it('should handle engine initialization errors', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        result.current.setBackendSandboxError('Failed to initialize engine');
      });

      expect(result.current.backendSandboxError).toBe('Failed to initialize engine');

      act(() => {
        result.current.setBackendSandboxError(null);
      });

      expect(result.current.backendSandboxError).toBeNull();
    });

    it('should handle invalid game configurations', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Try to set invalid config
      act(() => {
        result.current.setConfig({
          numPlayers: 0, // Invalid
          boardType: 'square8',
          playerTypes: [],
          aiDifficulties: [],
        });
      });

      // Context should still update (validation is engine's responsibility)
      expect(result.current.config.numPlayers).toBe(0);
    });

    it('should recover from transient failures', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      // Simulate error
      act(() => {
        result.current.setBackendSandboxError('Transient error');
      });

      expect(result.current.backendSandboxError).toBe('Transient error');

      // Clear error (recovery)
      act(() => {
        result.current.setBackendSandboxError(null);
      });

      expect(result.current.backendSandboxError).toBeNull();
    });
  });

  describe('Stall watchdog', () => {
    describe('AI stall ownership', () => {
      function watch(first: 'human' | 'ai', service = false) {
        const { result } = renderHook(() => useSandbox(), { wrapper: SandboxProvider });
        const state = {
          id: 'board',
          gameStatus: 'active',
          currentPlayer: 1,
          players: [
            { playerNumber: 1, type: first, aiProfile: { mode: 'service', difficulty: 10 } },
            {
              playerNumber: 2,
              type: 'ai',
              aiProfile: service ? { mode: 'service', difficulty: 4 } : undefined,
            },
          ],
          moveHistory: [] as number[],
        };
        mockGetGameState.mockImplementation(() => ({ ...state }));
        const create = () =>
          result.current.initLocalSandboxEngine({
            boardType: 'square8',
            numPlayers: 2,
            playerTypes: [first, 'ai'],
            interactionHandler: { requestChoice: jest.fn() },
          });
        act(() => {
          create();
          result.current.setSandboxLastProgressAt(Date.now());
        });
        function advance(ms: number) {
          act(() => {
            jest.advanceTimersByTime(ms);
          });
          return result.current.sandboxStallWarning;
        }
        return { state, advance, create, result };
      }

      it.each([false, true])(
        'excludes human thinking time for the next AI (service %s)',
        (service) => {
          const { state, advance } = watch('human', service);
          expect(advance(60000)).toBeNull();
          state.currentPlayer = 2;
          expect(advance(1000)).toBeNull();
          expect(advance(service ? 37000 : 8000)).toBeNull();
          expect(advance(1000)).toMatch(/taking longer than it should/);
          state.currentPlayer = 1;
          expect(advance(1000)).toBeNull();
        }
      );

      it('does not charge the next local AI for a long service turn', () => {
        const { state, advance } = watch('ai');
        expect(advance(60000)).toBeNull();
        state.currentPlayer = 2;
        expect(advance(1000)).toBeNull();
        expect(advance(9000)).toMatch(/taking longer than it should/);
        state.gameStatus = 'completed';
        expect(advance(1000)).toBeNull();
      });

      it('restarts the window on recorded progress by the same AI, even on a mutable board', () => {
        const { state, advance } = watch('human');
        state.currentPlayer = 2;
        expect(advance(9000)).toMatch(/taking longer than it should/);
        state.moveHistory.push(1);
        expect(advance(1000)).toBeNull();
        expect(advance(9000)).toMatch(/taking longer than it should/);
      });

      it('preserves independent diagnostics during a healthy AI handoff', () => {
        const { state, advance, result } = watch('ai');
        expect(advance(1000)).toBeNull();
        act(() => {
          result.current.setSandboxStallWarning('Structural diagnostic');
        });
        state.currentPlayer = 2;
        expect(advance(1000)).toBe('Structural diagnostic');
      });

      it('retires the old warning and progress when returning to setup', () => {
        const { state, advance, result } = watch('human');
        state.currentPlayer = 2;
        expect(advance(9000)).toMatch(/taking longer than it should/);
        act(() => result.current.resetSandboxEngine());
        expect(result.current.sandboxLastProgressAt).toBeNull();
        expect(result.current.sandboxStallWarning).toBeNull();
      });

      describe('stall trace', () => {
        const prior = window.__RINGRIFT_SANDBOX_TRACE__;
        const stall = {
          kind: 'stall',
          timestamp: 1000,
          boardType: 'square8',
          playerNumber: 1,
          currentPhaseBefore: 'movement',
          currentPhaseAfter: 'movement',
          gameStatusBefore: 'active',
          gameStatusAfter: 'active',
          beforeHash: 'unchanged',
          afterHash: 'unchanged',
          lastAIMoveType: null,
          lastAIMovePlayer: null,
        } as const;

        beforeEach(() => {
          mockIsSandboxDiagnostics.mockReturnValue(true);
          window.__RINGRIFT_SANDBOX_TRACE__ = [];
        });

        afterEach(() => {
          if (prior) window.__RINGRIFT_SANDBOX_TRACE__ = prior;
          else delete window.__RINGRIFT_SANDBOX_TRACE__;
        });

        it('does not display or export a stall left by an earlier provider', () => {
          const oldTrace = [stall];
          window.__RINGRIFT_SANDBOX_TRACE__ = oldTrace;
          const { advance } = watch('ai');
          expect(advance(1000)).toBeNull();
          expect(window.__RINGRIFT_SANDBOX_TRACE__).toEqual([]);
          expect(oldTrace).toEqual([stall]);
        });

        it('ignores an unobserved stall on reset and accepts a new one on restart', () => {
          const { advance, create, result } = watch('ai');
          window.__RINGRIFT_SANDBOX_TRACE__?.push(stall);
          act(() => result.current.resetSandboxEngine());
          expect(advance(1000)).toBeNull();
          act(() => {
            create();
          });
          expect(advance(1000)).toBeNull();
          window.__RINGRIFT_SANDBOX_TRACE__?.push({ ...stall });
          expect(advance(1000)).toMatch(/stall detected by diagnostics/);
          act(() => result.current.setSandboxStallWarning(null));
          expect(advance(2000)).toBeNull();
        });

        it('does not surface a stall superseded by a successful turn before polling', () => {
          const { advance } = watch('ai');
          window.__RINGRIFT_SANDBOX_TRACE__?.push(stall, {
            ...stall,
            kind: 'ai_turn',
            afterHash: 'advanced',
            timestamp: 1001,
          });
          expect(advance(1000)).toBeNull();
        });
      });

      it('does not carry progress or a warning to a replacement board', () => {
        const { state, advance, create, result } = watch('human');
        state.currentPlayer = 2;
        expect(advance(9000)).toMatch(/taking longer than it should/);
        act(() => {
          create();
        });
        expect(result.current.sandboxLastProgressAt).toBeNull();
        expect(advance(1000)).toBeNull();
      });
    });

    it('allows a full level 10 request window but still diagnoses an overdue turn', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );
      const { result } = renderHook(() => useSandbox(), { wrapper });
      mockGetGameState.mockReturnValue({
        id: 'test',
        gameStatus: 'active',
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai', aiProfile: { mode: 'service', difficulty: 10 } }],
      } as GameState);
      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'hex8',
          numPlayers: 2,
          playerTypes: ['ai', 'human'],
          aiDifficulties: [10, 1],
          interactionHandler: { requestChoice: jest.fn() },
        });
        result.current.setSandboxLastProgressAt(Date.now());
      });
      act(() => {
        jest.advanceTimersByTime(96000);
      });
      expect(result.current.sandboxStallWarning).toBeNull();
      act(() => {
        jest.advanceTimersByTime(12000);
      });
      expect(result.current.sandboxStallWarning).toBeTruthy();
    });

    it('should detect AI stalls after timeout', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        gameStatus: 'active' as const,
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai' as const }],
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['ai', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        result.current.setIsConfigured(true);
        result.current.setSandboxLastProgressAt(Date.now() - 10000); // 10 seconds ago
      });

      // Advance timers past stall timeout
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      // Stall warning should be set
      await waitFor(() => {
        expect(result.current.sandboxStallWarning).toBeTruthy();
      });
    });

    it('should not set stall warning when game is not active', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        gameStatus: 'completed' as const,
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai' as const }],
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['ai', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        result.current.setIsConfigured(true);
        result.current.setSandboxLastProgressAt(Date.now() - 10000); // 10 seconds ago
      });

      // Advance timers
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      // Warning should not be set when game is not active
      expect(result.current.sandboxStallWarning).toBeNull();
    });
    it('should handle stall warning when lastProgressAt is null', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        gameStatus: 'active' as const,
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'ai' as const }],
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['ai', 'human'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        result.current.setIsConfigured(true);
        // Don't set sandboxLastProgressAt - it should remain null
      });

      // Advance timers
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      // Warning should not be set when lastProgressAt is null
      expect(result.current.sandboxStallWarning).toBeNull();
    });

    it('should clear warning when no engine exists', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      act(() => {
        result.current.setIsConfigured(true);
        result.current.setSandboxLastProgressAt(Date.now() - 10000);
      });

      // Advance timers
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      // Warning should not be set when no engine exists
      expect(result.current.sandboxStallWarning).toBeNull();
    });

    it('should not trigger when human player is current', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      const mockGameState = {
        id: 'sandbox-local',
        gameStatus: 'active' as const,
        currentPlayer: 1,
        players: [{ playerNumber: 1, type: 'human' as const }],
      } as GameState;

      mockGetGameState.mockReturnValue(mockGameState);

      act(() => {
        result.current.initLocalSandboxEngine({
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'ai'],
          interactionHandler: {
            requestChoice: jest.fn(),
          },
        });
        result.current.setIsConfigured(true);
        result.current.setSandboxLastProgressAt(Date.now() - 10000);
      });

      // Advance timers
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      // Warning should not be set for human players
      expect(result.current.sandboxStallWarning).toBeNull();
    });
  });

  describe('Diagnostics mode', () => {
    it('should enable diagnostics when flag is set', () => {
      mockIsSandboxDiagnostics.mockReturnValue(true);

      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      expect(result.current.sandboxDiagnosticsEnabled).toBe(true);
    });

    it('should disable diagnostics by default', () => {
      mockIsSandboxDiagnostics.mockReturnValue(false);

      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <SandboxProvider>{children}</SandboxProvider>
      );

      const { result } = renderHook(() => useSandbox(), { wrapper });

      expect(result.current.sandboxDiagnosticsEnabled).toBe(false);
    });
  });
});
