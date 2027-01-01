/**
 * Unit tests for GameContext.tsx
 *
 * Tests cover:
 * - Provider initialization and lifecycle
 * - useGame hook behavior and access controls
 * - Game state management and updates
 * - WebSocket connection integration
 * - Error handling and recovery
 *
 * Target: ≥80% coverage for GameContext.tsx
 *
 * @jest-environment jsdom
 */

import React from 'react';
import '@testing-library/jest-dom';
import { render, renderHook, act, waitFor, screen } from '@testing-library/react';
import { ChoiceDialog } from '../../src/client/components/ChoiceDialog';
import { useBackendDecisionUI } from '../../src/client/hooks/useBackendDecisionUI';
import { EvaluationPanel } from '../../src/client/components/EvaluationPanel';
import { useAutoAdvancePhases } from '../../src/client/hooks/useAutoAdvancePhases';
import { useChatMessages } from '../../src/client/hooks/useGameActions';
import { useBackendChat } from '../../src/client/hooks/useBackendChat';
import { GameProvider, useGame } from '../../src/client/contexts/GameContext';
import type { GameEventHandlers, ConnectionStatus } from '../../src/client/domain/GameAPI';
import type { GameStateUpdateMessage, GameOverMessage } from '../../src/shared/types/websocket';
import type { GameState, Move, PlayerChoice } from '../../src/shared/types/game';
import { fingerprintGameState } from '../../src/shared/engine/core';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { SAMPLE_HEX8_RGN } from '../../src/client/components/NotationImportDialog';
import {
  createTestGameState,
  getConfiguredTotalRingsInPlay,
  inferTotalRingsInPlay,
} from '../utils/fixtures';

// Mock dependencies
const mockConnect = jest.fn();
const mockDisconnect = jest.fn();
const mockSubmitMove = jest.fn();
const mockSubmitMoveById = jest.fn();
const mockRespondToChoice = jest.fn();
const mockRespondToAIFallback = jest.fn();
const mockSendChatMessage = jest.fn();
const mockRequestRematch = jest.fn();
const mockRespondToRematch = jest.fn();

let capturedHandlers: GameEventHandlers | null = null;
let mockConnectionStatus: ConnectionStatus = 'disconnected';

jest.mock('../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));

// Mock SocketGameConnection
jest.mock('../../src/client/services/GameConnection', () => ({
  SocketGameConnection: jest.fn().mockImplementation((handlers: GameEventHandlers) => {
    capturedHandlers = handlers;
    return {
      connect: mockConnect,
      disconnect: mockDisconnect,
      submitMove: mockSubmitMove,
      submitMoveById: mockSubmitMoveById,
      respondToChoice: mockRespondToChoice,
      respondToAIFallback: mockRespondToAIFallback,
      sendChatMessage: mockSendChatMessage,
      requestRematch: mockRequestRematch,
      respondToRematch: mockRespondToRematch,
      gameId: null,
      get status() {
        return mockConnectionStatus;
      },
    };
  }),
}));

// Mock react-hot-toast
jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn(), remove: jest.fn() }),
}));

// Get reference to mocked toast for assertions
import { toast as mockToast } from 'react-hot-toast';
import { ServerUnreachableError } from '../../src/client/services/socketSession';

// Mock error reporting
jest.mock('../../src/client/utils/errorReporting', () => ({
  reportClientError: jest.fn(),
  isErrorReportingEnabled: jest.fn(() => false),
  extractErrorMessage: jest.fn((error: any, fallback: string) => error?.message || fallback),
}));

function createMockGameState(overrides: Partial<GameState> = {}): GameState {
  const board =
    overrides.board ??
    ({
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8' as const,
    } as const);
  const players = overrides.players ?? [];
  const maxPlayers = overrides.maxPlayers ?? 2;
  const boardType = overrides.boardType ?? 'square8';
  const totalRingsInPlay =
    players.length > 0
      ? inferTotalRingsInPlay(players, board)
      : getConfiguredTotalRingsInPlay(boardType, maxPlayers);

  return {
    id: 'game-123',
    boardType,
    currentPlayer: 1,
    currentPhase: 'ring_placement',
    players,
    board,
    moveHistory: [],
    history: [],
    timeControl: { initialTime: 600, increment: 0, type: 'blitz' },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers,
    totalRingsInPlay,
    totalRingsEliminated: 0,
    victoryThreshold: 5,
    territoryVictoryThreshold: 32,
    ...overrides,
  } as GameState;
}

describe('GameContext', () => {
  function lineOption(moveId = 'line-1') {
    return {
      lineId: 'row',
      moveId,
      markerPositions: [0, 1, 2, 3].map((x) => ({ x, y: 0 })),
    };
  }

  beforeEach(() => {
    jest.clearAllMocks();
    capturedHandlers = null;
    mockConnect.mockResolvedValue(undefined);
  });

  describe('GameProvider initialization', () => {
    it('should render children when provided', () => {
      const TestChild = () => <div>Test Child</div>;
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => <TestChild />, { wrapper });
      expect(result.current).toBeDefined();
    });

    it('should establish WebSocket connection on mount', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      expect(mockConnect).toHaveBeenCalledWith('game-123');
    });

    it('should initialize with null game state', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      expect(result.current.gameState).toBeNull();
      expect(result.current.gameId).toBeNull();
      expect(result.current.victoryState).toBeNull();
      expect(result.current.error).toBeNull();
    });

    it('should cleanup WebSocket connection on unmount', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result, unmount } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      unmount();

      expect(mockDisconnect).toHaveBeenCalled();
    });
  });

  describe('useGame hook', () => {
    it('should return game context when used within provider', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      expect(result.current).toBeDefined();
      expect(result.current.connectToGame).toBeDefined();
      expect(result.current.disconnect).toBeDefined();
      expect(result.current.submitMove).toBeDefined();
      expect(result.current.submitMoveById).toBeDefined();
    });

    it('should throw error when used outside provider', () => {
      // Suppress console.error for this test
      const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});

      expect(() => {
        renderHook(() => useGame());
      }).toThrow('useGame must be used within a GameProvider');

      consoleError.mockRestore();
    });

    it('should provide all expected context properties', () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      // Verify all context properties exist
      expect(result.current.gameId).toBeDefined();
      expect(result.current.gameState).toBeDefined();
      expect(result.current.validMoves).toBeDefined();
      expect(result.current.isConnecting).toBeDefined();
      expect(result.current.error).toBeDefined();
      expect(result.current.victoryState).toBeDefined();
      expect(result.current.pendingChoice).toBeDefined();
      expect(result.current.choiceDeadline).toBeDefined();
      expect(result.current.chatMessages).toBeDefined();
      expect(result.current.connectionStatus).toBeDefined();
      expect(result.current.lastHeartbeatAt).toBeDefined();
      expect(result.current.connectToGame).toBeInstanceOf(Function);
      expect(result.current.disconnect).toBeInstanceOf(Function);
      expect(result.current.respondToChoice).toBeInstanceOf(Function);
      expect(result.current.submitMove).toBeInstanceOf(Function);
      expect(result.current.submitMoveById).toBeInstanceOf(Function);
      expect(result.current.sendChatMessage).toBeInstanceOf(Function);
    });
  });

  describe('Game state updates', () => {
    it('should update game state when WebSocket message received', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const mockGameState = createMockGameState({
        players: [
          {
            id: 'user1',
            username: 'Player1',
            type: 'human' as const,
            playerNumber: 1,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
          {
            id: 'user2',
            username: 'Player2',
            type: 'human' as const,
            playerNumber: 2,
            isReady: true,
            timeRemaining: 600,
            ringsInHand: 5,
            eliminatedRings: 0,
            territorySpaces: 0,
          },
        ],
      });

      const gameStatePayload: GameStateUpdateMessage = {
        type: 'game_update',
        data: {
          gameId: 'game-123',
          gameState: mockGameState as any,
          validMoves: [],
        },
        timestamp: new Date().toISOString(),
      };

      act(() => {
        capturedHandlers?.onGameState(gameStatePayload);
      });

      await waitFor(() => {
        expect(result.current.gameState).not.toBeNull();
        expect(result.current.gameState?.id).toBe('game-123');
        expect(result.current.gameId).toBe('game-123');
      });
    });

    it('counts the server’s own checks as signs of life once a board is shown', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );
      const { result } = renderHook(() => useGame(), { wrapper });
      await act(async () => {
        await result.current.connectToGame('game-123');
      });
      const now = jest.spyOn(Date, 'now');
      try {
        now.mockReturnValue(1_000);
        act(() => capturedHandlers?.onHeartbeat?.());
        expect(result.current.lastHeartbeatAt).toBeNull();

        act(() =>
          capturedHandlers?.onGameState({
            type: 'game_update',
            data: {
              gameId: 'game-123',
              gameState: createMockGameState({ id: 'game-123' }),
              validMoves: [],
            },
            timestamp: new Date(0).toISOString(),
          } as unknown as GameStateUpdateMessage)
        );
        expect(result.current.lastHeartbeatAt).toBe(1_000);

        now.mockReturnValue(26_000);
        act(() => capturedHandlers?.onHeartbeat?.());
        expect(result.current.lastHeartbeatAt).toBe(26_000);

        act(() => capturedHandlers?.onDisconnect('ping timeout'));
        expect(result.current.lastHeartbeatAt).toBeNull();
      } finally {
        now.mockRestore();
      }
    });

    it('should handle null game state updates', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Send invalid payload with missing data
      act(() => {
        capturedHandlers?.onGameState({} as GameStateUpdateMessage);
      });

      // State should remain null since payload was invalid
      expect(result.current.gameState).toBeNull();
    });

    it('should trigger re-render when game state changes', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const originalGameState = result.current.gameState;

      const mockGameState = createMockGameState({
        currentPlayer: 2,
        currentPhase: 'movement' as const,
        players: [],
      });

      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: { gameId: 'game-123', gameState: mockGameState as any, validMoves: [] },
          timestamp: new Date().toISOString(),
        });
      });

      await waitFor(() => {
        expect(result.current.gameState).not.toBe(originalGameState);
        expect(result.current.gameState?.currentPlayer).toBe(2);
      });
    });

    it('should maintain game state immutability', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const mockGameState = createMockGameState({
        currentPlayer: 1,
        currentPhase: 'ring_placement' as const,
        players: [],
      });

      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: { gameId: 'game-123', gameState: mockGameState as any, validMoves: [] },
          timestamp: new Date().toISOString(),
        });
      });

      const firstState = result.current.gameState;

      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: { ...mockGameState, currentPlayer: 2 } as any,
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      // Verify original state wasn't mutated
      expect(firstState?.currentPlayer).toBe(1);
      expect(result.current.gameState?.currentPlayer).toBe(2);
    });

    it('should handle rapid successive state updates', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Send multiple rapid updates
      for (let i = 1; i <= 5; i++) {
        act(() => {
          capturedHandlers?.onGameState({
            type: 'game_update',
            data: {
              gameId: 'game-123',
              gameState: createMockGameState({
                currentPlayer: i % 2 === 0 ? 2 : 1,
                currentPhase: 'movement' as const,
                players: [],
                moveHistory: new Array(i),
              }) as any,
              validMoves: [],
            },
            timestamp: new Date().toISOString(),
          });
        });
      }

      // Should have the last update
      await waitFor(() => {
        expect(result.current.gameState?.moveHistory).toHaveLength(5);
      });
    });
  });

  describe('requested game lifecycle', () => {
    const timestamp = '2026-01-01T00:00:00Z';
    const snapshot = (gameId: string) =>
      capturedHandlers?.onGameState({
        type: 'game_update',
        data: { gameId, gameState: createMockGameState({ id: gameId }), validMoves: [] },
        timestamp,
      });
    describe('offline chat', () => {
      it('retains the exact draft on refusal and clears only after a manual retry succeeds', async () => {
        const { result } = renderHook(
          () => {
            const game = useGame();
            const { messages, sendMessage } = useChatMessages();
            return { game, chat: useBackendChat(messages, sendMessage) };
          },
          { wrapper: GameProvider }
        );
        await act(async () => result.current.game.connectToGame('a'));
        act(() => snapshot('a'));
        const event = { preventDefault: jest.fn() } as unknown as React.FormEvent;
        const draft = '  hello again  ';
        act(() => result.current.chat.setChatInput(draft));
        mockSendChatMessage.mockReturnValueOnce(false);
        act(() => result.current.chat.handleSubmit(event));
        expect(result.current.chat.chatInput).toBe(draft);
        expect(mockToast.error).toHaveBeenCalledWith(
          expect.stringContaining('Reconnect'),
          expect.anything()
        );
        act(() => snapshot('a'));
        expect(mockSendChatMessage).toHaveBeenCalledTimes(1);
        expect(result.current.chat.chatInput).toBe(draft);
        mockSendChatMessage.mockReturnValueOnce(true);
        act(() => result.current.chat.handleSubmit(event));
        expect(mockSendChatMessage).toHaveBeenCalledTimes(2);
        expect(mockSendChatMessage).toHaveBeenLastCalledWith('hello again');
        expect(result.current.chat.chatInput).toBe('');
      });

      it('refuses the old room sender during a switch and after disconnect', async () => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => snapshot('a'));
        const old = result.current.sendChatMessage;
        await act(async () => result.current.connectToGame('b'));
        expect(old('old draft')).toBe(false);
        act(() => snapshot('b'));
        expect(old('old draft')).toBe(false);
        act(() => result.current.disconnect());
        expect(result.current.sendChatMessage('leaving')).toBe(false);
        expect(mockSendChatMessage).not.toHaveBeenCalled();
      });
    });

    const evaluation = (gameId: string) =>
      capturedHandlers?.onPositionEvaluation?.({
        type: 'position_evaluation',
        data: {
          gameId,
          moveNumber: 1,
          boardType: 'square8',
          perPlayer: {},
          engineProfile: 'test',
          evaluationScale: 'zero_sum_margin',
        },
        timestamp,
      });

    afterEach(() => {
      mockConnectionStatus = 'disconnected';
    });

    it.each(['connecting', 'reconnecting', 'connected'] as const)(
      'keeps the first join while %s before a snapshot',
      async (status) => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        mockConnectionStatus = status;
        mockDisconnect.mockClear();
        await act(async () => result.current.connectToGame('a'));
        expect(mockConnect).toHaveBeenCalledTimes(1);
        expect(mockDisconnect).not.toHaveBeenCalled();
        expect(result.current.gameId).toBeNull();
      }
    );

    it('ignores the old snapshot while waiting for the replacement board', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      act(() => snapshot('a'));
      await act(async () => result.current.connectToGame('b'));
      act(() => snapshot('a'));
      expect(result.current.gameId).toBeNull();
      expect(result.current.gameState).toBeNull();
      expect(result.current.isConnecting).toBe(true);
      act(() => snapshot('b'));
      expect(result.current.gameState?.id).toBe('b');
    });

    describe('conflicting board identities', () => {
      const conflictingSnapshot = () =>
        capturedHandlers?.onGameState({
          type: 'game_update',
          timestamp,
          data: { gameId: 'b', gameState: createMockGameState({ id: 'a' }), validMoves: [] },
        });
      const finish = (id: string) =>
        capturedHandlers?.onGameOver({
          type: 'game_over',
          timestamp,
          data: {
            gameId: 'b',
            gameState: createMockGameState({ id, gameStatus: 'completed' }),
            gameResult: {
              winner: 2,
              reason: 'resignation',
              finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
            },
          },
        });

      it('requires a matching board before completing a join', async () => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('b'));
        act(conflictingSnapshot);
        expect(result.current.gameState).toBeNull();
        expect(result.current.validMoves).toBeNull();
        expect(result.current.isConnecting).toBe(true);
        act(() => snapshot('b'));
        expect(result.current.gameState?.id).toBe('b');
      });

      it.each(['update', 'game over'])(
        'keeps the current board and legal moves on an unrelated %s',
        async (event) => {
          const { result } = renderHook(useGame, { wrapper: GameProvider });
          await act(async () => result.current.connectToGame('b'));
          act(() => snapshot('b'));
          const current = result.current;
          act(() => {
            if (event === 'update') conflictingSnapshot();
            else finish('a');
          });
          expect(result.current.gameId).toBe('b');
          expect(result.current.gameState).toBe(current.gameState);
          expect(result.current.validMoves).toBe(current.validMoves);
          expect(result.current.victoryState).toBeNull();
          act(() => finish('b'));
          expect(result.current.victoryState?.winner).toBe(2);
          expect(result.current.gameState?.gameStatus).toBe('completed');
        }
      );
    });

    it('keeps an old result off the current board', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      await act(async () => result.current.connectToGame('b'));
      act(() => snapshot('b'));
      act(() =>
        capturedHandlers?.onGameOver({
          type: 'game_over',
          timestamp,
          data: {
            gameId: 'a',
            gameState: createMockGameState({ id: 'a' }),
            gameResult: {
              winner: 2,
              reason: 'resignation',
              finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
            },
          },
        })
      );
      expect(result.current.victoryState).toBeNull();
      expect(result.current.gameId).toBe('b');
      expect(result.current.gameState?.id).toBe('b');
    });

    describe('evaluation order', () => {
      const emit = (moveNumber: number, score = 1, time = 0) =>
        capturedHandlers?.onPositionEvaluation?.({
          type: 'position_evaluation',
          data: {
            gameId: 'a',
            moveNumber,
            boardType: 'square8',
            engineProfile: 'test',
            evaluationScale: 'zero_sum_margin',
            perPlayer: { 1: { totalEval: score }, 2: { totalEval: -score } },
          },
          timestamp: new Date(time).toISOString(),
        });

      it('keeps the most advanced move visible when earlier responses arrive late', async () => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => {
          emit(0);
          emit(3, 3.2);
          emit(1);
          emit(2);
        });
        const { getByTestId } = render(
          <EvaluationPanel evaluationHistory={result.current.evaluationHistory} players={[]} />
        );
        expect(getByTestId('evaluation-panel').textContent).toContain('Move 3');
        expect(result.current.evaluationHistory.map((e) => e.moveNumber)).toEqual([0, 1, 2, 3]);
      });

      it('merges repeat scores without losing a newer estimate to an older duplicate', async () => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => {
          emit(1);
          emit(3, 1, 1);
          emit(3, 2, 2);
          emit(3, 1, 1);
          emit(2);
          emit(2, 5);
        });
        expect(
          result.current.evaluationHistory.map((e) => [e.moveNumber, e.perPlayer[1]?.totalEval])
        ).toEqual([
          [1, 1],
          [2, 5],
          [3, 2],
        ]);
        await act(async () => result.current.connectToGame('b'));
        expect(result.current.evaluationHistory).toEqual([]);
      });

      it('rejects invalid move numbers without displacing the last valid score', async () => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => {
          emit(2);
          for (const n of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) emit(n);
        });
        expect(result.current.evaluationHistory.map((e) => e.moveNumber)).toEqual([2]);
      });
    });

    it('keeps only current evaluations on a legitimate same-game retry', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      await act(async () => result.current.connectToGame('b'));
      act(() => {
        snapshot('b');
        evaluation('b');
        evaluation('a');
        capturedHandlers?.onChatMessage({ sender: 'player', text: 'hello', timestamp });
      });
      mockDisconnect.mockClear();
      mockConnectionStatus = 'disconnected';
      await act(async () => result.current.connectToGame('b'));
      expect(mockConnect).toHaveBeenCalledTimes(3);
      expect(mockDisconnect).not.toHaveBeenCalled();
      expect(result.current.gameState?.id).toBe('b');
      expect(result.current.chatMessages).toHaveLength(1);
      expect(result.current.evaluationHistory.map((item) => item.gameId)).toEqual(['b']);
    });

    it('permits retry after setup rejects before the transport updates its status', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      mockConnectionStatus = 'connecting';
      mockConnect.mockRejectedValueOnce(new Error('setup failed'));
      await act(async () => result.current.connectToGame('a'));
      expect(result.current.error).toBe('setup failed');
      await act(async () => result.current.connectToGame('a'));
      expect(mockConnect).toHaveBeenCalledTimes(2);
      expect(result.current.error).toBeNull();
    });

    it('does not restore a board after leaving the game', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      act(() => result.current.disconnect());
      act(() => snapshot('a'));
      expect(result.current.gameId).toBeNull();
      expect(result.current.connectionStatus).toBe('disconnected');
    });

    it.each(['a', 'b'])('ignores a superseded join rejection after joining %s', async (target) => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      let rejectFirst!: (reason: Error) => void;
      mockConnect.mockReturnValueOnce(
        new Promise<void>((_, reject) => {
          rejectFirst = reject;
        })
      );
      let first!: Promise<void>;
      act(() => {
        first = result.current.connectToGame('a');
      });
      await act(async () => result.current.connectToGame(target));
      act(() => snapshot(target));
      await act(async () => {
        rejectFirst(new Error('old connection failed'));
        await first;
      });
      expect(result.current.error).toBeNull();
      expect(result.current.connectionStatus).toBe('connected');
    });
  });

  describe('room notifications', () => {
    const timestamp = '2026-01-01T00:00:00Z';
    const nextGame = 'cm00000000000000000000001';
    const request = {
      gameId: 'b',
      id: 'req',
      requesterId: '1',
      requesterUsername: 'P1',
      expiresAt: timestamp,
    };
    const line = {
      id: '1',
      gameId: 'b',
      userId: '1',
      username: 'P1',
      message: 'current',
      createdAt: timestamp,
    };
    const otherLine = { ...line, gameId: 'a', message: 'previous' };
    const warning = {
      type: 'decision_phase_timeout_warning',
      data: { gameId: 'b', playerNumber: 1, phase: 'line_processing', remainingMs: 2000 },
      timestamp,
    } as const;

    async function changeRoom() {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      await act(async () => result.current.connectToGame('b'));
      return result;
    }

    describe('room choices and presence', () => {
      const choice: PlayerChoice = {
        id: 'pick',
        gameId: 'b',
        type: 'line_order',
        playerNumber: 1,
        prompt: 'Choose a line',
        options: [lineOption()],
        timeoutMs: 5000,
      };
      const player = { id: 'other', username: 'Opponent' };
      const lost = (gameId: string) =>
        capturedHandlers?.onPlayerDisconnected?.({
          type: 'player_disconnected',
          data: { gameId, player },
          timestamp,
        });
      const back = (gameId: string) =>
        capturedHandlers?.onPlayerReconnected?.({
          type: 'player_reconnected',
          data: { gameId, player, playerNumber: 2 },
          timestamp,
        });

      it('ignores a prompt from the old game before the new board arrives', async () => {
        const result = await changeRoom();
        act(() => capturedHandlers?.onChoiceRequired({ ...choice, gameId: 'a' }));
        expect(result.current.pendingChoice).toBeNull();
        expect(result.current.choiceDeadline).toBeNull();
      });

      it('keeps the pending choice and deadline until its own cancellation', async () => {
        const result = await changeRoom();
        act(() => capturedHandlers?.onChoiceRequired(choice));
        const deadline = result.current.choiceDeadline;
        expect(deadline).toEqual(expect.any(Number));
        act(() => capturedHandlers?.onChoiceCanceled('other'));
        expect(result.current.pendingChoice).toEqual(choice);
        expect(result.current.choiceDeadline).toBe(deadline);
        act(() => capturedHandlers?.onChoiceCanceled(choice.id));
        expect(result.current.pendingChoice).toBeNull();
        expect(result.current.choiceDeadline).toBeNull();
      });

      it('never replaces a current decision with an old untimed one', async () => {
        const result = await changeRoom();
        act(() => capturedHandlers?.onChoiceRequired(choice));
        act(() => capturedHandlers?.onChoiceRequired({ ...choice, gameId: 'a', timeoutMs: 0 }));
        expect(result.current.pendingChoice).toEqual(choice);
        expect(result.current.choiceDeadline).toEqual(expect.any(Number));
      });

      it('clears only the returning opponent on a late join without announcing a reconnect', async () => {
        const result = await changeRoom();
        const other = { id: 'third', username: 'Opponent' };
        const joined = (gameId: string, id: string) =>
          capturedHandlers?.onPlayerJoined?.({
            type: 'player_joined',
            data: { gameId, player: { id, username: 'Opponent' } },
            timestamp,
          });
        act(() => {
          lost('b');
          capturedHandlers?.onPlayerDisconnected?.({
            type: 'player_disconnected',
            data: { gameId: 'b', player: other },
            timestamp,
          });
          joined('a', player.id);
          joined('b', 'spectator');
          joined('b', '');
        });
        expect(result.current.disconnectedOpponents).toMatchObject([player, other]);
        act(() => {
          joined('b', player.id);
          joined('b', player.id);
        });
        expect(result.current.disconnectedOpponents).toMatchObject([other]);
        expect(mockToast.success).not.toHaveBeenCalled();
        act(() => lost('b'));
        expect(result.current.disconnectedOpponents).toMatchObject([other, player]);
      });

      it('ignores a disconnect in another game without notifying the player', async () => {
        const result = await changeRoom();
        act(() => lost('a'));
        expect(result.current.disconnectedOpponents).toEqual([]);
        expect(mockToast).not.toHaveBeenCalled();
      });

      describe('connection lifetime', () => {
        const snapshot = (gameStatus: GameState['gameStatus'] = 'active') =>
          capturedHandlers?.onGameState({
            type: 'game_update',
            timestamp,
            data: {
              gameId: 'b',
              gameState: createMockGameState({ id: 'b', gameStatus }),
              validMoves: [],
            },
          });

        it.each(['completed', 'abandoned', 'finished'] as const)(
          'ends the wait on a %s snapshot',
          async (status) => {
            const result = await changeRoom();
            act(() => {
              snapshot();
              lost('b');
              snapshot(status);
            });
            expect(result.current.disconnectedOpponents).toEqual([]);
          }
        );

        it.each(['disconnect', 'reconnecting', 'manual retry'])(
          'drops stale absence after %s without a return event',
          async (reason) => {
            const result = await changeRoom();
            act(() => {
              snapshot();
              lost('b');
            });
            expect(result.current.disconnectedOpponents).toMatchObject([player]);
            if (reason === 'manual retry') {
              await act(async () => result.current.connectToGame('b'));
            } else {
              act(() => {
                if (reason === 'disconnect') capturedHandlers?.onDisconnect('transport close');
                else capturedHandlers?.onConnectionStatusChange?.('reconnecting');
              });
            }
            expect(result.current.gameState?.id).toBe('b');
            act(() => {
              capturedHandlers?.onConnectionStatusChange?.('connected');
              snapshot();
            });
            expect(result.current.disconnectedOpponents).toEqual([]);
            expect(mockToast.success).not.toHaveBeenCalledWith(
              'Opponent reconnected',
              expect.anything()
            );
            act(() => lost('b'));
            expect(result.current.disconnectedOpponents).toMatchObject([player]);
          }
        );

        it('retains fresh events through repeated snapshots and connected callbacks', async () => {
          const result = await changeRoom();
          act(() => {
            capturedHandlers?.onConnectionStatusChange?.('reconnecting');
            lost('b');
            capturedHandlers?.onConnectionStatusChange?.('connected');
            snapshot();
            capturedHandlers?.onConnectionStatusChange?.('connected');
            snapshot();
          });
          expect(result.current.disconnectedOpponents).toMatchObject([player]);
        });

        it('stops waiting for reconnection at game over', async () => {
          const result = await changeRoom();
          act(() => {
            snapshot();
            lost('b');
            capturedHandlers?.onGameOver({
              type: 'game_over',
              timestamp,
              data: {
                gameId: 'b',
                gameState: createMockGameState({ id: 'b', gameStatus: 'completed' }),
                gameResult: {
                  winner: 1,
                  reason: 'resignation',
                  finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
                },
              },
            });
          });
          expect(result.current.disconnectedOpponents).toEqual([]);
        });
      });

      it('keeps a disconnect visible until the same player returns to this game', async () => {
        const result = await changeRoom();
        act(() => lost('b'));
        expect(result.current.disconnectedOpponents).toMatchObject([player]);
        act(() => back('a'));
        expect(result.current.disconnectedOpponents).toMatchObject([player]);
        expect(mockToast.success).not.toHaveBeenCalled();
        act(() => back('b'));
        expect(result.current.disconnectedOpponents).toEqual([]);
        expect(mockToast.success).toHaveBeenCalledTimes(1);
      });

      it('drops both presence and choice events after a leave', async () => {
        const result = await changeRoom();
        act(() => result.current.disconnect());
        act(() => {
          lost('b');
          back('b');
          capturedHandlers?.onChoiceRequired(choice);
        });
        expect(mockToast).not.toHaveBeenCalled();
        expect(mockToast.success).not.toHaveBeenCalled();
        expect(result.current.pendingChoice).toBeNull();
      });
    });

    describe('chat chronology', () => {
      const msg = (id: string, seconds: number) => ({
        ...line,
        id,
        message: id,
        createdAt: new Date(Date.parse(timestamp) + seconds * 1000).toISOString(),
      });
      const [a, b, c, d] = [
        msg('first', 1),
        msg('second', 2),
        msg('third', 3),
        msg('fourth', 4),
      ] as const;
      const history = (...messages: (typeof line)[]) =>
        capturedHandlers?.onChatHistory?.({ gameId: 'b', messages });
      const live = (item: typeof line) => capturedHandlers?.onChatMessagePersisted?.(item);
      const display = (...messages: (typeof line)[]) =>
        messages.map(({ username, message }) => ({ sender: username, text: message }));

      const fromWire = (row: unknown) => row as typeof line;
      const legacy = (payload: unknown) =>
        capturedHandlers?.onChatMessage(
          payload as Parameters<GameEventHandlers['onChatMessage']>[0]
        );
      const copy = { sender: a.username, text: a.message, timestamp: a.createdAt };

      it('survives a malformed history envelope and a null legacy event', async () => {
        const result = await changeRoom();
        act(() => {
          capturedHandlers?.onChatHistory?.({ gameId: 'b', messages: {} as (typeof line)[] });
          legacy(null);
          live(a);
        });
        expect(result.current.chatMessages).toEqual(display(a));
      });

      it('renders valid neighbours and accepts a repaired history row exactly once', async () => {
        const result = await changeRoom();
        act(() => {
          history(
            a,
            ...[
              null,
              7,
              { ...b, id: undefined },
              { ...b, id: 21 },
              { ...b, id: ' ' },
              { ...b, username: {} },
              { ...c, message: {} },
            ].map(fromWire),
            c
          );
          live(b);
          history(a, b, c);
        });
        const view = render(
          <ol>
            {result.current.chatMessages.map(({ sender, text }, i) => (
              <li key={i}>
                {sender}: {text}
              </li>
            ))}
          </ol>
        );
        expect(view.getAllByRole('listitem').map((el) => el.textContent)).toEqual([
          'P1: first',
          'P1: second',
          'P1: third',
        ]);
      });

      it.each([true, false])(
        'allows a legacy repair after a damaged live row (has ID %s)',
        async (hasId) => {
          const result = await changeRoom();
          act(() => {
            live(fromWire({ ...a, message: {} }));
            legacy(hasId ? { ...copy, id: a.id } : copy);
            if (hasId) history(a);
          });
          expect(result.current.chatMessages).toEqual(display(a));
        }
      );

      it('does not use an older mirror for a persisted row without an ID', async () => {
        const result = await changeRoom();
        act(() => {
          live(a);
          live(fromWire({ ...a, id: undefined }));
          legacy(copy);
          legacy({ ...copy, text: b.message, id: 8 });
          legacy({ ...copy, text: c.message, id: 8 });
        });
        expect(result.current.chatMessages).toEqual(display(a, a, b, c));
      });

      it('allows a persisted repair after a malformed legacy event', async () => {
        const result = await changeRoom();
        act(() => {
          legacy(null);
          legacy({ ...copy, id: a.id, sender: {} });
          legacy({ ...copy, id: b.id, text: {} });
          history(a);
          live(b);
        });
        expect(result.current.chatMessages).toEqual(display(a, b));
      });

      it('puts missing and non-string dates last without coercion and preserves arrival order', async () => {
        const result = await changeRoom();
        act(() => {
          live(fromWire({ ...b, createdAt: undefined }));
          legacy({ ...copy, text: c.message, timestamp: 0 });
          history(fromWire({ ...d, createdAt: { toString: 'not a function' } }), a);
        });
        expect(result.current.chatMessages).toEqual(display(a, b, c, d));
      });

      it.each([
        { seen: 'some', initial: [a, b] },
        { seen: 'latest', initial: [d] },
        { seen: 'first and latest', initial: [a, d] },
        { seen: 'no', initial: [] },
      ])('merges repeated history after seeing $seen live messages', async ({ initial }) => {
        const result = await changeRoom();
        act(() => initial.forEach(live));
        act(() => {
          history(a, b, c, d);
          history(a, b, c, d);
        });
        expect(result.current.chatMessages).toEqual(display(a, b, c, d));
      });

      it('orders late persisted messages around a live legacy line', async () => {
        const result = await changeRoom();
        act(() => {
          live(d);
          capturedHandlers?.onChatMessage({
            sender: b.username,
            text: b.message,
            timestamp: b.createdAt,
          });
          history(c, d);
          live(a);
        });
        expect(result.current.chatMessages).toEqual(display(a, b, c, d));
      });

      it('retains arrival order on ties and clears ordering data on room change', async () => {
        const result = await changeRoom();
        const tied = msg('another', 2);
        act(() => {
          live(b);
          history(b, tied);
        });
        expect(result.current.chatMessages).toEqual(display(b, tied));
        await act(async () => result.current.connectToGame('c'));
        act(() => {
          history(a, b, c);
          live({ ...a, gameId: 'c' });
        });
        expect(result.current.chatMessages).toEqual(display(a));
      });
    });

    describe('rematch across rooms', () => {
      it('ignores Play Again from a previous game during and after the switch', async () => {
        const result = await changeRoom();
        const showBoard = (gameId: string) =>
          capturedHandlers?.onGameState({
            type: 'game_update',
            data: {
              gameId,
              gameState: createTestGameState({ id: gameId, gameStatus: 'completed' }),
              validMoves: [],
            },
            timestamp,
          });
        act(() => showBoard('b'));
        const previous = result.current.requestRematch;
        await act(async () => {
          const pending = result.current.connectToGame('c');
          previous();
          await pending;
        });
        act(() => showBoard('c'));
        act(() => previous());
        expect(mockRequestRematch).not.toHaveBeenCalled();
        act(() => result.current.requestRematch());
        expect(mockRequestRematch).toHaveBeenCalledTimes(1);
      });

      it.each(['acceptRematch', 'declineRematch'] as const)(
        'ignores %s without a pending offer, including an ID from the previous room',
        async (reply) => {
          const result = await changeRoom();
          act(() => capturedHandlers?.onRematchRequested?.(request));
          const previous = result.current[reply];
          await act(async () => result.current.connectToGame('c'));
          act(() => {
            previous(request.id);
            result.current[reply](request.id);
            result.current[reply]('unknown');
          });
          expect(mockRespondToRematch).not.toHaveBeenCalled();
        }
      );

      it.each(['acceptRematch', 'declineRematch'] as const)(
        'binds %s to the right room even when the offer ID matches',
        async (reply) => {
          const result = await changeRoom();
          act(() => capturedHandlers?.onRematchRequested?.(request));
          const previous = result.current[reply];
          await act(async () => result.current.connectToGame('c'));
          act(() => capturedHandlers?.onRematchRequested?.({ ...request, gameId: 'c' }));
          act(() => previous(request.id));
          expect(mockRespondToRematch).not.toHaveBeenCalled();
          act(() => result.current[reply](request.id));
          expect(mockRespondToRematch).toHaveBeenCalledTimes(1);
          expect(mockRespondToRematch).toHaveBeenCalledWith(request.id, reply === 'acceptRematch');
        }
      );
    });

    describe('rematch request identity', () => {
      const newer = { ...request, id: 'next-offer', expiresAt: '2026-01-01T00:01:00Z' };
      const accepted = {
        gameId: 'b',
        requestId: request.id,
        status: 'accepted' as const,
        newGameId: nextGame,
      };
      it.each(['accepted', 'declined', 'expired'] as const)(
        'keeps the replacement offer on an older %s event',
        async (status) => {
          const result = await changeRoom();
          act(() => {
            capturedHandlers?.onRematchRequested?.(request);
            capturedHandlers?.onRematchRequested?.(newer);
            capturedHandlers?.onRematchResponse?.({ ...accepted, status });
          });
          expect(result.current.pendingRematchRequest).toEqual(newer);
          expect(result.current.rematchGameId).toBeNull();
          expect(result.current.rematchLastStatus).toBeNull();
          expect(mockToast).not.toHaveBeenCalled();
          expect(mockToast.success).not.toHaveBeenCalled();
          act(() => capturedHandlers?.onRematchResponse?.({ ...accepted, requestId: newer.id }));
          expect(result.current.rematchGameId).toBe(nextGame);
          expect(mockToast.success).toHaveBeenCalledTimes(1);
        }
      );

      it.each(['accepted', 'declined', 'expired'] as const)(
        'does not revive an unseen %s offer after its delayed lookup returns',
        async (status) => {
          const result = await changeRoom();
          act(() => {
            capturedHandlers?.onRematchRequested?.(newer);
            capturedHandlers?.onRematchResponse?.({ ...accepted, status });
            capturedHandlers?.onRematchRequested?.(request);
          });
          expect(result.current.pendingRematchRequest).toEqual(newer);
          expect(result.current.rematchGameId).toBeNull();
          expect(result.current.rematchLastStatus).toBeNull();
          expect(mockToast).not.toHaveBeenCalled();
          expect(mockToast.success).not.toHaveBeenCalled();
          act(() => result.current.acceptRematch(newer.id));
          expect(mockRespondToRematch).toHaveBeenCalledWith(newer.id, true);

          act(() => capturedHandlers?.onRematchResponse?.({ ...accepted, requestId: newer.id }));
          expect(result.current.rematchGameId).toBe(nextGame);
          expect(mockToast.success).toHaveBeenCalledTimes(1);
        }
      );

      it.each([
        { ...accepted, gameId: 'another-room' },
        { ...accepted, newGameId: 'not a game' },
        { ...accepted, newGameId: request.gameId },
        { ...accepted, status: 'pending' },
      ])(
        'does not retire an unseen offer on an unrelated or invalid response %#',
        async (event) => {
          const result = await changeRoom();
          act(() => {
            capturedHandlers?.onRematchRequested?.(newer);
            capturedHandlers?.onRematchResponse?.(event as typeof accepted);
            capturedHandlers?.onRematchRequested?.(request);
          });
          expect(result.current.pendingRematchRequest).toEqual(request);
        }
      );

      it('keeps the live offer answerable when an expired lookup arrives late', async () => {
        const result = await changeRoom();
        const live = { ...newer, expiresAt: new Date(Date.now() + 30_000).toISOString() };
        const stale = { ...request, expiresAt: new Date(Date.now() - 1).toISOString() };
        act(() => {
          capturedHandlers?.onRematchRequested?.(live);
          capturedHandlers?.onRematchRequested?.(stale);
        });

        expect(result.current.pendingRematchRequest).toEqual(live);
        act(() => result.current.acceptRematch(live.id));
        expect(mockRespondToRematch).toHaveBeenCalledWith(live.id, true);
      });

      it('keeps an acceptance in flight across an expired lookup and opens the new room', async () => {
        const result = await changeRoom();
        const live = { ...newer, expiresAt: new Date(Date.now() + 30_000).toISOString() };
        act(() => capturedHandlers?.onRematchRequested?.(live));
        mockRespondToRematch.mockReturnValueOnce(true);
        act(() => result.current.acceptRematch(live.id));
        act(() =>
          capturedHandlers?.onRematchRequested?.({
            ...request,
            expiresAt: new Date().toISOString(),
          })
        );
        const pendingReply = result.current.rematchReply;
        act(() => capturedHandlers?.onRematchResponse?.({ ...accepted, requestId: live.id }));

        expect(result.current.rematchGameId).toBe(nextGame);
        expect(pendingReply).toBe('accept');
        expect(result.current.pendingRematchRequest).toBeNull();
        expect(mockRespondToRematch).toHaveBeenCalledTimes(1);
      });

      it('ignores retired offers and old answer buttons while a new offer is displayed', async () => {
        const result = await changeRoom();
        act(() => capturedHandlers?.onRematchRequested?.(request));
        const previous = result.current;
        act(() => {
          capturedHandlers?.onRematchRequested?.(newer);
          capturedHandlers?.onRematchRequested?.(request);
          previous.acceptRematch(request.id);
          previous.declineRematch(request.id);
        });
        expect(result.current.pendingRematchRequest).toEqual(newer);
        expect(mockRespondToRematch).not.toHaveBeenCalled();
        act(() => result.current.acceptRematch(newer.id));
        expect(mockRespondToRematch).toHaveBeenCalledWith(newer.id, true);
      });

      it('handles a first terminal event after missing the offer, once per room session', async () => {
        const result = await changeRoom();
        act(() => {
          capturedHandlers?.onRematchResponse?.(accepted);
          capturedHandlers?.onRematchResponse?.(accepted);
          capturedHandlers?.onRematchRequested?.(request);
        });
        expect(mockToast.success).toHaveBeenCalledTimes(1);
        expect(result.current.rematchGameId).toBe(nextGame);
        expect(result.current.pendingRematchRequest).toBeNull();
        await act(async () => result.current.connectToGame('c'));
        await act(async () => result.current.connectToGame('b'));
        act(() => capturedHandlers?.onRematchRequested?.(request));
        expect(result.current.pendingRematchRequest).toEqual(request);
      });

      it('handles a live offer and its rejoin copy as one request', async () => {
        const result = await changeRoom();
        act(() => {
          capturedHandlers?.onRematchRequested?.(request);
          capturedHandlers?.onRematchRequested?.({ ...request });
        });
        expect(result.current.pendingRematchRequest).toEqual(request);
        expect(mockRespondToRematch).not.toHaveBeenCalled();
        act(() => result.current.acceptRematch(request.id));
        expect(mockRespondToRematch).toHaveBeenCalledTimes(1);
        act(() => capturedHandlers?.onRematchResponse?.(accepted));
        expect(result.current.rematchGameId).toBe(nextGame);
        expect(result.current.pendingRematchRequest).toBeNull();
      });

      it.each([
        { id: 7 },
        { id: ' ' },
        { requesterId: undefined },
        { requesterId: ' ' },
        { requesterId: {} },
        { expiresAt: undefined },
        { expiresAt: 3 },
        { expiresAt: 'invalid' },
        { id: request.id, expiresAt: 'invalid' },
      ])('keeps the original offer answerable after a malformed update %#', async (invalid) => {
        const result = await changeRoom();
        act(() => {
          capturedHandlers?.onRematchRequested?.(request);
          capturedHandlers?.onRematchRequested?.({ ...newer, ...invalid } as typeof request);
        });
        expect(result.current.pendingRematchRequest).toEqual(request);
        act(() => result.current.acceptRematch(request.id));
        expect(mockRespondToRematch).toHaveBeenCalledWith(request.id, true);
        act(() => capturedHandlers?.onRematchResponse?.(accepted));
        expect(result.current.rematchGameId).toBe(nextGame);
      });

      it('keeps the opponent fallback available when only the name is damaged', async () => {
        const result = await changeRoom();
        act(() =>
          capturedHandlers?.onRematchRequested?.({ ...request, requesterUsername: {} as string })
        );
        expect(result.current.pendingRematchRequest).toEqual({ ...request, requesterUsername: '' });
      });

      it.each([{}, 3, ' ', '../lobby', nextGame + '?test=1', 'invalid'])(
        'keeps the offer and accepts a later correction for destination %#',
        async (invalid) => {
          const result = await changeRoom();
          act(() => {
            capturedHandlers?.onRematchRequested?.(request);
            capturedHandlers?.onRematchResponse?.({ ...accepted, newGameId: invalid as string });
          });
          expect(result.current.rematchGameId).toBeNull();
          expect(result.current.pendingRematchRequest).toEqual(request);
          expect(mockToast.success).not.toHaveBeenCalled();
          act(() => {
            capturedHandlers?.onRematchResponse?.(accepted);
            capturedHandlers?.onRematchResponse?.(accepted);
          });
          expect(result.current.rematchGameId).toBe(nextGame);
          expect(mockToast.success).toHaveBeenCalledTimes(1);
        }
      );

      it('ignores broken response IDs on reconnect and an acceptance targeting this same room', async () => {
        const result = await changeRoom();
        await act(async () => result.current.connectToGame(nextGame));
        const reply = { ...accepted, gameId: nextGame };
        act(() => {
          capturedHandlers?.onRematchResponse?.({ ...reply, requestId: ' ', status: 'declined' });
          capturedHandlers?.onRematchResponse?.(reply);
        });
        expect(result.current.rematchGameId).toBeNull();
        expect(result.current.rematchLastStatus).toBeNull();
        expect(mockToast).not.toHaveBeenCalled();
        expect(mockToast.success).not.toHaveBeenCalled();
        act(() => capturedHandlers?.onRematchRequested?.({ ...request, gameId: nextGame }));
        expect(result.current.pendingRematchRequest?.id).toBe(request.id);
      });

      it('does not consume the offer on a malformed acceptance or unknown response', async () => {
        const result = await changeRoom();
        act(() => {
          capturedHandlers?.onRematchRequested?.(request);
          capturedHandlers?.onRematchResponse?.({ ...accepted, newGameId: '' });
          capturedHandlers?.onRematchResponse?.({ ...accepted, requestId: 'unobserved' });
        });
        expect(result.current.pendingRematchRequest).toEqual(request);
        expect(result.current.rematchGameId).toBeNull();
        expect(mockToast.success).not.toHaveBeenCalled();
      });
    });

    it('uses a neutral spectator rematch notice in the shared room', async () => {
      await changeRoom();
      act(() =>
        capturedHandlers?.onRematchResponse?.({
          gameId: 'b',
          requestId: request.id,
          status: 'accepted',
          newGameId: nextGame,
        })
      );
      expect(mockToast.success).toHaveBeenCalledWith('Rematch accepted!');
    });

    it('announces a decline in the current room without assigning it to a seat', async () => {
      const result = await changeRoom();
      act(() => {
        capturedHandlers?.onRematchRequested?.(request);
        capturedHandlers?.onRematchResponse?.({
          gameId: 'b',
          requestId: request.id,
          status: 'declined',
        });
      });
      expect(result.current.rematchLastStatus).toBe('declined');
      expect(result.current.pendingRematchRequest).toBeNull();
      expect(mockToast).toHaveBeenCalledWith('The rematch was declined');
    });

    it('offers only rematches from the requested game', async () => {
      const result = await changeRoom();
      act(() => capturedHandlers?.onRematchRequested?.({ ...request, gameId: 'a' }));
      expect(result.current.pendingRematchRequest).toBeNull();
      act(() => capturedHandlers?.onRematchRequested?.(request));
      expect(result.current.pendingRematchRequest).toEqual(request);
    });

    it.each(['accepted', 'declined', 'expired'] as const)(
      'ignores a foreign %s rematch response',
      async (status) => {
        const result = await changeRoom();
        const response = {
          requestId: request.id,
          status,
          ...(status === 'accepted' ? { newGameId: nextGame } : {}),
        };
        act(() => {
          capturedHandlers?.onRematchRequested?.(request);
          capturedHandlers?.onRematchResponse?.({ ...response, gameId: 'a' });
        });
        expect(result.current.rematchGameId).toBeNull();
        expect(result.current.rematchLastStatus).toBeNull();
        expect(result.current.pendingRematchRequest).toEqual(request);
        expect(mockToast.success).not.toHaveBeenCalled();
        expect(mockToast).not.toHaveBeenCalled();
        act(() => capturedHandlers?.onRematchResponse?.({ ...response, gameId: 'b' }));
        expect(result.current.rematchGameId).toBe(status === 'accepted' ? nextGame : null);
        expect(result.current.rematchLastStatus).toBe(status);
        expect(result.current.pendingRematchRequest).toBeNull();
      }
    );

    it('shows a countdown only for this room', async () => {
      const result = await changeRoom();
      act(() =>
        capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
          ...warning,
          data: { ...warning.data, gameId: 'a' },
        })
      );
      expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
      act(() => capturedHandlers?.onDecisionPhaseTimeoutWarning?.(warning));
      expect(result.current.decisionPhaseTimeoutWarning).toEqual(warning);
    });

    it.each([
      ['room', { gameId: 'a' }],
      ['player', { playerNumber: 2 }],
      ['phase', { phase: 'territory_processing' }],
    ] as const)('keeps the countdown when another %s times out', async (_, other) => {
      const result = await changeRoom();
      const expire = (change: Partial<typeof other> = {}) =>
        capturedHandlers?.onDecisionPhaseTimedOut?.({
          type: 'decision_phase_timed_out',
          timestamp,
          data: {
            gameId: 'b',
            playerNumber: 1,
            phase: 'line_processing',
            autoSelectedMoveId: '1',
            reason: 'timeout',
            ...change,
          },
        });
      act(() => {
        capturedHandlers?.onDecisionPhaseTimeoutWarning?.(warning);
        expire(other);
      });
      expect(result.current.decisionPhaseTimeoutWarning).toEqual(warning);
      act(() => expire());
      expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
    });

    it('ignores persisted chat from another game before remembering its ID', async () => {
      const result = await changeRoom();
      act(() => capturedHandlers?.onChatMessagePersisted?.(otherLine));
      expect(result.current.chatMessages).toEqual([]);
      act(() => capturedHandlers?.onChatMessagePersisted?.(line));
      expect(result.current.chatMessages).toEqual([{ sender: 'P1', text: 'current' }]);
    });

    it('checks both the chat history room and each line before deduplication', async () => {
      const result = await changeRoom();
      act(() => capturedHandlers?.onChatHistory?.({ gameId: 'a', messages: [line] }));
      expect(result.current.chatMessages).toEqual([]);
      act(() =>
        capturedHandlers?.onChatHistory?.({ gameId: 'b', messages: [otherLine, line, line] })
      );
      expect(result.current.chatMessages).toEqual([{ sender: 'P1', text: 'current' }]);
    });

    it('ignores delayed offers after leaving', async () => {
      const result = await changeRoom();
      act(() => result.current.disconnect());
      act(() => capturedHandlers?.onRematchRequested?.(request));
      expect(result.current.pendingRematchRequest).toBeNull();
    });
  });

  describe('AI fallback offer', () => {
    const timestamp = '2026-01-01T00:00:00Z';
    const offer = { playerNumber: 1, aiTier: 7, hostId: 'host', offerId: 'one', reason: 'timeout' };
    const snapshot = (gameId: string, aiFallback?: typeof offer & { retryOnly?: boolean }) =>
      capturedHandlers?.onGameState({
        type: 'game_update',
        timestamp,
        data: {
          gameId,
          gameState: createMockGameState({ id: gameId }),
          validMoves: [],
          meta: aiFallback ? { aiFallback } : {},
        },
      });
    async function openOffer() {
      const { result, unmount } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      mockConnectionStatus = 'connected';
      act(() => snapshot('a', offer));
      return { result, unmount, reply: result.current.respondToAIFallback };
    }
    afterEach(() => {
      mockConnectionStatus = 'disconnected';
    });

    describe('fallback confirmation', () => {
      beforeEach(() => {
        jest.useFakeTimers();
      });
      afterEach(() => {
        jest.useRealTimers();
      });
      const advance = (ms: number) =>
        act(() => {
          jest.advanceTimersByTime(ms);
        });
      const reject = () =>
        act(() =>
          capturedHandlers?.onError({
            type: 'error',
            code: 'INTERNAL_ERROR',
            event: 'ai_fallback_response',
            message: 'unconfirmed',
          })
        );

      it.each(['retry', 'local'] as const)(
        'allows one manual retry after silence for %s',
        async (action) => {
          const { result, reply } = await openOffer();
          act(() => reply('one', action));
          advance(29_999);
          act(() => snapshot('a', { ...offer }));
          act(() => result.current.respondToAIFallback('one', 'local'));
          expect(result.current.aiFallbackStatus).toBe('sending');
          advance(1);
          expect(result.current.aiFallbackStatus).toBe('failed');
          expect(result.current.aiFallback).toEqual(offer);
          expect(mockRespondToAIFallback.mock.calls).toEqual([['one', action]]);
          reject();
          expect(result.current.error).toBeNull();
          act(() => {
            result.current.respondToAIFallback('one', 'retry');
            result.current.respondToAIFallback('one', 'local');
          });
          expect(mockRespondToAIFallback.mock.calls).toEqual([
            ['one', action],
            ['one', 'retry'],
          ]);
          advance(30_000);
          expect(result.current.aiFallbackStatus).toBe('failed');
          expect(mockRespondToAIFallback).toHaveBeenCalledTimes(2);
        }
      );

      it.each(['withdraw', 'disconnect', 'room', 'unmount', 'error'])(
        'retires the timer on %s',
        async (event) => {
          const { result, reply, unmount } = await openOffer();
          // Async act schedules its own microtasks on each connection.
          jest.runAllTicks();
          const baseline = jest.getTimerCount();
          expect(baseline).toBe(0);
          act(() => reply('one', 'retry'));
          expect(jest.getTimerCount()).toBe(baseline + 1);
          switch (event) {
            case 'withdraw':
              act(() => snapshot('a'));
              break;
            case 'disconnect':
              act(() => capturedHandlers?.onDisconnect('io client disconnect'));
              break;
            case 'room':
              await act(async () => result.current.connectToGame('b'));
              break;
            case 'unmount':
              unmount();
              break;
            case 'error':
              reject();
              break;
          }
          jest.runAllTicks();
          expect(jest.getTimerCount()).toBe(baseline);
          advance(30_000);
          if (event !== 'unmount')
            expect(result.current.aiFallbackStatus).toBe(event === 'error' ? 'failed' : 'idle');
          expect(mockRespondToAIFallback).toHaveBeenCalledTimes(1);
        }
      );

      it('keeps a replacement on its own deadline and respects retry-only mode', async () => {
        const { result, reply } = await openOffer();
        act(() => reply('one', 'local'));
        advance(20_000);
        act(() => snapshot('a', { ...offer, offerId: 'two', retryOnly: true }));
        reject();
        expect(result.current.aiFallbackStatus).toBe('idle');
        act(() => result.current.respondToAIFallback('two', 'retry'));
        advance(10_000);
        expect(result.current.aiFallbackStatus).toBe('sending');
        advance(20_000);
        expect(result.current.aiFallbackStatus).toBe('failed');
        act(() => result.current.respondToAIFallback('two', 'local'));
        expect(mockRespondToAIFallback.mock.calls).toEqual([
          ['one', 'local'],
          ['two', 'retry'],
        ]);
      });
    });

    it('keeps fallback feedback on the same offer and resets it on retry, replacement and withdrawal', async () => {
      const { result, reply } = await openOffer();
      act(() => reply('one', 'local'));
      expect(result.current.aiFallbackStatus).toBe('sending');
      act(() => snapshot('a', { ...offer }));
      expect(result.current.aiFallbackStatus).toBe('sending');
      act(() =>
        capturedHandlers?.onError({
          type: 'error',
          code: 'INTERNAL_ERROR',
          event: 'ai_fallback_response',
          message: 'failed',
        })
      );
      expect(result.current.aiFallbackStatus).toBe('failed');
      act(() => result.current.respondToAIFallback('one', 'retry'));
      expect(result.current.aiFallbackStatus).toBe('sending');
      act(() => snapshot('a', { ...offer, offerId: 'two' }));
      expect(result.current.aiFallbackStatus).toBe('idle');
      act(() => result.current.respondToAIFallback('two', 'retry'));
      act(() => snapshot('a'));
      expect(result.current.aiFallbackStatus).toBe('idle');
    });

    it('clears fallback feedback on disconnect and reports a synchronous failure', async () => {
      const { result, reply } = await openOffer();
      mockRespondToAIFallback.mockImplementationOnce(() => {
        throw new Error('send failed');
      });
      act(() => {
        expect(() => reply('one', 'retry')).toThrow('send failed');
      });
      expect(result.current.aiFallbackStatus).toBe('failed');
      act(() => capturedHandlers?.onDisconnect('io client disconnect'));
      expect(result.current.aiFallbackStatus).toBe('idle');
    });

    it('sends only the first decision until the server replies', async () => {
      const { result, reply } = await openOffer();
      act(() => {
        reply('one', 'retry');
        reply('one', 'local');
      });
      expect(mockRespondToAIFallback.mock.calls).toEqual([['one', 'retry']]);
      expect(result.current.aiFallback).toEqual(offer);
      act(() => snapshot('a'));
      expect(result.current.aiFallback).toBeNull();
    });

    it('keeps a response pending across a repeated snapshot but allows a fresh offer after reconnect', async () => {
      const { result, reply } = await openOffer();
      act(() => {
        reply('one', 'local');
        snapshot('a', { ...offer });
      });
      act(() => {
        result.current.respondToAIFallback('one', 'retry');
        capturedHandlers?.onDisconnect('io client disconnect');
        result.current.respondToAIFallback('one', 'retry');
      });
      expect(mockRespondToAIFallback.mock.calls).toEqual([['one', 'local']]);
      act(() => snapshot('a', { ...offer }));
      act(() => result.current.respondToAIFallback('one', 'retry'));
      expect(mockRespondToAIFallback).toHaveBeenCalledTimes(2);
    });

    it('ignores fallback errors received after switching rooms', async () => {
      const { result, reply } = await openOffer();
      act(() => reply('one', 'retry'));
      await act(async () => result.current.connectToGame('b'));
      act(() => {
        snapshot('b');
        capturedHandlers?.onError({
          type: 'error',
          code: 'ACCESS_DENIED',
          message: 'expired',
          event: 'ai_fallback_response',
        });
      });
      expect(result.current.error).toBeNull();
    });

    it('retires the old offer before rendering its replacement', async () => {
      const { result, reply } = await openOffer();
      act(() => {
        snapshot('a', { ...offer, offerId: 'two', retryOnly: true });
        reply('one', 'local');
      });
      act(() => {
        result.current.respondToAIFallback('one', 'retry');
        result.current.respondToAIFallback('two', 'local');
        result.current.respondToAIFallback('two', 'retry');
      });
      expect(mockRespondToAIFallback.mock.calls).toEqual([['two', 'retry']]);
    });

    it('never forwards a previous room decision through a reused connection', async () => {
      const { result, reply } = await openOffer();
      await act(async () => result.current.connectToGame('b'));
      act(() => snapshot('b', offer));
      act(() => {
        reply('one', 'local');
        result.current.respondToAIFallback('one', 'retry');
      });
      expect(mockRespondToAIFallback.mock.calls).toEqual([['one', 'retry']]);
    });

    it.each(['withdrawal', 'game over', 'leave'])(
      'rejects a queued reply after %s',
      async (event) => {
        const { result, reply } = await openOffer();
        act(() => {
          if (event === 'withdrawal') snapshot('a');
          if (event === 'leave') result.current.disconnect();
          if (event === 'game over')
            capturedHandlers?.onGameOver({
              type: 'game_over',
              timestamp,
              data: {
                gameId: 'a',
                gameState: createMockGameState({ id: 'a', gameStatus: 'completed' }),
                gameResult: {
                  reason: 'draw',
                  finalScore: { ringsRemaining: {}, ringsEliminated: {}, territorySpaces: {} },
                },
              },
            });
          reply('one', 'retry');
        });
        expect(mockRespondToAIFallback).not.toHaveBeenCalled();
        expect(result.current.aiFallback).toBeNull();
      }
    );

    it('reopens a failed send without letting an unrelated error unlock another click', async () => {
      const { reply } = await openOffer();
      mockRespondToAIFallback.mockImplementationOnce(() => {
        throw new Error('send failed');
      });
      expect(() => reply('one', 'retry')).toThrow('send failed');
      act(() => {
        reply('one', 'local');
        capturedHandlers?.onError({
          type: 'error',
          code: 'INTERNAL_ERROR',
          message: 'other',
          event: 'chat_message',
        });
        reply('one', 'retry');
        capturedHandlers?.onError({
          type: 'error',
          code: 'INTERNAL_ERROR',
          message: 'failed',
          event: 'ai_fallback_response',
        });
        reply('one', 'retry');
      });
      expect(mockRespondToAIFallback.mock.calls).toEqual([
        ['one', 'retry'],
        ['one', 'local'],
        ['one', 'retry'],
      ]);
    });
  });

  describe('reply lifecycle', () => {
    const offer: PlayerChoice = {
      gameId: 'a',
      id: 'pick',
      type: 'line_order',
      playerNumber: 1,
      prompt: 'Choose line',
      options: [lineOption()],
      timeoutMs: 5000,
    };
    const selected = { moveId: 'line-1' };
    const board = (gameId: string) =>
      capturedHandlers?.onGameState({
        type: 'game_update',
        timestamp: '2026-01-01T00:00:00Z',
        data: { gameId, gameState: createMockGameState({ id: gameId }), validMoves: [] },
      });

    it('keeps a reissued line choice clickable when the old button races the new snapshot', async () => {
      function Prompt() {
        const { pendingChoice, choiceDeadline, respondToChoice } = useBackendDecisionUI();
        return (
          <ChoiceDialog
            choice={pendingChoice}
            deadline={choiceDeadline}
            onSelectOption={respondToChoice}
          />
        );
      }
      const { result } = renderHook(useGame, {
        wrapper: ({ children }) => (
          <GameProvider>
            {children}
            <Prompt />
          </GameProvider>
        ),
      });
      await act(async () => result.current.connectToGame('a'));
      const question: PlayerChoice = {
        ...offer,
        type: 'line_order',
        options: [0, 1].map((y) => ({
          lineId: String(y),
          markerPositions: [0, 1, 2, 3].map((x) => ({ x, y })),
          moveId: 'line-' + y,
        })),
      };
      act(() => {
        board('a');
        capturedHandlers?.onChoiceRequired(question);
      });
      const previous = screen.getAllByRole('option')[1]!;
      const reissued = { ...question, timeoutMs: 1500 };
      act(() => {
        // The live ref has changed but the old button is still on screen.
        board('a');
        capturedHandlers?.onChoiceRequired(reissued);
        previous.click();
      });
      expect(mockRespondToChoice).not.toHaveBeenCalled();
      expect(result.current.pendingChoice).toBe(reissued);
      const [first, second] = screen.getAllByRole('option');
      expect(first).toBeEnabled();
      expect(first).toHaveFocus();
      act(() => second!.click());
      expect(mockRespondToChoice.mock.calls).toEqual([[reissued, reissued.options[1]]]);
      expect(result.current.pendingChoice).toBeNull();
    });

    async function openPrompt() {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      act(() => {
        board('a');
        capturedHandlers?.onChoiceRequired(offer);
      });
      const reply = result.current.respondToChoice;
      return { result, reply };
    }

    it.each(['pick', 'replacement'])('keeps a reissued prompt with ID %s', async (id) => {
      const { result, reply } = await openPrompt();
      const next = { ...offer, id, timeoutMs: 2500 };
      act(() => capturedHandlers?.onChoiceRequired(next));
      const deadline = result.current.choiceDeadline;
      act(() => reply(offer, selected));
      expect(mockRespondToChoice).not.toHaveBeenCalled();
      expect(result.current.pendingChoice).toBe(next);
      expect(result.current.choiceDeadline).toBe(deadline);
      act(() => result.current.respondToChoice(next, selected));
      expect(mockRespondToChoice).toHaveBeenCalledWith(next, selected);
      expect(result.current.pendingChoice).toBeNull();
      expect(result.current.choiceDeadline).toBeNull();
    });

    describe('choice warning lifecycle', () => {
      const warn = (choiceId?: string, playerNumber = 1) =>
        capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
          type: 'decision_phase_timeout_warning',
          timestamp: '2026-01-01T00:00:00Z',
          data: {
            gameId: offer.gameId,
            playerNumber,
            phase: 'line_processing',
            remainingMs: 1000,
            ...(choiceId && { choiceId }),
          },
        });

      it.each(['cancel', 'answer', 'replace', 'reissue'] as const)(
        'retires the matching banner on %s',
        async (event) => {
          const { result, reply } = await openPrompt();
          act(() => warn(offer.id));
          expect(result.current.decisionPhaseTimeoutWarning).not.toBeNull();
          act(() => {
            if (event === 'cancel') capturedHandlers?.onChoiceCanceled(offer.id);
            if (event === 'answer') reply(offer, selected);
            if (event === 'replace') capturedHandlers?.onChoiceRequired({ ...offer, id: 'other' });
            if (event === 'reissue') capturedHandlers?.onChoiceRequired({ ...offer });
          });
          expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
        }
      );

      it('keeps an untagged warning for the next phase when the previous choice retires', async () => {
        const { result } = await openPrompt();
        const next: PlayerChoice = {
          ...offer,
          id: 'next',
          type: 'region_order',
          prompt: 'Choose a region',
          options: [
            {
              regionId: 'one',
              size: 1,
              representativePosition: { x: 1, y: 1 },
              moveId: 'region-1',
            },
          ],
        };
        act(() => {
          capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
            type: 'decision_phase_timeout_warning',
            timestamp: '2026-01-01T00:00:00Z',
            data: {
              gameId: offer.gameId,
              playerNumber: 1,
              phase: 'territory_processing',
              remainingMs: 1000,
            },
          });
          capturedHandlers?.onChoiceRequired(next);
        });
        expect(result.current.pendingChoice).toBe(next);
        expect(result.current.decisionPhaseTimeoutWarning?.data.phase).toBe('territory_processing');
        act(() => capturedHandlers?.onChoiceCanceled(next.id));
        expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
      });

      it('retires a player-wide warning received with the old prompt in the same batch', async () => {
        const { result } = await openPrompt();
        act(() => {
          warn();
          capturedHandlers?.onChoiceRequired({ ...offer, id: 'next' });
        });
        expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
      });

      it('keeps the new warning if the server replaces the prompt during a send', async () => {
        const { result, reply } = await openPrompt();
        act(() => warn());
        mockRespondToChoice.mockImplementationOnce(() => {
          capturedHandlers?.onChoiceRequired({ ...offer, id: 'next' });
          warn('next');
        });
        act(() => reply(offer, selected));
        expect(result.current.decisionPhaseTimeoutWarning?.data.choiceId).toBe('next');
      });

      it('leaves a different cancellation and a failed send harmless', async () => {
        const { result, reply } = await openPrompt();
        act(() => warn(offer.id));
        act(() => capturedHandlers?.onChoiceCanceled('other'));
        expect(result.current.decisionPhaseTimeoutWarning?.data.choiceId).toBe(offer.id);
        mockRespondToChoice.mockImplementationOnce(() => {
          throw new Error('offline');
        });
        expect(() => act(() => reply(offer, selected))).toThrow('offline');
        expect(result.current.decisionPhaseTimeoutWarning?.data.choiceId).toBe(offer.id);
      });

      it('preserves a standalone player-wide warning and a different player warning', async () => {
        const { result } = await openPrompt();
        act(() => capturedHandlers?.onChoiceCanceled(offer.id));
        act(() => warn(undefined, 2));
        expect(result.current.decisionPhaseTimeoutWarning?.data.playerNumber).toBe(2);
        act(() => {
          capturedHandlers?.onChoiceRequired(offer);
          capturedHandlers?.onChoiceCanceled(offer.id);
        });
        expect(result.current.decisionPhaseTimeoutWarning?.data.playerNumber).toBe(2);
      });
    });

    describe('choice on connection loss', () => {
      it.each(['transport', 'reconnecting', 'disconnected', 'manual retry'] as const)(
        'blocks the stale click after %s and takes a reissued choice once',
        async (event) => {
          const { result, reply } = await openPrompt();
          const previous = result.current.gameState;
          if (event === 'manual retry') {
            await act(async () => result.current.connectToGame('a'));
            act(() => reply(offer, selected));
          } else {
            act(() => {
              if (event === 'transport') capturedHandlers?.onDisconnect('transport close');
              else capturedHandlers?.onConnectionStatusChange?.(event);
              reply(offer, selected);
            });
          }
          expect(mockRespondToChoice).not.toHaveBeenCalled();
          expect(result.current.gameState).toBe(previous);
          expect(result.current.pendingChoice).toBeNull();
          expect(result.current.choiceDeadline).toBeNull();
          const reissued = { ...offer, timeoutMs: 1500 };
          act(() => {
            capturedHandlers?.onConnectionStatusChange?.('connected');
            reply(offer, selected);
            board('a');
            capturedHandlers?.onChoiceRequired(reissued);
            reply(offer, selected);
          });
          expect(mockRespondToChoice).not.toHaveBeenCalled();
          expect(result.current.pendingChoice).toBe(reissued);
          expect(result.current.choiceDeadline).toEqual(expect.any(Number));
          act(() => {
            result.current.respondToChoice(reissued, selected);
            result.current.respondToChoice(reissued, selected);
          });
          expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
          expect(mockRespondToChoice).toHaveBeenCalledWith(reissued, selected);
        }
      );

      it('closes the old prompt and warning even without a click', async () => {
        const { result } = await openPrompt();
        act(() =>
          capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
            type: 'decision_phase_timeout_warning',
            timestamp: '2026-01-01T00:00:00Z',
            data: { gameId: 'a', playerNumber: 1, phase: 'line_processing', remainingMs: 1000 },
          })
        );
        expect(result.current.decisionPhaseTimeoutWarning).not.toBeNull();
        act(() => capturedHandlers?.onDisconnect('transport close'));
        expect(result.current.pendingChoice).toBeNull();
        expect(result.current.choiceDeadline).toBeNull();
        expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
      });
    });

    it('warns once when a choice never left this device and waits for a fresh prompt', async () => {
      const { result, reply } = await openPrompt();
      mockRespondToChoice.mockReturnValueOnce(false);
      act(() => {
        reply(offer, selected);
        reply(offer, selected);
      });
      expect(mockToast.error).toHaveBeenCalledWith(
        'Choice not sent. Check the board after reconnecting.',
        { id: 'choice-offline' }
      );
      expect(result.current.pendingChoice).toBeNull();
      expect(result.current.choiceDeadline).toBeNull();
      expect(mockRespondToChoice).toHaveBeenCalledTimes(1);

      const reissued = { ...offer };
      act(() => capturedHandlers?.onChoiceRequired(reissued));
      mockRespondToChoice.mockReturnValueOnce(true);
      act(() => result.current.respondToChoice(reissued, selected));
      expect(mockRespondToChoice).toHaveBeenCalledTimes(2);
      expect(mockToast.error).toHaveBeenCalledTimes(1);
    });

    it('does not attach a failed send to a replacement choice', async () => {
      const { result, reply } = await openPrompt();
      const next = { ...offer };
      mockRespondToChoice.mockImplementationOnce(() => {
        capturedHandlers?.onChoiceRequired(next);
        return false;
      });
      act(() => reply(offer, selected));
      expect(result.current.pendingChoice).toBe(next);
      expect(mockToast.error).not.toHaveBeenCalled();
    });

    it('submits once for rapid duplicate selections before React renders', async () => {
      const { result, reply } = await openPrompt();
      act(() => {
        reply(offer, selected);
        reply(offer, selected);
      });
      expect(mockRespondToChoice).toHaveBeenCalledTimes(1);
      expect(result.current.pendingChoice).toBeNull();
    });

    it('does not send an old selection to the new room even with a reused ID', async () => {
      const { result, reply } = await openPrompt();
      await act(async () => result.current.connectToGame('b'));
      const next = { ...offer, gameId: 'b' };
      act(() => {
        board('b');
        capturedHandlers?.onChoiceRequired(next);
        reply(offer, selected);
      });
      expect(mockRespondToChoice).not.toHaveBeenCalled();
      expect(result.current.pendingChoice).toBe(next);
      expect(result.current.choiceDeadline).toEqual(expect.any(Number));
    });

    it('preserves a new prompt delivered during a submission', async () => {
      const { result, reply } = await openPrompt();
      const next = { ...offer, id: 'next' };
      mockRespondToChoice.mockImplementationOnce(() => capturedHandlers?.onChoiceRequired(next));
      act(() => reply(offer, selected));
      expect(result.current.pendingChoice).toBe(next);
      expect(result.current.choiceDeadline).toEqual(expect.any(Number));
    });

    it.each(['cancel', 'snapshot', 'game over', 'leave'])(
      'drops a reply after %s',
      async (event) => {
        const { result, reply } = await openPrompt();
        act(() => {
          if (event === 'cancel') capturedHandlers?.onChoiceCanceled(offer.id);
          if (event === 'snapshot') board('a');
          if (event === 'leave') result.current.disconnect();
          if (event === 'game over')
            capturedHandlers?.onGameOver({
              type: 'game_over',
              timestamp: '2026-01-01T00:00:00Z',
              data: {
                gameId: 'a',
                gameState: createMockGameState({ id: 'a' }),
                gameResult: {
                  reason: 'draw',
                  finalScore: { ringsRemaining: {}, ringsEliminated: {}, territorySpaces: {} },
                },
              },
            });
          reply(offer, selected);
        });
        expect(mockRespondToChoice).not.toHaveBeenCalled();
        expect(result.current.pendingChoice).toBeNull();
        expect(result.current.choiceDeadline).toBeNull();
      }
    );

    it('keeps the offer usable after a synchronous send failure', async () => {
      const { result, reply } = await openPrompt();
      mockRespondToChoice.mockImplementationOnce(() => {
        throw new Error('send failed');
      });
      expect(() => reply(offer, selected)).toThrow('send failed');
      expect(result.current.pendingChoice).toBe(offer);
      act(() => reply(offer, selected));
      expect(mockRespondToChoice).toHaveBeenCalledTimes(2);
      expect(result.current.pendingChoice).toBeNull();
    });
  });

  describe('WebSocket connection', () => {
    it('should connect to correct WebSocket URL', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-456');
      });

      expect(mockConnect).toHaveBeenCalledWith('game-456');
    });

    it('should reconnect on connection loss', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Simulate connection status change to connected
      act(() => {
        capturedHandlers?.onConnectionStatusChange?.('connected');
      });

      // Simulate connection loss
      act(() => {
        capturedHandlers?.onDisconnect('transport error');
        capturedHandlers?.onConnectionStatusChange?.('disconnected');
      });

      expect(result.current.connectionStatus).toBe('disconnected');
      expect(result.current.lastHeartbeatAt).toBeNull();
    });

    it('should send messages through WebSocket', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Simulate successful connection by setting gameId via game state
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: {
              id: 'game-123',
              boardType: 'square8' as const,
              currentPlayer: 1,
              currentPhase: 'ring_placement' as const,
            } as any,
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      act(() => {
        result.current.sendChatMessage('Hello World');
      });

      expect(mockSendChatMessage).toHaveBeenCalledWith('Hello World');
    });

    it('should handle WebSocket errors gracefully', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const errorPayload = {
        type: 'error' as const,
        code: 'GAME_NOT_FOUND',
        event: 'join_game',
        message: 'Game not found',
      };

      act(() => {
        capturedHandlers?.onError(errorPayload);
      });

      await waitFor(() => {
        expect(result.current.error).toBe('Game not found');
        expect((mockToast as any).error).toHaveBeenCalledWith('Game not found', {
          id: 'game-error:Game not found',
        });
      });
    });
  });

  describe('Error handling', () => {
    it('should handle WebSocket connection errors', async () => {
      mockConnect.mockRejectedValueOnce(new Error('Connection refused'));

      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      await waitFor(() => {
        expect(result.current.error).toBe('Connection refused');
        expect(result.current.isConnecting).toBe(false);
        expect(result.current.connectionStatus).toBe('disconnected');
      });
    });

    it('should handle malformed WebSocket messages', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Send malformed error payload
      act(() => {
        capturedHandlers?.onError({ message: 'Unknown error' });
      });

      await waitFor(() => {
        expect(result.current.error).toBe('Unknown error');
      });
    });

    it('should recover from temporary failures', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Simulate temporary error
      act(() => {
        capturedHandlers?.onError({ message: 'Temporary error' });
      });

      expect(result.current.error).toBe('Temporary error');

      // Send successful game state update to recover
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: {
              id: 'game-123',
              boardType: 'square8',
              currentPlayer: 1,
              currentPhase: 'ring_placement',
              players: [],
              board: {
                stacks: {},
                markers: {},
                collapsedSpaces: {},
                territories: {},
                formedLines: [],
                eliminatedRings: {},
                size: 8,
                type: 'square8',
              },
              moveHistory: [],
              turnNumber: 1,
            } as any,
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      await waitFor(() => {
        expect(result.current.error).toBeNull();
        expect(result.current.gameState).not.toBeNull();
      });
    });
  });

  describe('Additional functionality', () => {
    it('should handle game over events', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const gameOverPayload: GameOverMessage = {
        type: 'game_over',
        data: {
          gameId: 'game-123',
          gameState: {} as any,
          gameResult: {
            winner: 1,
            reason: 'ring_elimination',
            finalScore: {
              ringsEliminated: { 1: 5, 2: 3 },
              territorySpaces: { 1: 0, 2: 0 },
              ringsRemaining: { 1: 5, 2: 3 },
            },
          },
        },
        timestamp: new Date().toISOString(),
      };

      act(() => {
        capturedHandlers?.onGameOver(gameOverPayload);
      });

      await waitFor(() => {
        expect(result.current.victoryState).toEqual({
          winner: 1,
          reason: 'ring_elimination',
          finalScore: {
            ringsEliminated: { 1: 5, 2: 3 },
            territorySpaces: { 1: 0, 2: 0 },
            ringsRemaining: { 1: 5, 2: 3 },
          },
        });
      });
    });

    it('should handle player choice required', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const choice: PlayerChoice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-123',
        prompt: 'Choose line formation order',
        options: [lineOption()],
      } as PlayerChoice;

      act(() => {
        capturedHandlers?.onChoiceRequired(choice);
      });

      expect(result.current.pendingChoice).toEqual(choice);
    });

    it('shows each chat ID once including identical lines, history replay and legacy fallback', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );
      const { result } = renderHook(() => useGame(), { wrapper });
      await act(async () => {
        await result.current.connectToGame('game-123');
      });
      const message = {
        id: 'one',
        gameId: 'game-123',
        username: 'Alice',
        userId: 'a',
        message: 'gg',
        createdAt: '2026-01-01T00:00:00Z',
      };
      const repeat = { ...message, id: 'two' };
      const mirror = { sender: 'Alice', text: 'gg', timestamp: message.createdAt };
      act(() => {
        capturedHandlers!.onChatMessagePersisted!(message);
        capturedHandlers!.onChatMessage(mirror);
      });
      expect(result.current.chatMessages).toHaveLength(1);
      act(() => {
        capturedHandlers!.onChatMessagePersisted!(repeat);
        capturedHandlers!.onChatMessage(mirror);
        capturedHandlers!.onChatHistory!({
          gameId: message.gameId,
          messages: [message, repeat, { ...message, id: 'three' }],
        });
        capturedHandlers!.onChatMessage({ ...mirror, text: 'unsaved' });
      });
      expect(result.current.chatMessages.map((m) => m.text)).toEqual(['gg', 'gg', 'gg', 'unsaved']);
    });

    it('should handle chat messages', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onChatMessage({
          sender: 'Player1',
          text: 'Good game!',
          timestamp: new Date().toISOString(),
        });
      });

      expect(result.current.chatMessages).toHaveLength(1);
      expect(result.current.chatMessages[0]).toEqual({
        sender: 'Player1',
        text: 'Good game!',
      });
    });

    it('should disconnect and clear state', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Add some state
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: {
              id: 'game-123',
              boardType: 'square8',
              currentPlayer: 1,
              currentPhase: 'ring_placement',
            } as any,
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      act(() => {
        result.current.disconnect();
      });

      expect(mockDisconnect).toHaveBeenCalled();
      expect(result.current.gameId).toBeNull();
      expect(result.current.gameState).toBeNull();
      expect(result.current.connectionStatus).toBe('disconnected');
    });

    it('should handle connection status changes', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onConnectionStatusChange?.('reconnecting');
      });

      expect(result.current.connectionStatus).toBe('reconnecting');
      expect(result.current.isConnecting).toBe(true);
    });
  });

  describe('Additional coverage - Choice handling', () => {
    it('should respond to choices', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Join an active game before the server offers the choice.
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: createMockGameState({ id: 'game-123', gameStatus: 'active' }),
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      const choice: PlayerChoice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-123',
        prompt: 'Choose line',
        options: [lineOption('move-1')],
      } as PlayerChoice;

      act(() => {
        capturedHandlers?.onChoiceRequired(choice);
      });

      expect(result.current.pendingChoice).toEqual(choice);

      act(() => {
        result.current.respondToChoice(choice, { moveId: 'move-1' });
      });

      expect(mockRespondToChoice).toHaveBeenCalledWith(choice, { moveId: 'move-1' });
      expect(result.current.pendingChoice).toBeNull();
    });

    it('should handle choice cancellation', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      const choice: PlayerChoice = {
        id: 'choice-1',
        playerNumber: 1,
        type: 'line_order',
        gameId: 'game-123',
        prompt: 'Choose line',
        options: [lineOption()],
      } as PlayerChoice;

      act(() => {
        capturedHandlers?.onChoiceRequired(choice);
      });

      expect(result.current.pendingChoice).toEqual(choice);

      act(() => {
        capturedHandlers?.onChoiceCanceled('choice-1');
      });

      expect(result.current.pendingChoice).toBeNull();
    });
  });

  describe('Additional coverage - Rematch functionality', () => {
    const receiveOffer = () =>
      capturedHandlers?.onRematchRequested?.({
        id: 'request-123',
        gameId: 'game-123',
        requesterId: 'user-1',
        requesterUsername: 'Player1',
        expiresAt: '2026-01-01T00:01:00Z',
      });

    it('should request rematch', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Set gameId via game state
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: createTestGameState({ id: 'game-123', gameStatus: 'completed' }),
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      act(() => {
        result.current.requestRematch();
      });

      expect(mockRequestRematch).toHaveBeenCalled();
    });

    it('should accept rematch', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(receiveOffer);
      act(() => {
        result.current.acceptRematch('request-123');
      });

      expect(mockRespondToRematch).toHaveBeenCalledWith('request-123', true);
    });

    it('should decline rematch', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(receiveOffer);
      act(() => {
        result.current.declineRematch('request-123');
      });

      expect(mockRespondToRematch).toHaveBeenCalledWith('request-123', false);
    });

    it('should handle rematch events', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Simulate rematch request
      act(() => {
        capturedHandlers?.onRematchRequested?.({
          id: 'rematch-1',
          gameId: 'game-123',
          requesterId: 'user-1',
          requesterUsername: 'Player1',
          expiresAt: new Date().toISOString(),
        });
      });

      expect(result.current.pendingRematchRequest).toBeTruthy();
      expect(result.current.pendingRematchRequest?.id).toBe('rematch-1');

      // Legacy games can use UUIDs.
      const destination = 'a643e878-3050-4bc2-9b83-46af689ebc3d';
      act(() => {
        capturedHandlers?.onRematchResponse?.({
          requestId: 'rematch-1',
          gameId: 'game-123',
          status: 'accepted',
          newGameId: destination,
        });
      });

      expect(result.current.rematchGameId).toBe(destination);
      expect(result.current.pendingRematchRequest).toBeNull();
    });
  });

  describe('Additional coverage - Chat history', () => {
    it('should handle chat history', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onChatHistory?.({
          gameId: 'game-123',
          messages: [
            {
              id: 'msg-1',
              gameId: 'game-123',
              userId: 'user-1',
              username: 'Player1',
              message: 'Hello',
              createdAt: new Date().toISOString(),
            },
            {
              id: 'msg-2',
              gameId: 'game-123',
              userId: 'user-2',
              username: 'Player2',
              message: 'Hi',
              createdAt: new Date().toISOString(),
            },
          ],
        });
      });

      expect(result.current.chatMessages).toHaveLength(2);
      expect(result.current.chatMessages[0].text).toBe('Hello');
      expect(result.current.chatMessages[1].text).toBe('Hi');
    });

    it('should handle persisted chat messages', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onChatMessagePersisted?.({
          id: 'msg-1',
          gameId: 'game-123',
          userId: 'user-1',
          username: 'Player1',
          message: 'Persisted message',
          createdAt: new Date().toISOString(),
        });
      });

      expect(result.current.chatMessages).toHaveLength(1);
      expect(result.current.chatMessages[0].text).toBe('Persisted message');
    });
  });

  describe('Additional coverage - Decision phase timeout', () => {
    it('should handle decision phase timeout warning', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
          type: 'decision_phase_timeout_warning',
          data: {
            gameId: 'game-123',
            playerNumber: 1,
            phase: 'line_processing',
            remainingMs: 10000,
          },
          timestamp: new Date().toISOString(),
        });
      });

      expect(result.current.decisionPhaseTimeoutWarning).toBeTruthy();
      expect(result.current.decisionPhaseTimeoutWarning?.data.remainingMs).toBe(10000);
    });

    it('should handle decision phase timed out', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Set a timeout warning first
      act(() => {
        capturedHandlers?.onDecisionPhaseTimeoutWarning?.({
          type: 'decision_phase_timeout_warning',
          data: {
            gameId: 'game-123',
            playerNumber: 1,
            phase: 'line_processing',
            remainingMs: 10000,
          },
          timestamp: new Date().toISOString(),
        });
      });

      expect(result.current.decisionPhaseTimeoutWarning).toBeTruthy();

      // Simulate timeout
      act(() => {
        capturedHandlers?.onDecisionPhaseTimedOut?.({
          type: 'decision_phase_timed_out',
          data: {
            gameId: 'game-123',
            playerNumber: 1,
            phase: 'line_processing',
            autoSelectedMoveId: 'move-1',
            reason: 'Timeout',
          },
          timestamp: new Date().toISOString(),
        });
      });

      expect(result.current.decisionPhaseTimeoutWarning).toBeNull();
    });
  });

  describe('Additional coverage - Position evaluation', () => {
    it('should handle position evaluation events', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onPositionEvaluation?.({
          type: 'position_evaluation',
          data: {
            gameId: 'game-123',
            moveNumber: 1,
            evaluation: {
              player1Advantage: 0.25,
              bestMove: { x: 3, y: 4 },
            },
          } as any,
          timestamp: new Date().toISOString(),
        });
      });

      expect(result.current.evaluationHistory).toHaveLength(1);
      expect(result.current.evaluationHistory[0].gameId).toBe('game-123');
    });
  });
});

describe('GameContext - Submit moves', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    capturedHandlers = null;
    mockConnect.mockResolvedValue(undefined);
  });

  describe('move recovery', () => {
    beforeEach(() => {
      jest.useFakeTimers();
      mockConnectionStatus = 'disconnected';
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    it('sends the same recording with automatic passes as with manual play', async () => {
      const { moves, states } = replayGameNotation(SAMPLE_HEX8_RGN);
      const play = async (automatic: boolean) => {
        mockSubmitMove.mockClear();
        jest.setSystemTime(new Date('2026-01-01T00:00:00Z'));
        const { result, unmount } = renderHook(
          () => {
            const game = useGame();
            useAutoAdvancePhases(game.gameState, game.validMoves, automatic, game.submitMove);
            return game;
          },
          { wrapper: GameProvider }
        );
        const gameId = states[0].id;
        await act(async () => result.current.connectToGame(gameId));
        for (const [index, move] of moves.entries()) {
          const gameState = states[index];
          // The host offers explicit pass records even when the board has no targets.
          const pass = move.type === 'no_line_action' || move.type === 'no_territory_action';
          const validMoves = pass ? [move] : getValidMoves(gameState);
          if (move.type === 'skip_capture') {
            expect(validMoves.some((m) => m.type === 'overtaking_capture')).toBe(true);
          }
          act(() => {
            capturedHandlers?.onGameState({
              type: 'game_update',
              timestamp: new Date().toISOString(),
              data: { gameId, gameState, validMoves },
            });
          });
          act(() => {
            jest.advanceTimersByTime(150);
          });
          if (!automatic || !pass) {
            expect(mockSubmitMove).toHaveBeenCalledTimes(index);
            // Manual passes use the same public action shape as the board. Let
            // GameContext assign its own ID, timestamp and sequence number.
            const action = pass ? { type: move.type, player: move.player, to: move.to } : move;
            act(() => result.current.submitMove(action));
          }
          expect(mockSubmitMove).toHaveBeenCalledTimes(index + 1);
        }
        unmount();
        return mockSubmitMove.mock.calls.map(([move]) => move as Move);
      };

      const manual = await play(false);
      const automatic = await play(true);
      expect(automatic.filter((move) => move.type.startsWith('no_'))).toHaveLength(4);
      expect(JSON.stringify(automatic)).toBe(JSON.stringify(manual));
      const notation = (history: Move[]) =>
        serializeGameNotation({ boardType: 'hex8', numPlayers: 2, moves: history });
      expect(notation(automatic)).toBe(notation(manual));
      const replay = replayGameNotation(notation(automatic));
      expect(replay.states.map(fingerprintGameState)).toEqual(states.map(fingerprintGameState));
    });

    function snapshot() {
      capturedHandlers?.onGameState({
        type: 'game_update',
        timestamp: '2026-01-01T00:00:00Z',
        data: {
          gameId: 'a',
          gameState: createMockGameState({ id: 'a', currentPhase: 'movement' }),
          validMoves: [
            {
              id: 'pass',
              type: 'no_movement_action',
              player: 1,
              to: { x: 0, y: 0 },
              moveNumber: 1,
              timestamp: new Date(0),
              thinkTime: 0,
            },
          ],
        },
      });
    }

    it.each(['disconnect', 'reconnecting', 'manual retry'])(
      'keeps the board and delivers a pass on the same turn after %s',
      async (cause) => {
        const { result } = renderHook(
          () => {
            const game = useGame();
            useAutoAdvancePhases(game.gameState, game.validMoves, true, game.submitMove);
            return game;
          },
          { wrapper: GameProvider }
        );
        await act(async () => result.current.connectToGame('a'));
        act(snapshot);
        const previous = result.current.gameState;
        expect(previous?.id).toBe('a');
        act(() => {
          jest.advanceTimersByTime(100);
        });
        if (cause === 'manual retry') await act(async () => result.current.connectToGame('a'));
        else
          act(() => {
            if (cause === 'disconnect') capturedHandlers?.onDisconnect('io client disconnect');
            else capturedHandlers?.onConnectionStatusChange?.('reconnecting');
          });
        act(() => {
          jest.advanceTimersByTime(200);
        });
        act(() => capturedHandlers?.onConnectionStatusChange?.('connected'));
        act(() => {
          jest.advanceTimersByTime(200);
        });
        expect(result.current.gameState).toBe(previous);
        expect(mockSubmitMove).not.toHaveBeenCalled();
        const staleMoves = result.current.validMoves;
        act(snapshot);
        act(() => {
          jest.advanceTimersByTime(150);
        });
        expect(mockSubmitMove).toHaveBeenCalledWith(
          expect.objectContaining({ type: 'no_movement_action', player: 1 })
        );
        expect(staleMoves).toBeNull();
        act(snapshot);
        act(() => {
          jest.advanceTimersByTime(300);
        });
        expect(mockSubmitMove).toHaveBeenCalledTimes(1);
      }
    );
  });

  describe('move ownership', () => {
    const move = { type: 'place_ring', to: { x: 3, y: 4 }, player: 1, placementCount: 2 } as const;
    const timestamp = '2026-01-01T00:00:00Z';
    function board(gameId: string, patch: Partial<GameState> = {}) {
      capturedHandlers?.onGameState({
        type: 'game_update',
        timestamp,
        data: {
          gameId,
          gameState: createMockGameState({ id: gameId, ...patch }),
          validMoves: [],
        },
      });
    }
    function send(ctx: ReturnType<typeof useGame>) {
      ctx.submitMove(move);
      ctx.submitMoveById('line');
    }

    it.each(['same room', 'different room'])(
      'drops delayed clicks on a new board in the %s',
      async (where) => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => board('a'));
        const old = result.current;
        const next = where === 'same room' ? 'a' : 'b';
        if (next === 'b') await act(async () => result.current.connectToGame(next));
        act(() => {
          board(next, { currentPhase: 'movement' });
          send(old);
        });
        send(old);
        expect(mockSubmitMove).not.toHaveBeenCalled();
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
        send(result.current);
        expect(mockSubmitMove).toHaveBeenCalledWith(
          expect.objectContaining({ ...move, moveNumber: 1 })
        );
        expect(mockSubmitMoveById).toHaveBeenCalledWith('line');
      }
    );

    it.each(['leave', 'disconnect', 'game over', 'paused', 'completed'] as const)(
      'retires move commands on %s',
      async (event) => {
        const { result } = renderHook(useGame, { wrapper: GameProvider });
        await act(async () => result.current.connectToGame('a'));
        act(() => board('a'));
        const old = result.current;
        act(() => {
          if (event === 'leave') old.disconnect();
          else if (event === 'disconnect') capturedHandlers?.onDisconnect('io client disconnect');
          else if (event === 'game over')
            capturedHandlers?.onGameOver({
              type: 'game_over',
              timestamp,
              data: {
                gameId: 'a',
                gameState: createMockGameState({ id: 'a', gameStatus: 'completed' }),
                gameResult: {
                  reason: 'draw',
                  finalScore: { ringsRemaining: {}, ringsEliminated: {}, territorySpaces: {} },
                },
              },
            });
          else board('a', { gameStatus: event });
          send(old);
        });
        if (event !== 'leave') send(result.current);
        expect(mockSubmitMove).not.toHaveBeenCalled();
        expect(mockSubmitMoveById).not.toHaveBeenCalled();
      }
    );

    it('keeps current commands usable after a foreign snapshot and unrelated chat events', async () => {
      const { result } = renderHook(useGame, { wrapper: GameProvider });
      await act(async () => result.current.connectToGame('a'));
      act(() => board('a'));
      const current = result.current;
      act(() => {
        board('b');
        capturedHandlers?.onChatMessage({ sender: 'player', text: 'hello', timestamp });
      });
      send(current);
      expect(mockSubmitMove).toHaveBeenCalledTimes(1);
      expect(mockSubmitMoveById).toHaveBeenCalledTimes(1);
    });
  });

  describe('Submit moves', () => {
    it('should submit moves through connection', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      // Set a mock game state to provide moveHistory context
      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: createMockGameState(),
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      act(() => {
        result.current.submitMove({
          type: 'place_ring',
          player: 1,
          to: { x: 3, y: 4 },
        });
      });

      expect(mockSubmitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          player: 1,
          to: { x: 3, y: 4 },
        })
      );
    });

    it('should submit authoritative moves by id through connection', async () => {
      const wrapper = ({ children }: { children: React.ReactNode }) => (
        <GameProvider>{children}</GameProvider>
      );

      const { result } = renderHook(() => useGame(), { wrapper });

      await act(async () => {
        await result.current.connectToGame('game-123');
      });

      act(() => {
        capturedHandlers?.onGameState({
          type: 'game_update',
          data: {
            gameId: 'game-123',
            gameState: createMockGameState(),
            validMoves: [],
          },
          timestamp: new Date().toISOString(),
        });
      });

      act(() => {
        result.current.submitMoveById('territory-move-1');
      });

      expect(mockSubmitMoveById).toHaveBeenCalledWith('territory-move-1');
    });
  });
});

describe('GameContext - Player disconnect/reconnect events', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    capturedHandlers = null;
    mockConnect.mockResolvedValue(undefined);
  });

  it('rebuilds three-seat presence after a reconnect without interrupting the active player', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );
    const { result } = renderHook(() => useGame(), { wrapper });
    const gameId = 'game-123';
    const timestamp = new Date().toISOString();
    const players = [1, 2, 3].map((playerNumber) => ({
      id: 'user-' + playerNumber,
      username: 'Seat ' + playerNumber,
      playerNumber,
      type: 'human' as const,
      isReady: true,
      timeRemaining: 60000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const gameState = createMockGameState({ players, maxPlayers: 3, currentPlayer: 2 });
    const snapshot = () =>
      capturedHandlers?.onGameState({
        type: 'game_update',
        timestamp,
        data: { gameId, gameState, validMoves: [] },
      });
    const away = (seat: number, ms: number) =>
      capturedHandlers?.onPlayerDisconnected?.({
        type: 'player_disconnected',
        timestamp,
        data: {
          gameId,
          player: { id: 'user-' + seat, username: 'Seat ' + seat },
          reconnectionWindowMs: ms,
        },
      });
    await act(async () => {
      await result.current.connectToGame(gameId);
    });
    act(() => {
      snapshot();
      away(2, 30000);
    });
    expect(result.current.disconnectedOpponents.map((p) => p.id)).toEqual(['user-2']);
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
    });
    expect(result.current.disconnectedOpponents).toEqual([]);
    // Seat two returned and seat three left while the viewer was offline.
    act(() => {
      snapshot();
      away(3, 18000);
    });
    expect(result.current.disconnectedOpponents.map((p) => p.id)).toEqual(['user-3']);
    expect(result.current.gameState?.currentPlayer).toBe(2);
    expect(mockToast).toHaveBeenCalledWith(
      expect.stringContaining('18 seconds to return'),
      expect.anything()
    );
    act(() => {
      capturedHandlers?.onPlayerReconnected?.({
        type: 'player_reconnected',
        timestamp,
        data: { gameId, player: { id: 'user-3', username: 'Seat 3' }, playerNumber: 3 },
      });
    });
    expect(result.current.disconnectedOpponents).toEqual([]);
    expect(result.current.gameState?.currentPlayer).toBe(2);
    act(() => {
      away(3, 30000);
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
      snapshot();
    });
    expect(result.current.disconnectedOpponents).toEqual([]);
  });

  it('should track disconnected players on player_disconnected event', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    expect(result.current.disconnectedOpponents).toEqual([]);

    act(() => {
      capturedHandlers?.onPlayerDisconnected?.({
        type: 'player_disconnected',
        data: {
          gameId: 'game-123',
          player: {
            id: 'user-2',
            username: 'Player2',
          },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.disconnectedOpponents).toHaveLength(1);
    expect(result.current.disconnectedOpponents[0].id).toBe('user-2');
    expect(result.current.disconnectedOpponents[0].username).toBe('Player2');
    expect(result.current.disconnectedOpponents[0].disconnectedAt).toBeDefined();
  });

  it('should not add duplicate disconnected players', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    const disconnectPayload = {
      type: 'player_disconnected' as const,
      data: {
        gameId: 'game-123',
        player: { id: 'user-2', username: 'Player2' },
      },
      timestamp: new Date().toISOString(),
    };

    act(() => {
      capturedHandlers?.onPlayerDisconnected?.(disconnectPayload);
    });

    act(() => {
      capturedHandlers?.onPlayerDisconnected?.(disconnectPayload);
    });

    expect(result.current.disconnectedOpponents).toHaveLength(1);
  });

  it('should remove player from disconnected list on player_reconnected event', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    // First disconnect
    act(() => {
      capturedHandlers?.onPlayerDisconnected?.({
        type: 'player_disconnected',
        data: {
          gameId: 'game-123',
          player: { id: 'user-2', username: 'Player2' },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.disconnectedOpponents).toHaveLength(1);

    // Then reconnect
    act(() => {
      capturedHandlers?.onPlayerReconnected?.({
        type: 'player_reconnected',
        data: {
          gameId: 'game-123',
          playerNumber: 2,
          player: { id: 'user-2', username: 'Player2' },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.disconnectedOpponents).toHaveLength(0);
  });

  it('should show toast on player disconnect', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    act(() => {
      capturedHandlers?.onPlayerDisconnected?.({
        type: 'player_disconnected',
        data: {
          gameId: 'game-123',
          player: { id: 'user-2', username: 'Player2' },
          reconnectionWindowMs: 30000,
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(mockToast).toHaveBeenCalledWith(
      'Player2 lost their connection. They have 30 seconds to return.',
      expect.objectContaining({ id: 'disconnect-user-2' })
    );
  });

  it('should show success toast on player reconnect', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    act(() => {
      capturedHandlers?.onPlayerReconnected?.({
        type: 'player_reconnected',
        data: {
          gameId: 'game-123',
          playerNumber: 2,
          player: { id: 'user-2', username: 'Player2' },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect((mockToast as any).success).toHaveBeenCalledWith(
      'Player2 reconnected',
      expect.any(Object)
    );
  });

  it('should clear disconnected opponents on disconnect', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    act(() => {
      capturedHandlers?.onPlayerDisconnected?.({
        type: 'player_disconnected',
        data: {
          gameId: 'game-123',
          player: { id: 'user-2', username: 'Player2' },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.disconnectedOpponents).toHaveLength(1);

    act(() => {
      result.current.disconnect();
    });

    expect(result.current.disconnectedOpponents).toEqual([]);
  });
});

describe('GameContext - gameEndedByAbandonment', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    capturedHandlers = null;
    mockConnect.mockResolvedValue(undefined);
  });

  it('should return true when victory reason is abandonment', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    expect(result.current.gameEndedByAbandonment).toBe(false);

    act(() => {
      capturedHandlers?.onGameOver({
        type: 'game_over',
        data: {
          gameId: 'game-123',
          gameState: {} as any,
          gameResult: {
            winner: 1,
            reason: 'abandonment',
            finalScore: {
              ringsEliminated: { 1: 0, 2: 0 },
              territorySpaces: { 1: 0, 2: 0 },
              ringsRemaining: { 1: 18, 2: 18 },
            },
          },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.gameEndedByAbandonment).toBe(true);
  });

  it('should return false when victory reason is not abandonment', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    act(() => {
      capturedHandlers?.onGameOver({
        type: 'game_over',
        data: {
          gameId: 'game-123',
          gameState: {} as any,
          gameResult: {
            winner: 1,
            reason: 'ring_elimination',
            finalScore: {
              ringsEliminated: { 1: 5, 2: 10 },
              territorySpaces: { 1: 0, 2: 0 },
              ringsRemaining: { 1: 13, 2: 8 },
            },
          },
        },
        timestamp: new Date().toISOString(),
      });
    });

    expect(result.current.gameEndedByAbandonment).toBe(false);
  });
});

describe('GameContext - Reconnection toast behavior', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    capturedHandlers = null;
    mockConnect.mockResolvedValue(undefined);
  });

  it('leaves a lost connection to the page instead of a toast', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    // First connect
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
    });

    // Simulate reconnecting
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
      capturedHandlers?.onError(new ServerUnreachableError(new Error('websocket error')));
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
    });

    expect(mockToast).not.toHaveBeenCalled();
    expect(mockToast.error).not.toHaveBeenCalled();
    expect(result.current.error).toMatch(/could not be reached/);
    expect(result.current.connectionStatus).toBe('reconnecting');
    expect(result.current.isConnecting).toBe(true);
  });

  it('should show reconnected toast on successful reconnection after previous connection', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    // The first join is confirmed by the room, after the socket connects.
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
      capturedHandlers?.onGameState({
        type: 'game_update',
        data: { gameId: 'game-123', gameState: createMockGameState(), validMoves: [] },
        timestamp: new Date().toISOString(),
      });
    });

    // Simulate disconnect then reconnecting
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
    });

    // Simulate successful reconnect
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
    });

    expect((mockToast as any).success).toHaveBeenCalledWith(
      'Reconnected!',
      expect.objectContaining({ id: 'reconnecting' })
    );
  });

  it('should not show reconnected toast on first connection', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    (mockToast as any).success.mockClear();

    // First connection
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
    });

    // Should not show "Reconnected!" on first connection
    expect((mockToast as any).success).not.toHaveBeenCalledWith('Reconnected!', expect.any(Object));
  });

  it('should clear error when connection status changes from reconnecting to connected', async () => {
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <GameProvider>{children}</GameProvider>
    );

    const { result } = renderHook(() => useGame(), { wrapper });

    await act(async () => {
      await result.current.connectToGame('game-123');
    });

    // Simulate initial connection
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
    });

    // Simulate an error during reconnection
    act(() => {
      capturedHandlers?.onError({ message: 'Connection temporarily lost' });
    });

    expect(result.current.error).toBe('Connection temporarily lost');

    // Simulate reconnecting status
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('reconnecting');
    });

    // Error should still be present during reconnection
    expect(result.current.error).toBe('Connection temporarily lost');

    // Simulate successful reconnection
    act(() => {
      capturedHandlers?.onConnectionStatusChange?.('connected');
    });

    // Error should be cleared immediately when reconnection succeeds
    expect(result.current.error).toBeNull();
  });
});
