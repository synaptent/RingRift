/**
 * Unit tests for useBackendTelemetry hook
 *
 * Tests cover:
 * - Initial state values
 * - Mark weird state resign reported
 * - Get weird state context
 * - Calibration event handling
 *
 * Note: The hook uses refs internally for weird state tracking, so rerender-based
 * tests for weirdStateType changes are not straightforward. We test the API contract
 * of the hook (markWeirdStateResignReported, getWeirdStateContext) and the
 * calibration event emission logic.
 *
 * @jest-environment jsdom
 */

import { renderHook, act, waitFor } from '@testing-library/react';
import { useBackendTelemetry } from '../../src/client/hooks/useBackendTelemetry';
import type { GameState, GameResult } from '../../src/shared/types/game';

// Mock getWeirdStateBanner
jest.mock('../../src/client/utils/gameStateWeirdness', () => ({
  getWeirdStateBanner: jest.fn(() => ({ type: 'none' })),
}));

import { getWeirdStateBanner } from '../../src/client/utils/gameStateWeirdness';
const mockGetWeirdStateBanner = getWeirdStateBanner as jest.Mock;

// Mock weirdStateReasons
jest.mock('../../src/shared/engine/weirdStateReasons', () => ({
  isSurfaceableWeirdStateType: jest.fn((type) => type !== 'none'),
}));

// Mock difficultyCalibrationTelemetry
const mockSendDifficultyCalibrationEvent = jest.fn();
const mockGetDifficultyCalibrationSession = jest.fn();
const mockClearDifficultyCalibrationSession = jest.fn();
jest.mock('../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  sendDifficultyCalibrationEvent: (...args: unknown[]) =>
    mockSendDifficultyCalibrationEvent(...args),
  getDifficultyCalibrationSession: (...args: unknown[]) =>
    mockGetDifficultyCalibrationSession(...args),
  clearDifficultyCalibrationSession: (...args: unknown[]) =>
    mockClearDifficultyCalibrationSession(...args),
}));

// Helper to create minimal game state
const createGameState = (overrides: Partial<GameState> = {}): GameState =>
  ({
    id: 'game-123',
    boardType: 'square8',
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [
      { id: 'player-id', playerNumber: 1, type: 'human' as const },
      {
        id: 'opponent-id',
        playerNumber: 2,
        type: 'ai' as const,
        aiDifficulty: 5,
        aiProfile: { difficulty: 5, mode: 'service' as const },
      },
    ],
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

// Helper to create minimal victory state
const createVictoryState = (overrides: Partial<GameResult> = {}): GameResult => ({
  winner: 1,
  reason: 'ring_elimination',
  finalScore: {
    ringsEliminated: { 1: 5, 2: 10 },
    territorySpaces: { 1: 0, 2: 0 },
    ringsRemaining: { 1: 13, 2: 8 },
  },
  ...overrides,
});

describe('useBackendTelemetry', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGetWeirdStateBanner.mockReturnValue({ type: 'none' });
    mockGetDifficultyCalibrationSession.mockReturnValue(null);
  });

  describe('Initial state', () => {
    it('should initialize with weirdStateType as none', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.weirdStateType).toBe('none');
    });

    it('should initialize with null weirdStateFirstSeenAt', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.weirdStateFirstSeenAt).toBeNull();
    });

    it('should initialize with empty weirdStateResignReported set', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.weirdStateResignReported).toBeInstanceOf(Set);
      expect(result.current.weirdStateResignReported.size).toBe(0);
    });

    it('should initialize with isCalibrationEventReported as false', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.isCalibrationEventReported).toBe(false);
    });

    it('should return null for getWeirdStateContext when no weird state', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.getWeirdStateContext()).toBeNull();
    });
  });

  describe('markWeirdStateResignReported', () => {
    it('should add weird state type to reported set', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      act(() => {
        result.current.markWeirdStateResignReported('active-no-moves-movement');
      });

      expect(result.current.weirdStateResignReported.has('active-no-moves-movement')).toBe(true);
    });

    it('should handle multiple weird state types', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      act(() => {
        result.current.markWeirdStateResignReported('active-no-moves-movement');
        result.current.markWeirdStateResignReported('forced-elimination');
      });

      expect(result.current.weirdStateResignReported.has('active-no-moves-movement')).toBe(true);
      expect(result.current.weirdStateResignReported.has('forced-elimination')).toBe(true);
      expect(result.current.weirdStateResignReported.size).toBe(2);
    });

    it('should not duplicate entries', () => {
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      act(() => {
        result.current.markWeirdStateResignReported('active-no-moves-movement');
        result.current.markWeirdStateResignReported('active-no-moves-movement');
      });

      expect(result.current.weirdStateResignReported.size).toBe(1);
    });
  });

  describe('getWeirdStateContext', () => {
    it('should return null when no weird state is tracked', () => {
      mockGetWeirdStateBanner.mockReturnValue({ type: 'none' });
      const { result } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      expect(result.current.getWeirdStateContext()).toBeNull();
    });

    it('should be a stable function reference', () => {
      const { result, rerender } = renderHook(() => useBackendTelemetry(null, null, 'game-123'));

      const firstRef = result.current.getWeirdStateContext;
      rerender();
      const secondRef = result.current.getWeirdStateContext;

      expect(firstRef).toBe(secondRef);
    });
  });

  describe('Calibration event handling', () => {
    it('should not emit event when no victory state', () => {
      const gameState = createGameState();
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, null, 'game-123', 'player-id'));

      expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
    });

    it('should not emit event when no calibration session', () => {
      const gameState = createGameState();
      const victoryState = createVictoryState();
      mockGetDifficultyCalibrationSession.mockReturnValue(null);

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
    });

    it('should not emit event when calibration session is not opt-in', () => {
      const gameState = createGameState();
      const victoryState = createVictoryState();
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: false,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
    });

    it('keeps a new session when the prior game is still mounted', () => {
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });
      renderHook(() =>
        useBackendTelemetry(createGameState(), createVictoryState(), 'new-game', 'player-id')
      );
      expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
      expect(mockClearDifficultyCalibrationSession).not.toHaveBeenCalled();
    });
    it('reports once per game when a host switches between two opted-in sessions', () => {
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });
      const { rerender } = renderHook(
        (id: string) =>
          useBackendTelemetry(createGameState({ id }), createVictoryState(), id, 'player-id'),
        { initialProps: 'game-123' }
      );
      rerender('game-123');
      rerender('next-game');
      rerender('next-game');
      expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledTimes(2);
      expect(mockClearDifficultyCalibrationSession).toHaveBeenLastCalledWith('next-game');
    });
    it.each(['different tier', 'weaker AI', 'different board', 'different size', 'no AI'])(
      'does not attribute a completion with %s to the selected opponent',
      (kind) => {
        const state = createGameState();
        if (kind === 'different tier')
          state.players[1].aiProfile = { difficulty: 2, mode: 'service' };
        if (kind === 'weaker AI')
          state.players[1].aiProfile = { difficulty: 5, mode: 'local_heuristic' };
        if (kind === 'no AI') state.players[1].type = 'human';
        mockGetDifficultyCalibrationSession.mockReturnValue({
          isCalibrationOptIn: true,
          boardType: kind === 'different board' ? 'hex8' : 'square8',
          numPlayers: kind === 'different size' ? 3 : 2,
          difficulty: 5,
        });
        renderHook(() => useBackendTelemetry(state, createVictoryState(), 'game-123', 'player-id'));
        expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
      }
    );
    describe('calibration result attribution', () => {
      beforeEach(() => {
        mockGetDifficultyCalibrationSession.mockReturnValue({
          isCalibrationOptIn: true,
          boardType: 'square8',
          numPlayers: 2,
          difficulty: 6,
        });
      });
      function sessionBoard(winner?: number) {
        const board = createGameState({ gameStatus: 'completed' });
        if (winner !== undefined) board.winner = winner;
        board.players[1].aiDifficulty = 6;
        board.players[1].aiProfile = { difficulty: 6, mode: 'service' };
        return board;
      }
      function announcement(reason: GameResult['reason'], winner?: number): GameResult {
        const { finalScore } = createVictoryState();
        return { reason, finalScore, ...(winner === undefined ? {} : { winner }) };
      }
      function reportedOnce(result: string) {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledTimes(1);
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({ type: 'difficulty_calibration_game_completed', result })
        );
        expect(mockClearDifficultyCalibrationSession).toHaveBeenCalledTimes(1);
        expect(mockClearDifficultyCalibrationSession).toHaveBeenCalledWith('game-123');
      }

      describe('calibration viewer', () => {
        it.each([undefined, '', 'spectator-id', 'opponent-id'])(
          'preserves the session for the seated player while viewing as %p',
          (viewer) => {
            const board = sessionBoard(2);
            const ending = announcement('territory_control', 2);
            const { rerender } = renderHook(
              ({ viewerId }: { viewerId: string | undefined }) =>
                useBackendTelemetry(board, ending, board.id, viewerId),
              { initialProps: { viewerId: viewer } }
            );
            expect(mockGetDifficultyCalibrationSession).not.toHaveBeenCalled();
            expect(mockClearDifficultyCalibrationSession).not.toHaveBeenCalled();
            expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();

            // Returning to the same board as its player can finish reporting.
            rerender({ viewerId: 'player-id' });
            rerender({ viewerId: 'spectator-id' });
            rerender({ viewerId: 'player-id' });
            reportedOnce('loss');
          }
        );

        it('checks the viewer when the result arrives after an account switch', () => {
          const board = sessionBoard(1);
          const ending = announcement('draw', 1);
          const { rerender } = renderHook(
            ({ viewer, finished }) =>
              useBackendTelemetry(board, finished ? ending : null, board.id, viewer),
            { initialProps: { viewer: 'player-id', finished: false } }
          );
          rerender({ viewer: 'other-account', finished: true });
          expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
          expect(mockClearDifficultyCalibrationSession).not.toHaveBeenCalled();
          rerender({ viewer: 'player-id', finished: true });
          reportedOnce('win');
        });

        it('reports a second-seat human win without recording identity', () => {
          const board = sessionBoard(2);
          board.players[0].playerNumber = 2;
          board.players[1].playerNumber = 1;
          board.players.reverse();
          renderHook(() =>
            useBackendTelemetry(board, announcement('ring_elimination', 2), board.id, 'player-id')
          );
          reportedOnce('win');
          expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith({
            type: 'difficulty_calibration_game_completed',
            boardType: 'square8',
            numPlayers: 2,
            difficulty: 6,
            isCalibrationOptIn: true,
            result: 'win',
            movesPlayed: undefined,
          });
        });
      });

      it.each([
        [1, 'win'],
        [2, 'loss'],
      ] as const)('attributes a resolved stalemate to seat %s', (winner, result) => {
        // TurnEngineAdapter labels a tiebreak as draw and sends the winning seat.
        const board = sessionBoard(winner);
        const ending = createVictoryState({ reason: 'draw', winner });
        const { rerender } = renderHook(() =>
          useBackendTelemetry(board, { ...ending }, board.id, 'player-id')
        );
        rerender();
        reportedOnce(result);
      });

      it.each([
        ['ring_elimination', undefined],
        ['territory_control', undefined],
        ['last_player_standing', undefined],
        ['game_completed', undefined],
        ['timeout', 3],
        ['draw', 2],
      ] as const)(
        'waits for a resolved seat after an incomplete %s announcement',
        (reason, winner) => {
          const ending = announcement(reason, winner);

          const { rerender } = renderHook(
            ({ board, result }: { board: GameState; result: GameResult }) =>
              useBackendTelemetry(board, result, board.id, 'player-id'),
            {
              initialProps: { board: sessionBoard(), result: ending },
            }
          );
          expect(mockClearDifficultyCalibrationSession).not.toHaveBeenCalled();
          expect(mockSendDifficultyCalibrationEvent).not.toHaveBeenCalled();
          const correction = {
            board: sessionBoard(2),
            result: createVictoryState({ reason, winner: 2 }),
          };
          rerender(correction);
          rerender({ ...correction, result: { ...correction.result } });
          reportedOnce('loss');
        }
      );

      it.each([
        ['draw', undefined, 'draw'],
        ['abandonment', undefined, 'abandoned'],
        ['abandonment', 2, 'abandoned'],
        ['timeout', undefined, 'abandoned'],
        ['resignation', undefined, 'abandoned'],
        ['timeout', 1, 'win'],
        ['resignation', 2, 'loss'],
      ] as const)('keeps %s with winner %s as %s', (reason, winner, expected) => {
        const ending = announcement(reason, winner);
        renderHook(() =>
          useBackendTelemetry(sessionBoard(winner), ending, 'game-123', 'player-id')
        );
        reportedOnce(expected);
      });
    });

    it('should emit calibration event on victory with calibration session', async () => {
      const gameState = createGameState({
        moveHistory: [{}, {}, {}] as any[], // 3 moves
      });
      const victoryState = createVictoryState({ winner: 1 });
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            type: 'difficulty_calibration_game_completed',
            boardType: 'square8',
            numPlayers: 2,
            difficulty: 5,
            isCalibrationOptIn: true,
          })
        );
      });
    });

    it('should clear calibration session after emitting event', async () => {
      const gameState = createGameState();
      const victoryState = createVictoryState();
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockClearDifficultyCalibrationSession).toHaveBeenCalledWith('game-123');
      });
    });

    it('should set result to win when human player wins', async () => {
      const gameState = createGameState();
      const victoryState = createVictoryState({ winner: 1 });
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            result: 'win',
          })
        );
      });
    });

    it('should set result to loss when AI wins', async () => {
      const gameState = createGameState();
      const victoryState = createVictoryState({ winner: 2 });
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            result: 'loss',
          })
        );
      });
    });

    it('should set result to draw for draw games', async () => {
      const gameState = createGameState();
      const victoryState = createVictoryState({ reason: 'draw', winner: undefined as any });
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            result: 'draw',
          })
        );
      });
    });

    it('should set result to abandoned for abandonments', async () => {
      const gameState = createGameState();
      const victoryState = createVictoryState({ reason: 'abandonment' });
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            result: 'abandoned',
          })
        );
      });
    });

    it('should include movesPlayed when moveHistory exists', async () => {
      const gameState = createGameState({
        moveHistory: [{}, {}, {}, {}, {}] as any[], // 5 moves
      });
      const victoryState = createVictoryState();
      mockGetDifficultyCalibrationSession.mockReturnValue({
        isCalibrationOptIn: true,
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 5,
      });

      renderHook(() => useBackendTelemetry(gameState, victoryState, 'game-123', 'player-id'));

      await waitFor(() => {
        expect(mockSendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({
            movesPlayed: 5,
          })
        );
      });
    });
  });
});
