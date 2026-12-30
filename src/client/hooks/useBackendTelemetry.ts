/**
 * @fileoverview useBackendTelemetry Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game telemetry.
 * It manages weird state tracking and calibration event reporting, not game rules.
 *
 * This adapter:
 * - Tracks weird state (ANM, FE, structural stalemate, LPS) for telemetry
 * - Manages calibration game completion events
 * - Provides context for resignation telemetry
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 * @see docs/ux/UX_RULES_TELEMETRY_SPEC.md
 */

import { useRef, useEffect, useCallback } from 'react';
import type { GameState, GameResult } from '../../shared/types/game';
import type { RulesUxWeirdStateType } from '../../shared/telemetry/rulesUxEvents';
import { getWeirdStateBanner } from '../utils/gameStateWeirdness';
import { isSurfaceableWeirdStateType } from '../../shared/engine/weirdStateReasons';
import {
  sendDifficultyCalibrationEvent,
  getDifficultyCalibrationSession,
  clearDifficultyCalibrationSession,
} from '../utils/difficultyCalibrationTelemetry';

function calibrationResult(state: GameState, { reason, winner }: GameResult) {
  if (reason === 'abandonment') return 'abandoned';
  if (winner === undefined) {
    if (reason === 'draw') return 'draw';
    if (reason === 'resignation' || reason === 'timeout') return 'abandoned';
    return;
  }

  // TurnEngineAdapter uses draw for a stalemate tiebreak. As in
  // GameConnection, only credit a seat confirmed by the same board.
  if (reason === 'draw' && state.winner !== winner) return;
  const player = state.players.find((seat) => seat.playerNumber === winner);
  if (player?.type === 'human') return 'win';
  return player?.type === 'ai' ? 'loss' : undefined;
}

/**
 * Weird state context for telemetry.
 */
export interface WeirdStateContext {
  type: RulesUxWeirdStateType;
  durationSeconds: number;
}

/**
 * Return type for useBackendTelemetry hook.
 */
export interface UseBackendTelemetryReturn {
  /** Current weird state type */
  weirdStateType: RulesUxWeirdStateType | 'none';
  /** Timestamp when weird state was first seen */
  weirdStateFirstSeenAt: number | null;
  /** Set of weird state types already reported for resignation */
  weirdStateResignReported: Set<string>;
  /** Mark a weird state type as reported for resignation */
  markWeirdStateResignReported: (type: string) => void;
  /** Get the current weird state context for telemetry */
  getWeirdStateContext: () => WeirdStateContext | null;
  /** Whether the calibration event has been reported for this game */
  isCalibrationEventReported: boolean;
}

/**
 * Custom hook for managing backend game telemetry state.
 *
 * Handles:
 * - Weird state tracking for resign telemetry
 * - Calibration game completion events
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param gameState - Current game state from backend
 * @param victoryState - Victory/end state
 * @param routeGameId - Route game ID (from URL params)
 * @param viewerId - Signed-in user, used only to check the calibration seat
 * @returns Object with telemetry state and actions
 */
export function useBackendTelemetry(
  gameState: GameState | null,
  victoryState: GameResult | null,
  routeGameId: string,
  viewerId?: string
): UseBackendTelemetryReturn {
  // Weird-state tracking refs
  const weirdStateFirstSeenAtRef = useRef<number | null>(null);
  const weirdStateTypeRef = useRef<RulesUxWeirdStateType | 'none'>('none');
  const weirdStateResignReportedRef = useRef<Set<string>>(new Set());
  const weirdStateGameIdRef = useRef<string | null>(null);

  // Calibration tracking
  const reportedGame = useRef<string | null>(null);

  // Mark weird state as reported for resignation
  const markWeirdStateResignReported = useCallback((type: string) => {
    weirdStateResignReportedRef.current.add(type);
  }, []);

  // Get current weird state context for telemetry
  const getWeirdStateContext = useCallback((): WeirdStateContext | null => {
    const type = weirdStateTypeRef.current;
    const firstSeenAt = weirdStateFirstSeenAtRef.current;

    if (type === 'none' || firstSeenAt === null) {
      return null;
    }

    return {
      type: type as RulesUxWeirdStateType,
      durationSeconds: Math.max(0, Math.round((Date.now() - firstSeenAt) / 1000)),
    };
  }, []);

  // Track the first time each weird-state type appears so that we can emit
  // coarse-grained rules-UX telemetry when the local player resigns while a
  // weird state is active.
  useEffect(() => {
    const activeGameId = gameState?.id ?? routeGameId;
    if (weirdStateGameIdRef.current !== null && weirdStateGameIdRef.current !== activeGameId) {
      weirdStateTypeRef.current = 'none';
      weirdStateFirstSeenAtRef.current = null;
      weirdStateResignReportedRef.current.clear();
    }
    weirdStateGameIdRef.current = activeGameId;

    if (!gameState) {
      weirdStateTypeRef.current = 'none';
      weirdStateFirstSeenAtRef.current = null;
      return;
    }

    const weird = getWeirdStateBanner(gameState, { victoryState });
    const nextType = weird.type;
    const currentType = weirdStateTypeRef.current;

    if (nextType === 'none') {
      weirdStateTypeRef.current = 'none';
      weirdStateFirstSeenAtRef.current = null;
      return;
    }

    if (!isSurfaceableWeirdStateType(nextType as RulesUxWeirdStateType)) {
      weirdStateTypeRef.current = 'none';
      weirdStateFirstSeenAtRef.current = null;
      return;
    }

    if (currentType !== nextType) {
      weirdStateTypeRef.current = nextType as RulesUxWeirdStateType;
      weirdStateFirstSeenAtRef.current = Date.now();
    }
  }, [gameState, victoryState, routeGameId]);

  // On a route change, the last game's state can outlive its URL. Only
  // attribute completion to the selected service opponent in the same game.
  useEffect(() => {
    if (
      !victoryState ||
      !gameState ||
      gameState.id !== routeGameId ||
      reportedGame.current === routeGameId
    )
      return;
    // The anonymous session belongs to the tab and survives sign-out.
    // A spectator must leave it for the human who played this game.
    if (
      !viewerId ||
      gameState.players.length !== 2 ||
      !gameState.players.some((player) => player.type === 'human' && player.id === viewerId)
    )
      return;

    const session = getDifficultyCalibrationSession(routeGameId);
    if (
      !session?.isCalibrationOptIn ||
      session.boardType !== gameState.boardType ||
      session.numPlayers !== gameState.players.length
    )
      return;
    const opponents = gameState.players.filter((player) => player.type === 'ai');
    const opponent = opponents[0];
    if (
      opponents.length !== 1 ||
      !opponent ||
      opponent.aiProfile?.mode === 'local_heuristic' ||
      (opponent.aiProfile?.difficulty ?? opponent.aiDifficulty) !== session.difficulty
    )
      return;

    // A corrected result can still arrive. Keep the session until the
    // outcome is known instead of recording an unresolved win as abandoned.
    const result = calibrationResult(gameState, victoryState);
    if (!result) return;

    const movesPlayed =
      Array.isArray(gameState.moveHistory) && gameState.moveHistory.length > 0
        ? gameState.moveHistory.length
        : undefined;

    reportedGame.current = routeGameId;
    clearDifficultyCalibrationSession(routeGameId);

    void sendDifficultyCalibrationEvent({
      type: 'difficulty_calibration_game_completed',
      boardType: session.boardType,
      numPlayers: session.numPlayers,
      difficulty: session.difficulty,
      isCalibrationOptIn: true,
      result,
      movesPlayed,
    });
  }, [victoryState, gameState, routeGameId, viewerId]);

  return {
    weirdStateType: weirdStateTypeRef.current,
    weirdStateFirstSeenAt: weirdStateFirstSeenAtRef.current,
    weirdStateResignReported: weirdStateResignReportedRef.current,
    markWeirdStateResignReported,
    getWeirdStateContext,
    isCalibrationEventReported: reportedGame.current === routeGameId,
  };
}

export default useBackendTelemetry;
