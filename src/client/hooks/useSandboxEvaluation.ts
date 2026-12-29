/**
 * @fileoverview useSandboxEvaluation Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** over the sandbox engine.
 * It manages UI state for AI evaluation, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - AI evaluation: AI service API (external)
 *
 * This adapter:
 * - Requests AI position evaluation from service
 * - Auto-evaluates when developer tools are enabled
 * - Tracks evaluation history for visualization
 * - Manages evaluation loading state
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 * @module hooks/useSandboxEvaluation
 */

import { apiPath } from '../utils/apiBase';
import { useState, useEffect, useLayoutEffect, useMemo, useRef, useCallback } from 'react';
import { isPracticeOnlyBoard } from '../../shared/engine/standardRules';
import type { PositionEvaluationPayload } from '../../shared/types/websocket';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { getSandboxAIServiceAvailable } from '../utils/aiServiceAvailability';

// ═══════════════════════════════════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Evaluation data from AI service.
 */
export type EvaluationData = PositionEvaluationPayload['data'];

/**
 * Options for the evaluation hook.
 */
export interface SandboxEvaluationOptions {
  /** Sandbox engine instance */
  engine: ClientSandboxEngine | null;
  /** Whether developer tools are enabled */
  developerToolsEnabled: boolean;
  /** Whether in replay mode (skip auto-evaluation) */
  isInReplayMode?: boolean;
  /** Whether viewing history (skip auto-evaluation) */
  isViewingHistory?: boolean;
  /** API endpoint for evaluation */
  evaluationEndpoint?: string;
}

/**
 * Return type for useSandboxEvaluation.
 */
export interface SandboxEvaluationState {
  /** Evaluation history for visualization */
  evaluationHistory: EvaluationData[];
  /** Current evaluation error message */
  evaluationError: string | null;
  /** Whether evaluation is in progress */
  isEvaluating: boolean;
  /** Request a new evaluation */
  requestEvaluation: () => Promise<void>;
  /** Clear evaluation history */
  clearHistory: () => void;
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN HOOK
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Hook for managing AI evaluation in sandbox mode.
 */
export function useSandboxEvaluation(options: SandboxEvaluationOptions): SandboxEvaluationState {
  const {
    engine,
    developerToolsEnabled,
    isInReplayMode = false,
    isViewingHistory = false,
    evaluationEndpoint = apiPath('/games/sandbox/evaluate'),
  } = options;

  // Derive game state from engine
  const gameState = engine?.getGameState() ?? null;

  const gameId = gameState?.id;
  const source = useMemo(
    () => ({ engine, gameId, evaluationEndpoint }),
    [engine, gameId, evaluationEndpoint]
  );
  const active = useRef<{ source: typeof source; next: number } | null>(null);
  const [historySource, setHistorySource] = useState(source);
  const [scores, setScores] = useState<(EvaluationData | undefined)[]>([]);
  const evaluationHistory = useMemo(
    () => scores.filter((item): item is EvaluationData => item !== undefined),
    [scores]
  );
  const [evaluationError, setEvaluationError] = useState<string | null>(null);
  const [isEvaluating, setIsEvaluating] = useState(false);

  // Ref to track last evaluated move count for auto-evaluation
  const lastEvaluatedMoveRef = useRef<number>(-1);

  const reset = useCallback(() => {
    active.current = { source, next: 0 };
    setHistorySource(source);
    setScores([]);
    setEvaluationError(null);
    setIsEvaluating(false);
  }, [source]);

  useLayoutEffect(() => {
    // Clearing scores must not automatically fetch the same move again.
    lastEvaluatedMoveRef.current = -1;
    reset();
    return () => {
      active.current = null;
    };
  }, [reset]);

  const clearHistory = useCallback(() => {
    if (active.current?.source === source) reset();
  }, [reset, source]);

  const requestEvaluation = useCallback(async () => {
    const session = active.current;
    if (!session || session.source !== source) return;
    const { engine, evaluationEndpoint } = source;
    const currentState = engine?.getGameState();
    if (!engine || !currentState || currentState.id !== source.gameId) {
      return;
    }

    // Skip evaluation in production without AI service configured
    if (!getSandboxAIServiceAvailable()) {
      return;
    }

    if (isPracticeOnlyBoard(currentState.boardType)) {
      setEvaluationError(
        'There is no estimate for this board. The computer service does not know it.'
      );
      return;
    }

    const index = session.next++;
    const isLatest = () => active.current === session && session.next === index + 1;
    setIsEvaluating(true);
    setEvaluationError(null);

    try {
      const serialized = engine.getSerializedState();

      const response = await fetch(evaluationEndpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ state: serialized }),
      });

      if (active.current !== session) return;
      if (!response.ok) {
        let message = 'Sandbox evaluation request failed.';
        try {
          const errorBody = (await response.json()) as { error?: string } | null;
          if (errorBody && typeof errorBody.error === 'string') {
            message = errorBody.error;
          }
        } catch {
          // Ignore JSON parse errors (HTML or empty responses)
        }

        const statusHint =
          response.status === 404
            ? 'AI evaluation is not enabled for this environment.'
            : response.status === 503
              ? 'Sandbox AI evaluation service is unavailable. Ensure the AI service is running.'
              : `HTTP ${response.status}`;

        if (isLatest()) setEvaluationError(`${message} ${statusHint}`.trim());
        return;
      }

      const data: unknown = await response.json();
      if (active.current !== session) return;
      if (!data || typeof data !== 'object' || Array.isArray(data)) {
        if (isLatest()) {
          setEvaluationError('Invalid evaluation response from sandbox AI service.');
        }
        return;
      }
      // The panel shows the final entry as current. Fill slots in request order,
      // even when an earlier move takes longer to evaluate.
      setScores((prev) => {
        const updated = prev.slice();
        updated[index] = data as EvaluationData;
        return updated;
      });
    } catch (err) {
      if (!isLatest()) return;
      console.warn('[useSandboxEvaluation] Evaluation request threw', err);
      const message =
        err instanceof Error ? err.message : 'Unknown error during sandbox evaluation request';
      setEvaluationError(`Sandbox evaluation failed: ${message}`);
    } finally {
      if (isLatest()) setIsEvaluating(false);
    }
  }, [source]);

  // Auto-evaluation when developer tools are enabled
  // When developer tools are enabled, automatically request a sandbox AI
  // evaluation after each new move so the EvaluationPanel can render a
  // lightweight sparkline over the turn history.
  useEffect(() => {
    if (!developerToolsEnabled || !engine || !gameState) {
      return;
    }

    // Skip when viewing historical states via replay/fixtures.
    if (isInReplayMode || isViewingHistory) {
      return;
    }

    const moveNumber = gameState.moveHistory?.length ?? 0;
    if (moveNumber <= 0) {
      return;
    }

    if (lastEvaluatedMoveRef.current === moveNumber) {
      return;
    }

    lastEvaluatedMoveRef.current = moveNumber;
    // Fire and forget; requestEvaluation manages its own loading state.
    requestEvaluation();
  }, [
    developerToolsEnabled,
    engine,
    gameState,
    isInReplayMode,
    isViewingHistory,
    requestEvaluation,
  ]);

  const current = historySource === source;
  return {
    evaluationHistory: current ? evaluationHistory : [],
    evaluationError: current ? evaluationError : null,
    isEvaluating: current && isEvaluating,
    requestEvaluation,
    clearHistory,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// EVALUATION UTILITIES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Format evaluation score for display.
 */
export function formatEvaluationScore(score: number): string {
  if (!Number.isFinite(score) || Math.abs(score) < 0.005) {
    return '0.00';
  }
  if (score > 0) {
    return `+${score.toFixed(2)}`;
  }
  return score.toFixed(2);
}

/**
 * Get evaluation trend from history.
 */
export function getEvaluationTrend(
  history: EvaluationData[],
  playerNumber: number
): 'improving' | 'declining' | 'stable' | 'unknown' {
  if (history.length < 2) {
    return 'unknown';
  }

  // Get last few finite evaluations for the player from perPlayer map
  const playerEvals = history
    .map((e) => e?.perPlayer?.[playerNumber]?.totalEval)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
    .slice(-3);

  if (playerEvals.length < 2) {
    return 'unknown';
  }

  const first = playerEvals[0];
  const last = playerEvals[playerEvals.length - 1];
  const diff = last - first;

  if (Math.abs(diff) < 0.1) {
    return 'stable';
  }

  return diff > 0 ? 'improving' : 'declining';
}

/**
 * Get key features from evaluation breakdown.
 */
export function getKeyFeatures(
  breakdown: Record<string, number>,
  limit: number = 5
): Array<{ name: string; value: number }> {
  const safeLimit = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : 5;
  if (safeLimit === 0) {
    return [];
  }
  return Object.entries(breakdown)
    .filter(([, value]) => typeof value === 'number' && Number.isFinite(value))
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, safeLimit);
}
