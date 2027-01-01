/**
 * @fileoverview useSandboxAIServiceStatus Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for AI service availability tracking.
 * It monitors when the AI service is unavailable and the sandbox falls back to local heuristics.
 *
 * Canonical SSoT:
 * - AI turn logic: `src/client/sandbox/sandboxAI.ts`
 * - Service availability: `src/client/utils/aiServiceAvailability.ts`
 * - Diagnostics: `src/client/sandbox/sandboxAiDiagnostics.ts`
 *
 * This adapter:
 * - Tracks whether AI service is available or in fallback mode
 * - Polls sandbox AI diagnostics to detect service failures
 * - Provides user-friendly status messaging
 * - Supports retry functionality when service becomes available
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 */

import { apiPath } from '../utils/apiBase';
import { useState, useEffect, useCallback, useRef } from 'react';
import { getSandboxAIServiceAvailable } from '../utils/aiServiceAvailability';
import {
  describeSandboxAiFallback,
  getSandboxAiDiagnostics,
} from '../sandbox/sandboxAiDiagnostics';

const SERVICE_DOWN =
  "The computer player isn't answering, so a much simpler one is moving in its place.";

/**
 * AI service connection status.
 */
export type AIServiceStatus =
  | 'connected' // AI service is available and responding
  | 'unavailable' // AI service is not configured for this environment
  | 'fallback' // AI service was available but failed, using local heuristics
  | 'degraded' // AI service answered, but without the engine this level should use
  | 'unknown'; // Status not yet determined

/**
 * State for AI service status tracking.
 */
export interface AIServiceStatusState {
  /** Current AI service connection status */
  status: AIServiceStatus;
  /** User-friendly message describing the current status */
  message: string | null;
  /** Every visible notice confirms a choice the player already made. */
  localChoiceOnly: boolean;
  /** Number of consecutive service failures */
  failureCount: number;
  /** Timestamp of last successful service call */
  lastSuccessAt: number | null;
  /** Timestamp of last failure */
  lastFailureAt: number | null;
  /** Whether the service is configured for this environment */
  isServiceConfigured: boolean;
}

/**
 * Actions for AI service status management.
 */
export interface AIServiceStatusActions {
  /** Record a successful AI service call */
  recordSuccess: () => void;
  /** Record a failed AI service call */
  recordFailure: () => void;
  /** Attempt to reconnect to AI service */
  retryConnection: () => Promise<boolean>;
  /** Dismiss the status message (but keep tracking) */
  dismissMessage: () => void;
  /** Forget the previous game's service state (call when a new game starts). */
  resetForNewGame: () => void;
}

/**
 * Return type for useSandboxAIServiceStatus hook.
 */
export interface UseSandboxAIServiceStatusReturn {
  /** Current AI service status state */
  state: AIServiceStatusState;
  /** Available actions */
  actions: AIServiceStatusActions;
}

/**
 * Custom hook for tracking AI service availability and fallback status in sandbox mode.
 *
 * This hook monitors the AI service connection status and provides:
 * - Real-time status updates when service fails or recovers
 * - User-friendly messages explaining the current state
 * - Retry functionality for reconnecting to the service
 *
 * @returns AI service status state and action functions
 *
 * @example
 * ```tsx
 * const { state, actions } = useSandboxAIServiceStatus();
 *
 * // Show banner when in fallback mode
 * {state.status === 'fallback' && (
 *   <StatusBanner variant="warning">
 *     {state.message}
 *     <Button onClick={actions.retryConnection}>Retry</Button>
 *   </StatusBanner>
 * )}
 * ```
 */
export function useSandboxAIServiceStatus(): UseSandboxAIServiceStatusReturn {
  const isServiceConfigured = getSandboxAIServiceAvailable();

  const [status, setStatus] = useState<AIServiceStatus>(() => {
    if (!isServiceConfigured) {
      return 'unavailable';
    }
    return 'unknown';
  });

  const [message, setMessage] = useState<string | null>(null);
  const [localChoiceOnly, setLocalChoiceOnly] = useState(false);
  const [failureCount, setFailureCount] = useState(0);
  const [lastSuccessAt, setLastSuccessAt] = useState<number | null>(null);
  const [lastFailureAt, setLastFailureAt] = useState<number | null>(null);

  // Update status when configuration changes (e.g., environment)
  useEffect(() => {
    if (!isServiceConfigured && status !== 'unavailable') {
      setStatus('unavailable');
      setMessage(null);
    }
  }, [isServiceConfigured, status]);

  // A health request must not overwrite a newer move or a different game.
  const statusVersion = useRef(0);
  const gameStartedAt = useRef(0);
  const lastDiagnostics = useRef<ReturnType<typeof getSandboxAiDiagnostics>>({});

  // Connectivity is shared, but a successful response says nothing about
  // whether a different seat has recovered its full engine.
  const weakerSeats = useRef(
    new Map<number, { warning: string; dismissed: boolean; local: boolean }>()
  );
  const refreshSeatWarnings = useCallback((serviceSuccessAt?: number) => {
    const active = weakerSeats.current;
    const warnings: string[] = [];
    let allLocal = true;
    for (const [player, seat] of active) {
      if (seat.dismissed) continue;
      if (!seat.local) allLocal = false;
      warnings.push(`Player ${player}: ${seat.warning}`);
    }
    const nextStatus = active.size ? 'degraded' : 'connected';
    setStatus(nextStatus);
    setMessage(warnings.join(' ') || null);
    setLocalChoiceOnly(allLocal && warnings.length > 0);
    if (serviceSuccessAt !== undefined) {
      setFailureCount(0);
      setLastSuccessAt(serviceSuccessAt);
    }
    return nextStatus;
  }, []);

  // Poll sandbox AI diagnostics to detect service failures
  // This picks up on failures reported by sandboxAI.ts
  useEffect(() => {
    if (!isServiceConfigured) {
      return;
    }

    const pollInterval = window.setInterval(() => {
      // The store is keyed by seat number, not by the order of responses.
      const updates = Object.values(getSandboxAiDiagnostics()).sort(
        (a, b) => a.timestamp - b.timestamp
      );
      let currentStatus = status;
      for (const entry of updates) {
        const playerNum = entry.playerNumber;
        const previous = lastDiagnostics.current[playerNum];

        // New entries may share a millisecond, including across game resets.
        if (
          entry !== previous &&
          entry.timestamp >= gameStartedAt.current &&
          (!previous || entry.timestamp >= previous.timestamp)
        ) {
          lastDiagnostics.current[playerNum] = entry;
          statusVersion.current += 1;

          if (entry.source === 'service' || entry.source === 'local') {
            const local = entry.source === 'local';
            const warning = local
              ? 'You chose a simpler computer player for this game.'
              : describeSandboxAiFallback(entry);
            const active = weakerSeats.current;
            const previousSeat = active.get(playerNum);
            if (!warning) {
              active.delete(playerNum);
            } else if (warning !== previousSeat?.warning || local !== previousSeat.local) {
              active.set(playerNum, { warning, dismissed: false, local });
            }
            // A local decision neither confirms nor restores service connectivity.
            if (entry.source === 'service') {
              currentStatus = refreshSeatWarnings(entry.timestamp);
            } else if (currentStatus !== 'fallback') {
              currentStatus = refreshSeatWarnings();
            }
          } else if (entry.source === 'unavailable') {
            weakerSeats.current.delete(playerNum);
            // Service was unavailable - record failure
            setFailureCount((prev) => prev + 1);
            setLastFailureAt(entry.timestamp);

            if (currentStatus !== 'fallback') {
              currentStatus = 'fallback';
              setStatus('fallback');
              setMessage(SERVICE_DOWN);
            }
          }
        }
      }
    }, 500); // Poll every 500ms

    return () => {
      window.clearInterval(pollInterval);
    };
  }, [isServiceConfigured, status, refreshSeatWarnings]);

  const recordSuccess = useCallback(() => {
    statusVersion.current += 1;
    refreshSeatWarnings(Date.now());
  }, [refreshSeatWarnings]);

  const recordFailure = useCallback(() => {
    statusVersion.current += 1;
    const newCount = failureCount + 1;
    setFailureCount(newCount);
    setLastFailureAt(Date.now());

    // Only show fallback message after first failure if we were previously connected
    if (status === 'connected' || status === 'unknown') {
      setStatus('fallback');
      setMessage(SERVICE_DOWN);
    }
  }, [failureCount, status]);

  const retryConnection = useCallback(async (): Promise<boolean> => {
    if (!isServiceConfigured) {
      return false;
    }

    const version = ++statusVersion.current;
    let healthy = false;
    try {
      // Quick health check to the AI service
      const response = await fetch(apiPath('/games/sandbox/ai/health'), {
        method: 'GET',
        signal: AbortSignal.timeout(5000),
      });

      healthy = response.ok;
    } catch {
      // A failed request is relevant only if this check is still current.
    }

    if (version !== statusVersion.current) return false;
    if (healthy) recordSuccess();
    else recordFailure();
    return healthy;
  }, [isServiceConfigured, recordSuccess, recordFailure]);

  const dismissMessage = useCallback(() => {
    if (status === 'degraded') {
      for (const seat of weakerSeats.current.values()) seat.dismissed = true;
    }
    setMessage(null);
  }, [status]);

  const resetForNewGame = useCallback(() => {
    statusVersion.current += 1;
    gameStartedAt.current = Date.now();
    weakerSeats.current.clear();
    // The diagnostics store survives engine replacement. Mark its current
    // entries seen without removing them from other consumers.
    lastDiagnostics.current = { ...getSandboxAiDiagnostics() };
    setLastSuccessAt(null);
    setLastFailureAt(null);
    setStatus(isServiceConfigured ? 'unknown' : 'unavailable');
    setMessage(null);
    setFailureCount(0);
  }, [isServiceConfigured]);

  return {
    state: {
      status,
      message,
      localChoiceOnly: status === 'degraded' && !!message && localChoiceOnly,
      failureCount,
      lastSuccessAt,
      lastFailureAt,
      isServiceConfigured,
    },
    actions: {
      recordSuccess,
      recordFailure,
      retryConnection,
      dismissMessage,
      resetForNewGame,
    },
  };
}

export default useSandboxAIServiceStatus;
