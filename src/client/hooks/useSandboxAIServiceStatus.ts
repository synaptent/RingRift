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
  recordFailure: (reason?: string) => void;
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

  // Poll sandbox AI diagnostics to detect service failures
  // This picks up on failures reported by sandboxAI.ts
  useEffect(() => {
    if (!isServiceConfigured) {
      return;
    }

    const pollInterval = window.setInterval(() => {
      const diagnostics = getSandboxAiDiagnostics();

      for (const [playerNumStr, entry] of Object.entries(diagnostics)) {
        const playerNum = parseInt(playerNumStr, 10);
        const previous = lastDiagnostics.current[playerNum];

        // New entries may share a millisecond, including across game resets.
        if (
          entry !== previous &&
          entry.timestamp >= gameStartedAt.current &&
          (!previous || entry.timestamp >= previous.timestamp)
        ) {
          lastDiagnostics.current[playerNum] = entry;
          statusVersion.current += 1;

          // Update status based on decision source
          const downgrade = describeSandboxAiFallback(entry);
          if (entry.source === 'service' && downgrade) {
            // Service answered, but with a weaker engine than the level
            // promises (e.g. its network failed to load). Tell the player.
            setFailureCount(0);
            setLastSuccessAt(entry.timestamp);
            // Announce once per downgrade so Dismiss sticks for the game.
            if (status !== 'degraded') {
              setStatus('degraded');
              setMessage(downgrade);
            }
          } else if (entry.source === 'service') {
            // Service call succeeded - update status
            setStatus('connected');
            setFailureCount(0);
            setLastSuccessAt(entry.timestamp);
            if (message !== null) {
              setMessage(null);
            }
          } else if (entry.source === 'unavailable' || entry.source === 'local') {
            // Service was unavailable - record failure
            setFailureCount((prev) => prev + 1);
            setLastFailureAt(entry.timestamp);

            if (status === 'connected' || status === 'unknown' || status === 'degraded') {
              setStatus('fallback');
              const errorDetail = entry.error ? ` (${entry.error})` : '';
              setMessage(
                `AI service unavailable. Using local heuristics for AI moves.${errorDetail}`
              );
            }
          }
        }
      }
    }, 500); // Poll every 500ms

    return () => {
      window.clearInterval(pollInterval);
    };
  }, [isServiceConfigured, status, message]);

  const recordSuccess = useCallback(() => {
    statusVersion.current += 1;
    setStatus('connected');
    setFailureCount(0);
    setLastSuccessAt(Date.now());

    // Clear failure message after recovery
    if (message !== null) {
      setMessage(null);
    }
  }, [message]);

  const recordFailure = useCallback(
    (reason?: string) => {
      statusVersion.current += 1;
      const newCount = failureCount + 1;
      setFailureCount(newCount);
      setLastFailureAt(Date.now());

      // Only show fallback message after first failure if we were previously connected
      if (status === 'connected' || status === 'unknown') {
        setStatus('fallback');
        const baseMessage = 'AI service unavailable. Using local heuristics for AI moves.';
        setMessage(reason ? `${baseMessage} (${reason})` : baseMessage);
      }
    },
    [failureCount, status]
  );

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
    else recordFailure('Health check failed');
    return healthy;
  }, [isServiceConfigured, recordSuccess, recordFailure]);

  const dismissMessage = useCallback(() => {
    setMessage(null);
  }, []);

  const resetForNewGame = useCallback(() => {
    statusVersion.current += 1;
    gameStartedAt.current = Date.now();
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
