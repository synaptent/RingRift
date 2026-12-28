import { useEffect, useMemo, useRef, useState } from 'react';
import type { PlayerChoice } from '../../shared/types/game';
import type { DecisionPhaseTimeoutWarningPayload } from '../../shared/types/websocket';

export interface UseDecisionCountdownArgs {
  /**
   * Currently pending decision choice for the active player.
   * When this becomes null or changes identity, any server
   * timeout override should be cleared.
   */
  pendingChoice: PlayerChoice | null;
  /** A prompt reissued with the same ID can have a new absolute deadline. */
  choiceDeadline?: number | null;
  /**
   * Baseline client-side countdown in milliseconds. This is
   * typically derived from a choice deadline and maintained
   * locally by usePendingChoice.
   */
  baseTimeRemainingMs: number | null;
  /**
   * Optional server-emitted timeout warning payload providing
   * a more authoritative remainingMs for the pending decision.
   */
  timeoutWarning?: DecisionPhaseTimeoutWarningPayload | null;
}

export interface DecisionCountdownState {
  /**
   * Effective remaining time in milliseconds to display in the HUD
   * and decision UI. When a matching timeout warning is present,
   * this will never exceed either the client baseline or the
   * server-reported remainingMs, and is clamped to >= 0.
   *
   * Note: this is a display-only value. Authoritative expiry of a
   * decision is driven by game state updates (for example, the
   * pending choice disappearing), not by this value crossing zero.
   */
  effectiveTimeRemainingMs: number | null;
  /**
   * True while we have a live server timeout warning whose metadata
   * matches the current pending choice. This is independent of
   * whether the server has actually shortened the timer relative to
   * the client baseline.
   */
  isServerOverrideActive: boolean;
  /**
   * True when the server-provided remainingMs is strictly lower than
   * the client baseline for the same pending choice. This indicates
   * that the server has effectively "capped" the local countdown.
   */
  isServerCapped: boolean;
}

/**
 * Normalize a millisecond countdown value from various sources into a
 * non-negative number for display/merging, or null when the input is
 * absent or invalid.
 *
 * This helper never interprets the resulting value as an authoritative
 * expiry; it is purely used to derive a consistent ms-based view for
 * the client HUD and related UI.
 */
function normalizeMs(value: number | null | undefined): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  return value >= 0 ? value : 0;
}

type DecisionCap = Pick<PlayerChoice, 'gameId' | 'playerNumber' | 'id'> & {
  remainingMs: number;
  baseAtWarningMs: number | null;
  choiceDeadline: number | null;
};

// Mirror server decisionTimeoutPolicy.classifyDecisionSurface for warnings without a
// prompt ID, narrowing ring_elimination by eliminationContext when present.
function matchesWarningPhase(
  choice: PlayerChoice,
  phase: DecisionPhaseTimeoutWarningPayload['data']['phase'] | undefined
): boolean {
  if (phase === undefined) return true;
  switch (choice.type) {
    case 'line_order':
    case 'line_reward_option':
      return phase === 'line_processing';
    case 'region_order':
      return phase === 'territory_processing';
    case 'capture_direction':
      return phase === 'chain_capture';
    case 'ring_elimination':
      if (choice.eliminationContext === 'line') return phase === 'line_processing';
      if (choice.eliminationContext === 'territory' || choice.eliminationContext === 'recovery') {
        return phase === 'territory_processing';
      }
      if (choice.eliminationContext === 'forced') return false;
      return phase === 'line_processing' || phase === 'territory_processing';
  }
}

// Within a room the HUD and the countdown must agree which prompt owns
// a warning. A prompt ID takes precedence over the phase on older messages.
export function matchesChoiceWarning(
  choice: PlayerChoice,
  data: DecisionPhaseTimeoutWarningPayload['data']
): boolean {
  return (
    data.playerNumber === choice.playerNumber &&
    (data.choiceId ? data.choiceId === choice.id : matchesWarningPhase(choice, data.phase))
  );
}

function belongsTo(cap: DecisionCap, choice: PlayerChoice | null): boolean {
  return (
    choice !== null &&
    cap.gameId === choice.gameId &&
    cap.playerNumber === choice.playerNumber &&
    cap.id === choice.id
  );
}

export function useDecisionCountdown({
  pendingChoice,
  choiceDeadline = null,
  baseTimeRemainingMs,
  timeoutWarning,
}: UseDecisionCountdownArgs): DecisionCountdownState {
  const [cap, setCap] = useState<DecisionCap | null>(null);
  const lastAppliedWarning = useRef<DecisionPhaseTimeoutWarningPayload | null>(null);

  // A replacement choice renders before effects run. Do not briefly display
  // the previous choice's cap or emit a warning based on it.
  const activeCap =
    cap && cap.choiceDeadline === choiceDeadline && belongsTo(cap, pendingChoice) ? cap : null;
  const base = normalizeMs(baseTimeRemainingMs);

  useEffect(() => {
    // The server can omit choiceId. GameContext retains the event object,
    // so a warning already applied to one prompt must not transfer to another.
    const data = timeoutWarning?.data;
    const remainingMs = normalizeMs(data?.remainingMs);
    if (
      pendingChoice &&
      data &&
      timeoutWarning !== lastAppliedWarning.current &&
      remainingMs !== null &&
      (!data.gameId || !pendingChoice.gameId || data.gameId === pendingChoice.gameId) &&
      matchesChoiceWarning(pendingChoice, data)
    ) {
      lastAppliedWarning.current = timeoutWarning;
      if (activeCap?.remainingMs !== remainingMs) {
        const { gameId, playerNumber, id } = pendingChoice;
        setCap({ gameId, playerNumber, id, choiceDeadline, remainingMs, baseAtWarningMs: base });
        return;
      }
    }

    if (cap && !activeCap) {
      setCap(null);
    } else if (activeCap?.baseAtWarningMs === null && base !== null) {
      // A prompt can arrive one render before its first deadline sample.
      setCap({ ...activeCap, baseAtWarningMs: base });
    }
  }, [pendingChoice, choiceDeadline, timeoutWarning, base, cap, activeCap]);

  const { effectiveTimeRemainingMs, isServerOverrideActive, isServerCapped } = useMemo(() => {
    // Use the existing deadline ticks so the server sample counts down too.
    // A larger baseline must not raise the display above the original cap.
    const elapsed =
      base !== null && activeCap?.baseAtWarningMs != null
        ? Math.max(0, activeCap.baseAtWarningMs - base)
        : 0;
    const override = activeCap ? Math.max(0, activeCap.remainingMs - elapsed) : null;

    let effective: number | null = null;
    if (base != null && override != null) {
      // Never show *more* time than either the client baseline
      // or the most recent server override.
      effective = Math.min(base, override);
    } else if (override != null) {
      effective = override;
    } else {
      effective = base;
    }

    const isOverrideActive = override != null;
    const isCapped = isOverrideActive && base != null && override < base;

    return {
      effectiveTimeRemainingMs: effective,
      isServerOverrideActive: isOverrideActive,
      isServerCapped: isCapped,
    };
  }, [base, activeCap]);

  return { effectiveTimeRemainingMs, isServerOverrideActive, isServerCapped };
}
