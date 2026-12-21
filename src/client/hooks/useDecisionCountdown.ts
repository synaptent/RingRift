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
  if (typeof value !== 'number' || Number.isNaN(value)) return null;
  return value >= 0 ? value : 0;
}

type DecisionCap = Pick<PlayerChoice, 'gameId' | 'playerNumber' | 'id'> & { remainingMs: number };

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
  baseTimeRemainingMs,
  timeoutWarning,
}: UseDecisionCountdownArgs): DecisionCountdownState {
  const [cap, setCap] = useState<DecisionCap | null>(null);
  const lastAppliedWarning = useRef<DecisionPhaseTimeoutWarningPayload | null>(null);

  // A replacement choice renders before effects run. Do not briefly display
  // the previous choice's cap or emit a warning based on it.
  const overrideRemainingMs = cap && belongsTo(cap, pendingChoice) ? cap.remainingMs : null;

  useEffect(() => {
    // The server can omit choiceId. GameContext retains the event object,
    // so a warning already applied to one prompt must not transfer to another.
    const data = timeoutWarning?.data;
    const remainingMs = normalizeMs(data?.remainingMs);
    if (
      !pendingChoice ||
      !data ||
      timeoutWarning === lastAppliedWarning.current ||
      remainingMs === null ||
      data.playerNumber !== pendingChoice.playerNumber ||
      (data.gameId && pendingChoice.gameId && data.gameId !== pendingChoice.gameId) ||
      (data.choiceId && data.choiceId !== pendingChoice.id)
    ) {
      setCap((current) => (current && belongsTo(current, pendingChoice) ? current : null));
      return;
    }

    lastAppliedWarning.current = timeoutWarning;
    const { gameId, playerNumber, id } = pendingChoice;
    setCap((current) =>
      current && belongsTo(current, pendingChoice) && current.remainingMs === remainingMs
        ? current
        : { gameId, playerNumber, id, remainingMs }
    );
  }, [pendingChoice, timeoutWarning]);

  const { effectiveTimeRemainingMs, isServerOverrideActive, isServerCapped } = useMemo(() => {
    const base = normalizeMs(baseTimeRemainingMs);
    const override = normalizeMs(overrideRemainingMs);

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
  }, [baseTimeRemainingMs, overrideRemainingMs]);

  return { effectiveTimeRemainingMs, isServerOverrideActive, isServerCapped };
}
