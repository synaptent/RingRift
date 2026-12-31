import { createContext, useContext, useLayoutEffect, useRef } from 'react';
import type { LineRewardChoice } from '../../shared/types/game';

// The countdown adds a row above the choices after the initial render.
export const LineClockReady = createContext(true);

/** Show the timed alternatives without moving focus away from the board. */
export function useLineRewardVisibility(choice: LineRewardChoice) {
  const ready = useContext(LineClockReady);
  const shown = useRef<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  // A repeated offer can have less time left. A new line can reuse all its IDs.
  const offer =
    choice.timeoutAction && (choice.timeoutMs ?? 0) > 0
      ? JSON.stringify([
          choice.gameId,
          choice.playerNumber,
          choice.id,
          choice.segments ?? choice.options,
        ])
      : null;

  useLayoutEffect(() => {
    const group = ref.current;
    if (!ready || !offer || !group || shown.current === offer) return;
    shown.current = offer;
    if (document.querySelector('[aria-modal="true"], dialog[open]')) return;
    if (document.activeElement?.closest('input, textarea, select, [contenteditable="true"]'))
      return;

    const bounds = group.getBoundingClientRect();
    const height = window.innerHeight;
    if (bounds.top >= 0 && bounds.bottom <= height) return;

    // Keep the clock and the start of a very long list together.
    const target = bounds.height > height ? (group.querySelectorAll('button')[1] ?? group) : group;
    target.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
  }, [offer, ready]);

  return ref;
}
