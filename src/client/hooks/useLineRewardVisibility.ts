import { createContext, useContext, useLayoutEffect, useRef } from 'react';
import type { LineRewardChoice, PlayerChoice } from '../../shared/types/game';

// The countdown adds a row above the choices after the initial render.
export const LineClockReady = createContext(true);

function isReadingElsewhere() {
  return (
    document.querySelector('[aria-modal="true"], dialog[open]') ||
    document.activeElement?.closest('input, textarea, select, [contenteditable="true"]')
  );
}

/** Show the timed alternatives without moving focus away from the board. */
export function useLineRewardVisibility(choice: LineRewardChoice) {
  const ready = useContext(LineClockReady);
  const shown = useRef<string | null>(null);
  const reveal = useRef<{ before: number; after: number } | null>(null);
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

  // A disconnect banner can shift the page during unmount, before a scroll
  // event. Observe changes while the player can actually scroll the offer.
  useLayoutEffect(() => {
    const page = document.scrollingElement;
    const forget = () => {
      if (reveal.current && page?.scrollTop !== reveal.current.after) reveal.current = null;
    };
    window.addEventListener('scroll', forget);
    return () => {
      window.removeEventListener('scroll', forget);
      if (page && reveal.current && !isReadingElsewhere()) page.scrollTop = reveal.current.before;
      reveal.current = null;
      shown.current = null;
    };
  }, []);

  useLayoutEffect(() => {
    const group = ref.current;
    if (!ready || !offer || !group || shown.current === offer) return;
    shown.current = offer;
    if (isReadingElsewhere()) return;

    const bounds = group.getBoundingClientRect();
    const height = window.innerHeight;
    if (bounds.top >= 0 && bounds.bottom <= height) return;

    // Keep the clock and the start of a very long list together.
    const target = bounds.height > height ? (group.querySelectorAll('button')[1] ?? group) : group;
    const page = document.scrollingElement;
    const start = page?.scrollTop;
    target.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    if (page && start !== undefined && page.scrollTop !== start) {
      const before = reveal.current?.after === start ? reveal.current.before : start;
      reveal.current = { before, after: page.scrollTop };
    }
  }, [offer, ready]);

  return ref;
}

/** A line payment is made on the board. Keep the top row accessible while showing the clock. */
export function useLinePaymentVisibility(choice: PlayerChoice | null | undefined, ready: boolean) {
  const notice = useRef<HTMLParagraphElement>(null);
  const shown = useRef<string | null>(null);
  const offer =
    choice?.type === 'ring_elimination' &&
    choice.eliminationContext === 'line' &&
    choice.timeoutAction
      ? JSON.stringify([choice.gameId, choice.id, choice.playerNumber, choice.options])
      : null;

  useLayoutEffect(() => {
    if (!offer) {
      shown.current = null;
      return;
    }
    const label = notice.current;
    if (!ready || !label || shown.current === offer) return;
    shown.current = offer;
    if (isReadingElsewhere()) return;

    const grid = label.closest('.game-table, main')?.querySelector('[role="grid"]');
    const page = document.scrollingElement;
    if (!grid || !page) return;
    const hidden = Math.ceil(label.getBoundingClientRect().bottom - window.innerHeight);
    if (hidden <= 0) return;
    const room = Math.floor(grid.getBoundingClientRect().top);
    if (hidden <= room) page.scrollTop += Math.min(hidden + 8, room);
  }, [offer, ready]);

  return notice;
}
