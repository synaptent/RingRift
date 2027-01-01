import { createContext, useContext, useLayoutEffect, useRef } from 'react';
import type { LineRewardChoice, PlayerChoice } from '../../shared/types/game';
import { registerLineMenu } from '../utils/lineRewardClick';

// The countdown adds a row above the choices after the initial render.
export const LineClockReady = createContext(true);

function isReadingElsewhere() {
  return (
    document.querySelector('[aria-modal="true"], dialog[open]') ||
    document.activeElement?.closest('input, textarea, select, [contenteditable="true"]')
  );
}

// A choice in the guide can be an entire screen below the local board.
export function revealLocalBoard(table: React.RefObject<HTMLElement | null>) {
  if (isReadingElsewhere()) return;
  const grid = table.current?.querySelector<HTMLElement>('[role="grid"]');
  if (!grid) return;
  const { top, height } = grid.getBoundingClientRect();
  if (top < 0 && height <= window.innerHeight) {
    grid.scrollIntoView?.({ block: 'start', inline: 'nearest', behavior: 'instant' });
  }
}

/** After scrolling down to take a whole line, choose the payment back on the board. */
export function useLocalLinePayment(
  table: React.RefObject<HTMLElement | null>,
  choice: PlayerChoice | null
) {
  const payment =
    choice?.type === 'ring_elimination' &&
    choice.eliminationContext === 'line' &&
    choice.options.length > 1
      ? choice
      : null;
  useLayoutEffect(() => {
    if (payment) revealLocalBoard(table);
  }, [payment, table]);
}

function revealTarget(group: HTMLElement) {
  const bounds = group.getBoundingClientRect();
  const height = window.innerHeight;
  const clock = group.parentElement?.querySelector<HTMLElement>(':scope > [data-choice-clock]');
  const top = clock?.getBoundingClientRect().top ?? bounds.top;
  if (top >= 0 && bounds.top >= 0 && bounds.bottom <= height) return;

  // Include the countdown and timeout explanation, even when the buttons
  // alone fit. Leave room for the menu's bottom scroll margin.
  if (clock && top <= bounds.top && (top < 0 || bounds.bottom - top + 8 > height)) {
    return { target: clock, block: 'start' } as const;
  }
  const target = bounds.height > height ? (group.querySelectorAll('button')[1] ?? group) : group;
  return { target, block: 'nearest' } as const;
}

/** Scroll on a timer, but move focus only on an explicit request from the board. */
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
    const show = () => {
      const group = ref.current;
      if (!group || isReadingElsewhere()) return;
      const view = revealTarget(group);
      if (!view) return;
      const page = document.scrollingElement;
      const start = page?.scrollTop;
      view.target.scrollIntoView?.({ block: view.block, inline: 'nearest' });
      if (page && start !== undefined && page.scrollTop !== start) {
        const before = reveal.current?.after === start ? reveal.current.before : start;
        reveal.current = { before, after: page.scrollTop };
      }
    };

    if (ready && offer && shown.current !== offer) {
      shown.current = offer;
      show();
    }

    let timer: number | undefined;
    const unregister = registerLineMenu(choice, () => {
      const group = ref.current;
      if (!group || isReadingElsewhere()) return;
      // Focus the group, never the first (potentially costly) action.
      group.focus({ preventScroll: true });
      // Keep a paid button from moving under the second tap during
      // BoardView's 300 ms double-tap interval.
      window.clearTimeout(timer);
      const start = window.scrollY;
      timer = window.setTimeout(() => {
        if (document.activeElement === group && window.scrollY === start) show();
      }, 300);
    });
    return () => {
      window.clearTimeout(timer);
      unregister();
    };
  }, [choice, offer, ready]);

  return ref;
}

/** Pay for a line or territory on the board. Keep the top row accessible while showing the clock. */
export function useStackPaymentVisibility(choice: PlayerChoice | null | undefined, ready: boolean) {
  const notice = useRef<HTMLParagraphElement>(null);
  const shown = useRef<string | null>(null);
  const offer =
    choice?.type === 'ring_elimination' &&
    (choice.eliminationContext === 'line' || choice.eliminationContext === 'territory') &&
    choice.timeoutAction
      ? JSON.stringify([
          choice.gameId,
          choice.id,
          choice.playerNumber,
          choice.eliminationContext,
          choice.options,
        ])
      : null;

  useLayoutEffect(() => {
    if (!offer) {
      shown.current = null;
      return;
    }
    const label = notice.current;
    if (!ready || !label || shown.current === offer) return;
    shown.current = offer;
    revealBesideBoard(label, 'payment');
  }, [offer, ready]);

  return notice;
}

/** Reveal a short prompt only if the playable top row can stay on screen. */
export function revealBesideBoard(label: HTMLElement, kind?: 'payment' | 'swap') {
  if (isReadingElsewhere()) return;

  const grid = label.closest('.game-table, main')?.querySelector('[role="grid"]');
  const page = document.scrollingElement;
  if (!grid || !page) return;
  const hidden = Math.ceil(label.getBoundingClientRect().bottom - window.innerHeight);
  const bounds = grid.getBoundingClientRect();
  const room = Math.floor(bounds.top);
  if (kind === 'swap') {
    // Don't move a keyboard user's return target out of view when Help closes.
    const focus = document.activeElement;
    if (
      focus &&
      focus !== document.body &&
      focus.matches(':focus-visible') &&
      !grid.contains(focus)
    ) {
      return;
    }
  }

  // A sticky board can stay in view after rotation or a line menu scrolls
  // the new instruction above it. Include the clock and the full offer.
  const guide = label.closest('.game-table-guide');
  if (kind === 'swap' || (kind === 'payment' && guide)) {
    const top = Math.min(room, Math.floor((guide ?? label).getBoundingClientRect().top));
    if (top < 0 && hidden <= top) {
      page.scrollTop += Math.max(hidden, top - 8);
      return;
    }
  }
  if (hidden <= 0) return;
  if (hidden <= room) {
    page.scrollTop += Math.min(hidden + 8, room);
  } else if (kind === 'payment' && room > 0 && bounds.bottom > window.innerHeight) {
    // Even if the notice wraps past the screen, show the lower stacks.
    page.scrollTop += room;
  }
}
