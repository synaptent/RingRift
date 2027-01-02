import { useEffect, useRef, type MouseEvent, type PointerEvent, type TouchEvent } from 'react';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { remember, repeats } from '../utils/repeatPress';

// Opening or dismissing a panel can put a legal move under the same finger.
// Allow for 6–7 CSS pixels of touch drift without changing board gestures.
const CONTROL_REPEAT_RADIUS = 8;

/** A repeated press can land on a choice or on a newly exposed board. */
export function useRematchPress(start: () => void, playing: boolean) {
  const { last, guard, guardDismiss, rememberDismiss } = usePressGuard(playing);

  function playAgain(event: MouseEvent<HTMLButtonElement>) {
    last.current = remember(event, CONTROL_REPEAT_RADIUS);
    start();
  }

  // Two taps can take back a landing and its placement. Require a fresh
  // press to cross another seat's turn, including computer replies that
  // getUndoIndex skips on the way back to the last human action.
  function rememberUndo(event: MouseEvent | undefined, restored: ClientSandboxEngine) {
    if (!event?.detail) return;
    const next = restored.getUndoIndex();
    if (next === null) return;
    const { moveHistory, currentPlayer } = restored.getGameState();
    if (moveHistory.slice(next).some((move) => move.player !== currentPlayer)) {
      rememberDismiss(event);
    }
  }

  // During play, a button can expose an opponent prompt. After the game ends,
  // tapping anywhere on the table can skip the last position and reveal Play again.
  // Only guard the newly exposed choices, so board double taps still work.
  useEffect(() => {
    let tablePress: ReturnType<typeof remember> = null;
    let blocked: Element | null = null;
    // Load and Reset can start a position while a game is already on screen.
    const selector = '[data-game-start], [data-rematch-choice]';
    const button = (event: Event) =>
      event.target instanceof Element ? event.target.closest(selector) : null;
    const down = (event: globalThis.PointerEvent) => {
      const action = button(event);
      blocked = action && repeats(tablePress ?? last.current, event) ? action : null;
      if (blocked) {
        // Keep the first timestamp through the whole burst. Play again
        // sits inside the board guard, which would also clear it on press.
        event.stopPropagation();
        return;
      }
      tablePress = null;
      // Let the board's own guard handle taps after dismissing a choice.
      if (!playing || action) last.current = null;
    };
    // A blocked click is too late to stop focus moving to Play again.
    const keepFocus = (event: globalThis.MouseEvent) => {
      if (blocked && event.button === 0 && button(event) === blocked) event.preventDefault();
    };
    const click = (event: globalThis.MouseEvent) => {
      const action = button(event);
      if (!action) {
        // The tap may have replaced the guide it landed on. The path still leads to the table.
        const onTable = event
          .composedPath()
          .some((node) => node instanceof Element && node.matches('[data-local-game]'));
        const { target } = event;
        if (onTable && (!playing || (target instanceof Element && target.closest('button')))) {
          tablePress = remember(event, CONTROL_REPEAT_RADIUS);
        }
        return;
      }
      if (blocked === action && event.detail) {
        event.preventDefault();
        event.stopPropagation();
      } else {
        last.current = remember(event, CONTROL_REPEAT_RADIUS);
      }
      blocked = null;
    };
    document.addEventListener('pointerdown', down, true);
    document.addEventListener('mousedown', keepFocus, true);
    document.addEventListener('click', click, true);
    return () => {
      document.removeEventListener('pointerdown', down, true);
      document.removeEventListener('mousedown', keepFocus, true);
      document.removeEventListener('click', click, true);
    };
  }, [playing, last]);

  return { playAgain, guardDismiss, rememberDismiss, rememberUndo, guard };
}

function pressTarget(target: EventTarget) {
  return target instanceof Element ? target.closest('button, a') : null;
}

/**
 * The buttons a finger can mean when it lands just beside them, and where they are.
 * A browser can report the touch on the text it hit, but send the click to the button.
 */
function pressesNearby({ target, changedTouches }: TouchEvent) {
  const nearby = new Map<Element, DOMRect>();
  const finger = changedTouches?.[0];
  if (!finger || !(target instanceof Element)) return nearby;
  const { clientX: x, clientY: y } = finger;
  for (const button of target.ownerDocument.querySelectorAll('button, a')) {
    const box = button.getBoundingClientRect();
    const dx = Math.max(box.left - x, 0, x - box.right);
    const dy = Math.max(box.top - y, 0, y - box.bottom);
    if (Math.hypot(dx, dy) <= 24) nearby.set(button, box);
  }
  return nearby;
}

/** Protect the board exposed by dismissing a panel, without delaying deliberate moves. */
export function usePressGuard(playing = true) {
  const last = useRef<ReturnType<typeof remember>>(null);
  const repeated = useRef(false);
  const dropped = useRef(false);
  const controls = '.game-top-bar, .game-table-guide';
  const touched = useRef<{
    target: Element | null;
    control: boolean;
    nearby?: Map<Element, DOMRect> | undefined;
  } | null>(null);

  // Scrolling between touchend and click can turn a free choice into a paid one.
  // Guard the whole guide, in both directions, without blocking board gestures.
  function shifted(event: MouseEvent) {
    const from = touched.current;
    if (!from) return false;
    const to = pressTarget(event.target);
    if (!to || from.target === to) return false;
    const before = from.nearby?.get(to);
    if (before) {
      const now = to.getBoundingClientRect();
      if (Math.hypot(now.left - before.left, now.top - before.top) < 2) return false;
    }
    return from.control || !!to.closest(controls);
  }

  function rememberDismiss(event?: MouseEvent) {
    last.current = event ? remember(event, CONTROL_REPEAT_RADIUS) : null;
  }

  function guardDismiss<E extends MouseEvent>(close: (event?: E) => void) {
    return (event?: E) => {
      rememberDismiss(event);
      close(event);
    };
  }

  function onPointerDownCapture(event: PointerEvent) {
    touched.current = null;
    repeated.current = playing && repeats(last.current, event);
    // Ignoring a second tap must not let a third undo the other seat's
    // move or confirm a resignation. Keep the original press time.
    if (repeated.current) event.stopPropagation();
    else last.current = null;
  }
  function onTouchStartCapture(event: TouchEvent) {
    // A finger can start on the instruction itself. Remember the region even
    // when there is no button or the original button leaves before the click.
    const target = pressTarget(event.target);
    touched.current = {
      target,
      nearby: target ? undefined : pressesNearby(event),
      control: event.target instanceof Element && !!event.target.closest(controls),
    };
    // Don't start a long press or prime the board's next double tap.
    if (repeated.current) event.stopPropagation();
  }

  function onClickCapture(event: MouseEvent) {
    if (!event.detail) return;
    dropped.current = repeated.current || shifted(event);
    // The next click can come without a touch of its own, from a screen reader.
    touched.current = null;
    ignoreDropped(event);
  }
  function ignoreDropped(event: MouseEvent) {
    if (!event.detail || !dropped.current) return;
    event.preventDefault();
    event.stopPropagation();
  }

  return {
    last,
    guardDismiss,
    rememberDismiss,
    guard: {
      onPointerDownCapture,
      onMouseDownCapture(event: MouseEvent) {
        // The mouse event after a tap can move focus before we discard the click.
        if (event.button === 0 && (repeated.current || shifted(event))) event.preventDefault();
      },
      onTouchStartCapture,
      onClickCapture,
      onDoubleClickCapture: ignoreDropped,
    },
  };
}

// On a short screen, closing More can scroll a board cell or a ring count
// under the finger. A repeat on the toggle itself can still reopen it.
export function useMorePress() {
  const { last, guard } = usePressGuard(true);
  const toggle = (target: EventTarget) =>
    target instanceof Element && target.closest('[data-game-more]');

  return {
    ...guard,
    onPointerDownCapture(event: PointerEvent) {
      if (toggle(event.target)) last.current = null;
      guard.onPointerDownCapture(event);
    },
    onClick(event: MouseEvent) {
      // The native summary click toggles the details after bubbling.
      const summary = toggle(event.target);
      if (summary && summary.parentElement?.hasAttribute('open'))
        last.current = remember(event, CONTROL_REPEAT_RADIUS);
    },
  };
}
