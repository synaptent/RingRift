import { useEffect, useRef, type MouseEvent, type PointerEvent, type TouchEvent } from 'react';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';

type Press = Pick<MouseEvent, 'clientX' | 'clientY' | 'timeStamp'>;

function remember(event: Press & { detail: number }, radius = 6) {
  const { clientX, clientY, timeStamp } = event;
  return event.detail ? { clientX, clientY, timeStamp, radius } : null;
}

// Match the board's double-tap interval and drag tolerance. Decide at press
// time so a slow release cannot turn a repeat into a fresh action.
function repeats(tap: ReturnType<typeof remember>, event: Press) {
  return (
    !!tap &&
    event.timeStamp - tap.timeStamp < 300 &&
    Math.hypot(event.clientX - tap.clientX, event.clientY - tap.clientY) < tap.radius
  );
}

/** A repeated press can land on a choice or on a newly exposed board. */
export function useRematchPress(start: () => void, playing: boolean) {
  const { last, guard, guardDismiss, rememberDismiss } = usePressGuard(playing);

  function playAgain(event: MouseEvent<HTMLButtonElement>) {
    last.current = remember(event);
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

  // A board cell or turn button can expose an opponent prompt outside React.
  // Remember the press only for that prompt so board double taps still work.
  useEffect(() => {
    let tablePress: ReturnType<typeof remember> = null;
    let blocked: Element | null = null;
    const selector = playing ? '[data-rematch-choice]' : '[data-game-start], [data-rematch-choice]';
    const button = (event: Event) =>
      event.target instanceof Element ? event.target.closest(selector) : null;
    const down = (event: globalThis.PointerEvent) => {
      const action = button(event);
      blocked = action && repeats(tablePress ?? last.current, event) ? action : null;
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
        if (
          playing &&
          event.target instanceof Element &&
          event.target.closest('[data-local-game] button')
        ) {
          tablePress = remember(event, 8);
        }
        return;
      }
      if (blocked === action && event.detail) {
        event.preventDefault();
        event.stopPropagation();
      } else {
        last.current = remember(event);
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

/** Protect the board exposed by dismissing a panel, without delaying deliberate moves. */
export function usePressGuard(playing = true) {
  const last = useRef<ReturnType<typeof remember>>(null);
  const repeated = useRef(false);

  function rememberDismiss(event?: MouseEvent) {
    // Touch hit testing can shift a click on the close icon by 6–7 CSS pixels.
    last.current = event ? remember(event, 8) : null;
  }

  function guardDismiss(close: () => void) {
    return (event?: MouseEvent) => {
      rememberDismiss(event);
      close();
    };
  }

  function onPointerDownCapture(event: PointerEvent) {
    repeated.current = playing && repeats(last.current, event);
    last.current = null;
    if (repeated.current) event.stopPropagation();
  }
  function onTouchStartCapture(event: TouchEvent) {
    // Don't start a long press or prime the board's next double tap.
    if (repeated.current) event.stopPropagation();
  }

  function ignoreRepeat(event: MouseEvent) {
    if (!repeated.current || !event.detail) return;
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
        if (repeated.current && event.button === 0) event.preventDefault();
      },
      onTouchStartCapture,
      onClickCapture: ignoreRepeat,
      onDoubleClickCapture: ignoreRepeat,
    },
  };
}

// On a short screen, closing More can scroll a board cell or a ring count
// under the finger. A repeat on the toggle itself can still reopen it.
export function useMorePress() {
  const { last, guard } = usePressGuard(true);
  const touched = useRef<HTMLButtonElement | null>(null);
  const button = (target: EventTarget) =>
    target instanceof Element ? target.closest('button') : null;
  const toggle = (target: EventTarget) =>
    target instanceof Element && target.closest('[data-game-more]');

  return {
    ...guard,
    onPointerDownCapture(event: PointerEvent) {
      touched.current = null;
      if (toggle(event.target)) last.current = null;
      guard.onPointerDownCapture(event);
    },
    onTouchStartCapture(event: TouchEvent) {
      touched.current = button(event.target);
      guard.onTouchStartCapture(event);
    },
    onClickCapture(event: MouseEvent) {
      guard.onClickCapture(event);
      // Reflow between touchend and click can swap a landing and a ring
      // count under the finger. A new press or keyboard action is independent.
      const from = touched.current;
      touched.current = null;
      if (!event.detail || !from) return;
      const to = button(event.target);
      if (
        to &&
        from !== to &&
        (from.hasAttribute('data-ring-count') || to.hasAttribute('data-ring-count'))
      ) {
        event.preventDefault();
        event.stopPropagation();
      }
    },
    onClick(event: MouseEvent) {
      // The native summary click toggles the details after bubbling.
      const summary = toggle(event.target);
      if (summary && summary.parentElement?.hasAttribute('open')) last.current = remember(event, 8);
    },
  };
}
