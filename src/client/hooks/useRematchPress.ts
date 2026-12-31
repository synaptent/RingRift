import { useEffect, useRef, type MouseEvent, type PointerEvent, type TouchEvent } from 'react';

type Press = Pick<MouseEvent, 'clientX' | 'clientY' | 'timeStamp'>;

function remember(event: Press & { detail: number }): Press | null {
  const { clientX, clientY, timeStamp } = event;
  return event.detail ? { clientX, clientY, timeStamp } : null;
}

// Match the board's double-tap interval and drag tolerance. Decide at press
// time so a slow release cannot turn a repeat into a fresh action.
function repeats(tap: Press | null, event: Press) {
  return (
    !!tap &&
    event.timeStamp - tap.timeStamp < 300 &&
    Math.hypot(event.clientX - tap.clientX, event.clientY - tap.clientY) < 6
  );
}

/** A repeated start or rematch press can land on a choice or on the new board. */
export function useRematchPress(start: () => void, playing: boolean) {
  const last = useRef<Press | null>(null);
  const repeated = useRef(false);

  function playAgain(event: MouseEvent<HTMLButtonElement>) {
    last.current = remember(event);
    start();
  }

  // The opponent choice is a native dialog outside the React tree. While
  // setup or the result is open, watch only the launch and opponent buttons.
  useEffect(() => {
    if (playing) return;
    let blocked: Element | null = null;
    const button = (event: Event) =>
      event.target instanceof Element
        ? event.target.closest('[data-game-start], [data-rematch-choice]')
        : null;
    const down = (event: globalThis.PointerEvent) => {
      blocked = repeats(last.current, event) ? button(event) : null;
      last.current = null;
    };
    const click = (event: globalThis.MouseEvent) => {
      const action = button(event);
      if (!action) return;
      if (blocked === action && event.detail) {
        event.preventDefault();
        event.stopPropagation();
      } else {
        last.current = remember(event);
      }
      blocked = null;
    };
    document.addEventListener('pointerdown', down, true);
    document.addEventListener('click', click, true);
    return () => {
      document.removeEventListener('pointerdown', down, true);
      document.removeEventListener('click', click, true);
    };
  }, [playing]);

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
    playAgain,
    guard: {
      onPointerDownCapture,
      onTouchStartCapture,
      onClickCapture: ignoreRepeat,
      onDoubleClickCapture: ignoreRepeat,
    },
  };
}
