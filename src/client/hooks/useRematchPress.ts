import { useRef, type MouseEvent, type PointerEvent, type TouchEvent } from 'react';

/** A second press on Play again can land on a cell of the new board. */
export function useRematchPress(start: () => void, playing: boolean) {
  const last = useRef<{ x: number; y: number; time: number } | null>(null);
  const repeated = useRef(false);

  function playAgain(event: MouseEvent<HTMLButtonElement>) {
    last.current = event.detail
      ? { x: event.clientX, y: event.clientY, time: event.timeStamp }
      : null;
    start();
  }

  function onPointerDownCapture(event: PointerEvent) {
    const tap = last.current;
    last.current = null;
    // Match the board's double-tap interval and drag tolerance. Decide at
    // press time so a slow release cannot turn the repeat into a placement.
    repeated.current =
      playing &&
      !!tap &&
      event.timeStamp - tap.time < 300 &&
      Math.hypot(event.clientX - tap.x, event.clientY - tap.y) < 6;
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
