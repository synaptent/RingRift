import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { positionsEqual, type Position } from '../../../shared/types/game';

/** What a host allows while its player is choosing a move. */
export interface StackDrag {
  /** Only this player's stacks can be picked up. */
  player: number;
  /** Where the picked stack may land. */
  targets: readonly Position[];
  /** The stack was let go over a space it cannot land on. */
  onMiss: (to: Position) => void;
}

interface Options {
  liveSession: object | undefined;
  reviewing: boolean;
  drag: StackDrag | undefined;
  selected: Position | undefined;
  onCellClick: ((position: Position) => void) | undefined;
  onClearSelection: (() => void) | undefined;
}

/** How far the pointer travels before a press becomes a drag, in pixels. */
export const DRAG_START_PX = 6;
/** The browser may report a click just after a drag ends. */
const CLICK_AFTER_DRAG_MS = 60;

/** The space under a point, if it belongs to this board. */
function spaceAt(board: HTMLElement, x: number, y: number): Position | null {
  const space = document.elementFromPoint(x, y)?.closest<HTMLElement>('[data-x][data-y]');
  if (!space || !board.contains(space)) return null;
  const { x: col, y: row, z } = space.dataset;
  return {
    x: Number(col),
    y: Number(row),
    ...(z === undefined ? {} : { z: Number(z) }),
  };
}

/**
 * Dragging a stack is another way to press twice: picking it up presses the stack,
 * and letting go presses the space below. A press can also place a ring or pay a cap,
 * so a drag only ever presses an unpicked stack of the player's own, and then one of
 * that stack's landing spaces.
 */
export function useStackDrag(options: Options) {
  const latest = useRef(options);
  // A cell can stay mounted through Undo or the return from a recording.
  // Even empty cells can receive the click of a press begun on the old board.
  const press = useRef<{ id: number; cancelled: boolean } | null>(null);
  const gesture = useRef<{ cancel: () => void; stop: () => void } | null>(null);
  // Only the live stack the player carried can skip its trip on arrival.
  const [dropped, setDropped] = useState<{
    from: Position;
    to: Position;
    player: number;
    liveSession: object | undefined;
  } | null>(null);
  useLayoutEffect(() => {
    const previous = latest.current;
    const changedBoard =
      options.liveSession !== previous.liveSession || options.reviewing !== previous.reviewing;
    if (changedBoard) setDropped(null);
    // Even a press on an empty space can place a ring for the next player.
    if (changedBoard || options.drag?.player !== previous.drag?.player) {
      if (press.current) press.current.cancelled = true;
      gesture.current?.cancel();
    }
    latest.current = options;
  });

  const [dragged, setDragged] = useState<Position | null>(null);
  const boardRef = useRef<HTMLDivElement>(null);
  const ghostRef = useRef<HTMLDivElement>(null);
  const point = useRef({ x: 0, y: 0 });
  const endedAt = useRef(-Infinity);

  /** Moves the carried stack without drawing the whole board again. */
  const follow = useCallback(() => {
    const ghost = ghostRef.current;
    const board = boardRef.current?.getBoundingClientRect();
    if (!ghost || !board) return;
    const x = point.current.x - board.left - ghost.offsetWidth / 2;
    const y = point.current.y - board.top - ghost.offsetHeight / 2;
    ghost.style.transform = `translate(${x}px, ${y}px)`;
  }, []);
  useLayoutEffect(follow, [dragged, follow]);
  useEffect(() => () => gesture.current?.stop(), []);

  const cancelPress = useCallback(() => {
    if (press.current) press.current.cancelled = true;
    gesture.current?.cancel();
  }, []);

  const start = (e: React.PointerEvent, from: Position) => {
    const { drag, selected } = latest.current;
    if (!drag || e.button !== 0 || !e.isPrimary) return;
    // A finger on any other stack may be scrolling the page.
    if (e.pointerType === 'touch' && !(selected && positionsEqual(selected, from))) return;

    gesture.current?.stop();
    const { pointerId, pointerType, clientX, clientY } = e;
    let moving = false;
    let cancelled = false;

    // A release over the original stack can still produce a click and place a
    // ring. Keep listening for that release even after putting the stack down.
    const cancel = () => {
      cancelled = true;
      setDragged(null);
    };

    const pickUp = () => {
      const picked = latest.current.selected;
      if (picked && positionsEqual(picked, from)) return;
      if (picked && latest.current.onClearSelection) flushSync(latest.current.onClearSelection);
      // A quick release can arrive before React has committed the new targets.
      if (!cancelled) flushSync(() => latest.current.onCellClick?.(from));
    };
    const onMove = (ev: PointerEvent) => {
      if (cancelled || ev.pointerId !== pointerId) return;
      point.current = { x: ev.clientX, y: ev.clientY };
      if (!moving) {
        if (Math.hypot(ev.clientX - clientX, ev.clientY - clientY) < DRAG_START_PX) return;
        if (!latest.current.drag) return cancel();
        moving = true;
        setDropped(null);
        setDragged(from);
        pickUp();
      }
      follow();
    };
    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      stop();
      if ((!moving && !cancelled) || !boardRef.current) return;
      endedAt.current = Date.now();
      if (cancelled) return;
      const to = spaceAt(boardRef.current, ev.clientX, ev.clientY);
      const now = latest.current;
      if (!to || !now.drag || positionsEqual(to, from)) return;
      const lands =
        now.selected &&
        positionsEqual(now.selected, from) &&
        now.drag.targets.some((target) => positionsEqual(target, to));
      if (!lands) return now.drag.onMiss(to);
      setDropped({ from, to, player: now.drag.player, liveSession: now.liveSession });
      now.onCellClick?.(to);
    };
    const onCancel = (ev: PointerEvent) => {
      if (ev.pointerId === pointerId) stop();
    };
    const onNewPress = (ev: PointerEvent) => {
      if (ev.pointerId === pointerId) stop();
      // Two fingers can pinch or scroll, never commit a move on release.
      else if (pointerType === 'touch' && ev.pointerType === 'touch') cancel();
    };
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') cancel();
    };
    // A reused pointer after a missed release belongs to a fresh press.
    const stop = () => {
      window.removeEventListener('pointerdown', onNewPress, true);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onCancel);
      window.removeEventListener('keydown', onKey);
      gesture.current = null;
      setDragged(null);
    };
    window.addEventListener('pointerdown', onNewPress, true);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onCancel);
    window.addEventListener('keydown', onKey);
    gesture.current = { cancel, stop };
  };

  // A release can generate both click and dblclick. Stopping the first event
  // alone would still let the second one confirm a ring placement.
  const swallowRelease = (e: React.MouseEvent) => {
    if (
      (press.current?.cancelled && e.detail > 0) ||
      Date.now() - endedAt.current < CLICK_AFTER_DRAG_MS
    ) {
      e.stopPropagation();
    }
  };
  const gridEvents = {
    // A new press can start immediately, even on an empty landing.
    onPointerDownCapture(e: React.PointerEvent) {
      if (!e.isPrimary || e.button !== 0) return;
      endedAt.current = -Infinity;
      press.current = { id: e.pointerId, cancelled: false };
    },
    onPointerUpCapture(e: React.PointerEvent) {
      if (!press.current || press.current.id !== e.pointerId) return;
      // The browser can deliver click and dblclick well after release. A new
      // press replaces this one, while keyboard activation has no click count.
      if (!press.current.cancelled) press.current = null;
    },
    onPointerCancelCapture(e: React.PointerEvent) {
      if (press.current?.id === e.pointerId) press.current = null;
    },
    onClickCapture: swallowRelease,
    onDoubleClickCapture: swallowRelease,
  };

  return { dragged, dropped, setDropped, start, gridEvents, boardRef, ghostRef, cancelPress };
}
