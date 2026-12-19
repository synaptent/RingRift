/**
 * Unit tests for useTouchGestures and useCellTouchGestures.
 *
 * The hooks are real; only time is controlled (jest modern fake timers, which
 * also control Date.now()). Touch events are minimal literals cast to
 * React.TouchEvent because the hooks read only `touches[n].clientX/clientY`
 * and call `preventDefault`.
 *
 * @jest-environment jsdom
 */

import type React from 'react';
import { renderHook } from '@testing-library/react';
import { useTouchGestures, useCellTouchGestures } from '../../src/client/hooks/useTouchGestures';
import type {
  TouchGestureCallbacks,
  TouchGestureOptions,
} from '../../src/client/hooks/useTouchGestures';

interface Cell {
  row: number;
  col: number;
}

type FakeTouchEvent = React.TouchEvent & { preventDefault: jest.Mock };

/** Fake clock start: far from 0, so the first tap is never a double-tap. */
const CLOCK_START = 1_000_000;

const CELL: Cell = { row: 2, col: 3 };

/** Builds a touch event with the given touch points (cast: only the used fields exist). */
function touchEvent(...points: Array<[number, number]>): FakeTouchEvent {
  return {
    touches: points.map(([clientX, clientY]) => ({ clientX, clientY })),
    preventDefault: jest.fn(),
  } as unknown as FakeTouchEvent;
}

function mockCallbacks() {
  return {
    onTap: jest.fn<void, [Cell]>(),
    onDoubleTap: jest.fn<void, [Cell]>(),
    onLongPress: jest.fn<void, [Cell]>(),
  };
}

function renderGestures(
  callbacks: TouchGestureCallbacks<Cell>,
  options?: TouchGestureOptions,
  data: Cell = CELL
) {
  return renderHook(
    (props: {
      callbacks: TouchGestureCallbacks<Cell>;
      data: Cell;
      options?: TouchGestureOptions;
    }) => useTouchGestures(props.callbacks, props.data, props.options),
    { initialProps: { callbacks, data, options } }
  );
}

type Handlers = ReturnType<typeof useTouchGestures>;

/** Touch start at (x, y), wait `ms`, touch end. Returns the end event. */
function press(handlers: Handlers, ms: number, x = 0, y = 0): FakeTouchEvent {
  handlers.onTouchStart(touchEvent([x, y]));
  jest.advanceTimersByTime(ms);
  const end = touchEvent();
  handlers.onTouchEnd(end);
  return end;
}

beforeEach(() => {
  jest.useFakeTimers();
  jest.setSystemTime(CLOCK_START);
});

afterEach(() => {
  jest.useRealTimers();
});

describe('useTouchGestures: tap', () => {
  it('calls onTap once with the data when the touch ends before the long-press delay', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 100);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onTap.mock.calls[0][0]).toBe(CELL);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('does not throw when no onTap callback is supplied', () => {
    const { result } = renderGestures({});

    expect(() => press(result.current, 100)).not.toThrow();
  });

  it('with onLongPress: a press of 499 ms is a tap and not a long-press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 499);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('with onLongPress: a press of 500 ms is a long-press and not a tap', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 500);

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onLongPress).toHaveBeenCalledWith(CELL);
  });

  it('without onLongPress: a press of 499 ms is a tap', () => {
    const onTap = jest.fn<void, [Cell]>();
    const onDoubleTap = jest.fn<void, [Cell]>();
    const { result } = renderGestures({ onTap, onDoubleTap });

    press(result.current, 499);

    expect(onTap).toHaveBeenCalledTimes(1);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
  });

  // NOTE(owner): src/client/hooks/useTouchGestures.ts:147-150 drops a touch end whose duration is
  // at least longPressDelay, and the long-press timer is only scheduled when onLongPress is
  // supplied (line 120), so without onLongPress a press of 500 ms or more fires nothing at all,
  // not even onTap.
  it('without onLongPress: a press of 500 ms fires no callback at all', () => {
    const onTap = jest.fn<void, [Cell]>();
    const onDoubleTap = jest.fn<void, [Cell]>();
    const { result } = renderGestures({ onTap, onDoubleTap });

    press(result.current, 500);

    expect(onTap).toHaveBeenCalledTimes(0);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('without onLongPress: a press of 2000 ms fires no callback at all', () => {
    const onTap = jest.fn<void, [Cell]>();
    const onDoubleTap = jest.fn<void, [Cell]>();
    const { result } = renderGestures({ onTap, onDoubleTap });

    press(result.current, 2000);

    expect(onTap).toHaveBeenCalledTimes(0);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('does not throw and fires nothing when a touch ends with no touch in progress', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    expect(() => result.current.onTouchEnd(touchEvent())).not.toThrow();

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('leaves no timer pending after the touch ends', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    expect(jest.getTimerCount()).toBe(1);
    result.current.onTouchEnd(touchEvent());

    expect(jest.getTimerCount()).toBe(0);
  });

  it('does not schedule a timer when no onLongPress callback is supplied', () => {
    const { result } = renderGestures({ onTap: jest.fn<void, [Cell]>() });

    result.current.onTouchStart(touchEvent([0, 0]));

    expect(jest.getTimerCount()).toBe(0);
  });

  it('uses the default long-press delay of 500 ms: nothing at 499 ms, fired at 500 ms', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(499);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
    jest.advanceTimersByTime(1);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
  });
});

describe('useTouchGestures: double-tap', () => {
  it('fires one onTap and one onDoubleTap for two taps 100 ms apart', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 0);
    jest.advanceTimersByTime(100);
    press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap.mock.calls[0][0]).toBe(CELL);
  });

  it('calls preventDefault on the end event of the second tap only', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);
    const start1 = touchEvent([0, 0]);
    const start2 = touchEvent([0, 0]);
    const end1 = touchEvent();
    const end2 = touchEvent();

    result.current.onTouchStart(start1);
    result.current.onTouchEnd(end1);
    jest.advanceTimersByTime(100);
    result.current.onTouchStart(start2);
    result.current.onTouchEnd(end2);

    expect(start1.preventDefault).toHaveBeenCalledTimes(0);
    expect(end1.preventDefault).toHaveBeenCalledTimes(0);
    expect(start2.preventDefault).toHaveBeenCalledTimes(0);
    expect(end2.preventDefault).toHaveBeenCalledTimes(1);
  });

  it('treats two taps 299 ms apart as a double-tap', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 0);
    jest.advanceTimersByTime(299);
    press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(1);
  });

  it('treats two taps 300 ms apart as two plain taps', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 0);
    jest.advanceTimersByTime(300);
    const end2 = press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(2);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(end2.preventDefault).toHaveBeenCalledTimes(0);
  });

  it('honours a custom doubleTapDelay: 199 ms is a double-tap and 200 ms is not', () => {
    const fast = mockCallbacks();
    const fastHook = renderGestures(fast, { doubleTapDelay: 200 });
    press(fastHook.result.current, 0);
    jest.advanceTimersByTime(199);
    press(fastHook.result.current, 0);

    const slow = mockCallbacks();
    const slowHook = renderGestures(slow, { doubleTapDelay: 200 });
    jest.advanceTimersByTime(1000);
    press(slowHook.result.current, 0);
    jest.advanceTimersByTime(200);
    press(slowHook.result.current, 0);

    expect(fast.onDoubleTap).toHaveBeenCalledTimes(1);
    expect(slow.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(slow.onTap).toHaveBeenCalledTimes(2);
  });

  it('treats a third tap right after a double-tap as a plain tap', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 0);
    jest.advanceTimersByTime(100);
    press(result.current, 0);
    jest.advanceTimersByTime(100);
    const end3 = press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(2);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(1);
    expect(end3.preventDefault).toHaveBeenCalledTimes(0);
  });

  it('without onDoubleTap, two quick taps are two taps and preventDefault is not called', () => {
    const onTap = jest.fn<void, [Cell]>();
    const { result } = renderGestures({ onTap });

    const end1 = press(result.current, 0);
    jest.advanceTimersByTime(100);
    const end2 = press(result.current, 0);

    expect(onTap).toHaveBeenCalledTimes(2);
    expect(end1.preventDefault).toHaveBeenCalledTimes(0);
    expect(end2.preventDefault).toHaveBeenCalledTimes(0);
  });

  // NOTE(owner): src/client/hooks/useTouchGestures.ts:154 compares `now - lastTapRef.current`
  // against doubleTapDelay and lastTapRef starts at 0 (line 90), so with a clock reading
  // below 300 (here 100 ms after the epoch; not reachable with a real Date.now()) the very
  // first tap after mount is reported as a double-tap.
  it('with a clock reading of 100, the first tap after mount is reported as a double-tap', () => {
    jest.setSystemTime(100);
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    const end = press(result.current, 0);

    expect(cb.onDoubleTap).toHaveBeenCalledTimes(1);
    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(end.preventDefault).toHaveBeenCalledTimes(1);
  });

  it('with a clock reading of 300, the first tap after mount is a plain tap', () => {
    jest.setSystemTime(300);
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });
});

describe('useTouchGestures: long-press', () => {
  it('calls onLongPress once with the data after 500 ms', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(500);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onLongPress.mock.calls[0][0]).toBe(CELL);
  });

  it('fires nothing at 499 ms and fires at 500 ms', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(499);
    const countAt499 = cb.onLongPress.mock.calls.length;
    jest.advanceTimersByTime(1);

    expect(countAt499).toBe(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
  });

  it('honours a custom longPressDelay of 800 ms: nothing at 799 ms, fired at 800 ms', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb, { longPressDelay: 800 });

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(799);
    const countAt799 = cb.onLongPress.mock.calls.length;
    jest.advanceTimersByTime(1);

    expect(countAt799).toBe(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
  });

  it('fires no tap and no double-tap when the touch ends after a long-press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 700);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('fires exactly once when no further touch events arrive', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(10_000);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(jest.getTimerCount()).toBe(0);
  });

  it('does not make a tap after a long-press count as the first half of a double-tap', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    press(result.current, 600);
    jest.advanceTimersByTime(50);
    press(result.current, 0);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('starting a second press replaces the pending long-press of the first', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(300);
    result.current.onTouchStart(touchEvent([0, 0]));
    expect(jest.getTimerCount()).toBe(1);
    jest.advanceTimersByTime(300);
    const countAt600 = cb.onLongPress.mock.calls.length;
    jest.advanceTimersByTime(200);

    expect(countAt600).toBe(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
  });
});

describe('useTouchGestures: gesture completion', () => {
  it('fires no tap at the end of a long-press even when a re-render raised longPressDelay during the press', () => {
    const cb = mockCallbacks();
    const { result, rerender } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: cb, data: CELL, options: { longPressDelay: 5000 } });
    jest.advanceTimersByTime(500);
    result.current.onTouchEnd(touchEvent());

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('ignores a touch end dispatched from inside onDoubleTap', () => {
    const ref: { handlers?: Handlers } = {};
    const onTap = jest.fn<void, [Cell]>();
    const onDoubleTap = jest.fn<void, [Cell]>(() => ref.handlers?.onTouchEnd(touchEvent()));
    const { result } = renderGestures({ onTap, onDoubleTap });
    ref.handlers = result.current;

    press(result.current, 0);
    jest.advanceTimersByTime(100);
    press(result.current, 0);

    expect(onDoubleTap).toHaveBeenCalledTimes(1);
    expect(onTap).toHaveBeenCalledTimes(1);
  });

  it('ignores a touch end dispatched from inside onLongPress after a re-render raised longPressDelay', () => {
    const ref: { handlers?: Handlers } = {};
    const onTap = jest.fn<void, [Cell]>();
    const onLongPress = jest.fn<void, [Cell]>(() => ref.handlers?.onTouchEnd(touchEvent()));
    const callbacks = { onTap, onLongPress };
    const { result, rerender } = renderGestures(callbacks);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks, data: CELL, options: { longPressDelay: 5000 } });
    ref.handlers = result.current;
    jest.advanceTimersByTime(500);

    expect(onLongPress).toHaveBeenCalledTimes(1);
    expect(onTap).toHaveBeenCalledTimes(0);
  });
});

describe('useTouchGestures: move', () => {
  it('keeps the long-press when the finger moves exactly 10 px (6-8-10)', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([106, 208]));
    jest.advanceTimersByTime(500);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
  });

  it('keeps the tap when the finger moves exactly 10 px (6-8-10)', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([106, 208]));
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(1);
  });

  it('cancels the long-press and its timer when the finger moves just over 10 px (7-8)', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([107, 208]));
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(1000);

    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('cancels the tap when the finger moves just over 10 px (7-8)', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([107, 208]));
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('cancels when the finger moves 11 px to the left (negative direction)', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([89, 200]));
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('cancels when the finger moves 11 px straight up', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([100, 200]));
    result.current.onTouchMove(touchEvent([100, 189]));
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('honours a custom moveThreshold of 20: a move of (12, 15) keeps and (12, 17) cancels', () => {
    const keep = mockCallbacks();
    const keepHook = renderGestures(keep, { moveThreshold: 20 });
    keepHook.result.current.onTouchStart(touchEvent([0, 0]));
    keepHook.result.current.onTouchMove(touchEvent([12, 15]));
    keepHook.result.current.onTouchEnd(touchEvent());

    const cancel = mockCallbacks();
    const cancelHook = renderGestures(cancel, { moveThreshold: 20 });
    cancelHook.result.current.onTouchStart(touchEvent([0, 0]));
    cancelHook.result.current.onTouchMove(touchEvent([12, 17]));
    cancelHook.result.current.onTouchEnd(touchEvent());

    expect(keep.onTap).toHaveBeenCalledTimes(1);
    expect(cancel.onTap).toHaveBeenCalledTimes(0);
  });

  it('measures movement from the start point, not from the previous move', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    result.current.onTouchMove(touchEvent([6, 0]));
    result.current.onTouchMove(touchEvent([12, 0]));
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('does nothing, and does not throw, when a move arrives with no touch in progress', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    expect(() => result.current.onTouchMove(touchEvent([500, 500]))).not.toThrow();
    press(result.current, 100);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
  });

  it('does nothing when a move arrives after a completed long-press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(500);

    expect(() => result.current.onTouchMove(touchEvent([500, 500]))).not.toThrow();
    result.current.onTouchEnd(touchEvent());

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  // NOTE(owner): src/client/hooks/useTouchGestures.ts:177-178 reads `e.touches[0].clientX` with no
  // length check, so a move event with an empty touches list during a press throws TypeError
  // (a TouchEvent whose touches list is empty is not something verified here to occur in
  // browsers; only the throw is pinned).
  it('throws a TypeError when a move event with an empty touches list arrives during a press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));

    expect(() => result.current.onTouchMove(touchEvent())).toThrow(TypeError);
  });

  it('does not throw for a move event with an empty touches list when no touch is in progress', () => {
    const { result } = renderGestures(mockCallbacks());

    expect(() => result.current.onTouchMove(touchEvent())).not.toThrow();
  });
});

describe('useTouchGestures: cancel', () => {
  it('clears the pending long-press timer', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    result.current.onTouchCancel(touchEvent());
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(1000);

    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('makes a following end fire nothing', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    result.current.onTouchCancel(touchEvent());
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('allows a new press after a cancel to be a normal tap', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    result.current.onTouchCancel(touchEvent());
    press(result.current, 100);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
  });

  it('does not throw when a cancel arrives with no touch in progress', () => {
    const { result } = renderGestures(mockCallbacks());

    expect(() => result.current.onTouchCancel(touchEvent())).not.toThrow();
  });
});

describe('useTouchGestures: multi-touch', () => {
  it('a start with two touches starts nothing: no long-press, no tap, no timer', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0], [50, 50]));
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(1000);
    result.current.onTouchEnd(touchEvent());

    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('a start with zero touches starts nothing', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent());
    expect(jest.getTimerCount()).toBe(0);
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
  });

  it('a second finger landing clears the pending long-press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(200);
    result.current.onTouchStart(touchEvent([0, 0], [50, 50]));
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(1000);

    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  // NOTE(owner): src/client/hooks/useTouchGestures.ts:105-108 returns early on a multi-touch
  // start without resetting touchStartRef (set at line 111), so when a second finger lands
  // during a short press and the end event follows within the long-press delay, a tap still
  // fires for the earlier single-touch start.
  it('a tap still fires at the end when a second finger landed earlier during a short press', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(100);
    result.current.onTouchStart(touchEvent([0, 0], [50, 50]));
    jest.advanceTimersByTime(100);
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });
});

describe('useTouchGestures: two-finger tap', () => {
  it('fires exactly one onTap and no onDoubleTap when finger A lands, finger B lands, A lifts, B lifts', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb);
    const endA = touchEvent();
    const endB = touchEvent();

    result.current.onTouchStart(touchEvent([0, 0]));
    result.current.onTouchStart(touchEvent([0, 0], [50, 50]));
    result.current.onTouchEnd(endA);
    result.current.onTouchEnd(endB);

    expect(cb.onTap).toHaveBeenCalledTimes(1);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
    expect(endA.preventDefault).toHaveBeenCalledTimes(0);
    expect(endB.preventDefault).toHaveBeenCalledTimes(0);
  });
});

describe('useTouchGestures: disabled', () => {
  it('start and end fire nothing and schedule no timer', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb, { disabled: true });

    result.current.onTouchStart(touchEvent([0, 0]));
    expect(jest.getTimerCount()).toBe(0);
    jest.advanceTimersByTime(1000);
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('two quick taps fire nothing and do not call preventDefault', () => {
    const cb = mockCallbacks();
    const { result } = renderGestures(cb, { disabled: true });

    const end1 = press(result.current, 0);
    jest.advanceTimersByTime(100);
    const end2 = press(result.current, 0);

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
    expect(end1.preventDefault).toHaveBeenCalledTimes(0);
    expect(end2.preventDefault).toHaveBeenCalledTimes(0);
  });

  it('an end fires no tap when disabled turned true between start and end', () => {
    const cb = mockCallbacks();
    const { result, rerender } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: cb, data: CELL, options: { disabled: true } });
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('an end after disabled turned false again fires nothing when no new start happened', () => {
    const cb = mockCallbacks();
    const { result, rerender } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: cb, data: CELL, options: { disabled: true } });
    result.current.onTouchEnd(touchEvent());
    rerender({ callbacks: cb, data: CELL, options: { disabled: false } });
    result.current.onTouchEnd(touchEvent());

    expect(cb.onTap).toHaveBeenCalledTimes(0);
    expect(cb.onDoubleTap).toHaveBeenCalledTimes(0);
  });

  // NOTE(owner): the long-press timer is created at touch start (src/client/hooks/useTouchGestures.ts:121)
  // and nothing re-checks `disabled` when it fires (lines 122-128), so a press that began while
  // enabled still calls onLongPress after `disabled` turns true.
  it('a long-press scheduled before disabled turned true still fires', () => {
    const cb = mockCallbacks();
    const { result, rerender } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: cb, data: CELL, options: { disabled: true } });
    jest.advanceTimersByTime(500);

    expect(cb.onLongPress).toHaveBeenCalledTimes(1);
    expect(cb.onLongPress).toHaveBeenCalledWith(CELL);
  });
});

describe('useTouchGestures: re-render during a press', () => {
  const OTHER_CELL: Cell = { row: 7, col: 8 };

  it('the pending long-press uses the callbacks and data captured at touch start', () => {
    const first = mockCallbacks();
    const second = mockCallbacks();
    const { result, rerender } = renderGestures(first);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: second, data: OTHER_CELL, options: undefined });
    jest.advanceTimersByTime(500);

    expect(first.onLongPress).toHaveBeenCalledTimes(1);
    expect(first.onLongPress.mock.calls[0][0]).toBe(CELL);
    expect(second.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('the tap at touch end uses the current callbacks and current data', () => {
    const first = mockCallbacks();
    const second = mockCallbacks();
    const { result, rerender } = renderGestures(first);

    result.current.onTouchStart(touchEvent([0, 0]));
    rerender({ callbacks: second, data: OTHER_CELL, options: undefined });
    result.current.onTouchEnd(touchEvent());

    expect(first.onTap).toHaveBeenCalledTimes(0);
    expect(second.onTap).toHaveBeenCalledTimes(1);
    expect(second.onTap.mock.calls[0][0]).toBe(OTHER_CELL);
  });

  it('a re-render with new data, new callbacks and changed options does not cancel the pending long-press', () => {
    const first = mockCallbacks();
    const second = mockCallbacks();
    const { result, rerender } = renderGestures(first);

    result.current.onTouchStart(touchEvent([0, 0]));
    jest.advanceTimersByTime(200);
    rerender({
      callbacks: second,
      data: OTHER_CELL,
      options: { longPressDelay: 5000, moveThreshold: 1, doubleTapDelay: 1 },
    });
    expect(jest.getTimerCount()).toBe(1);
    jest.advanceTimersByTime(299);
    const countBeforeDelay = first.onLongPress.mock.calls.length;
    jest.advanceTimersByTime(1);

    expect(countBeforeDelay).toBe(0);
    expect(first.onLongPress).toHaveBeenCalledTimes(1);
    expect(first.onLongPress).toHaveBeenCalledWith(CELL);
  });

  it('keeps all four handler identities when callbacks, data and options are the same objects', () => {
    const cb = mockCallbacks();
    const options: TouchGestureOptions = { longPressDelay: 400 };
    const { result, rerender } = renderGestures(cb, options);
    const before = result.current;

    rerender({ callbacks: cb, data: CELL, options });

    expect(result.current.onTouchStart).toBe(before.onTouchStart);
    expect(result.current.onTouchEnd).toBe(before.onTouchEnd);
    expect(result.current.onTouchMove).toBe(before.onTouchMove);
    expect(result.current.onTouchCancel).toBe(before.onTouchCancel);
  });
});

describe('useTouchGestures: unmount', () => {
  it('does not call onLongPress after unmount', () => {
    const cb = mockCallbacks();
    const { result, unmount } = renderGestures(cb);

    result.current.onTouchStart(touchEvent([0, 0]));
    unmount();
    jest.advanceTimersByTime(1000);

    expect(cb.onLongPress).toHaveBeenCalledTimes(0);
  });

  it('leaves no timer pending after unmount during a press', () => {
    const { result, unmount } = renderGestures(mockCallbacks());

    result.current.onTouchStart(touchEvent([0, 0]));
    expect(jest.getTimerCount()).toBe(1);
    unmount();

    expect(jest.getTimerCount()).toBe(0);
  });

  it('unmounting with no press in progress does not throw and leaves no timer', () => {
    const { unmount } = renderGestures(mockCallbacks());

    expect(() => unmount()).not.toThrow();
    expect(jest.getTimerCount()).toBe(0);
  });
});

describe('useCellTouchGestures', () => {
  function renderCell(
    onTap: (() => void) | undefined,
    onDoubleTap: (() => void) | undefined,
    onLongPress: (() => void) | undefined,
    disabled?: boolean
  ) {
    return renderHook(() => useCellTouchGestures(onTap, onDoubleTap, onLongPress, disabled));
  }

  it('a tap calls onTap once with no arguments and nothing else', () => {
    const onTap = jest.fn();
    const onDoubleTap = jest.fn();
    const onLongPress = jest.fn();
    const { result } = renderCell(onTap, onDoubleTap, onLongPress);

    press(result.current, 100);

    expect(onTap.mock.calls).toEqual([[]]);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
    expect(onLongPress).toHaveBeenCalledTimes(0);
  });

  it('a double-tap calls onTap once and onDoubleTap once, each with no arguments', () => {
    const onTap = jest.fn();
    const onDoubleTap = jest.fn();
    const onLongPress = jest.fn();
    const { result } = renderCell(onTap, onDoubleTap, onLongPress);

    press(result.current, 0);
    jest.advanceTimersByTime(100);
    press(result.current, 0);

    expect(onTap.mock.calls).toEqual([[]]);
    expect(onDoubleTap.mock.calls).toEqual([[]]);
    expect(onLongPress).toHaveBeenCalledTimes(0);
  });

  it('a long-press calls onLongPress once with no arguments and nothing else', () => {
    const onTap = jest.fn();
    const onDoubleTap = jest.fn();
    const onLongPress = jest.fn();
    const { result } = renderCell(onTap, onDoubleTap, onLongPress);

    press(result.current, 500);

    expect(onLongPress.mock.calls).toEqual([[]]);
    expect(onTap).toHaveBeenCalledTimes(0);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
  });

  it('with onDoubleTap undefined, two quick taps are two taps', () => {
    const onTap = jest.fn();
    const { result } = renderCell(onTap, undefined, jest.fn());

    const end1 = press(result.current, 0);
    jest.advanceTimersByTime(100);
    const end2 = press(result.current, 0);

    expect(onTap).toHaveBeenCalledTimes(2);
    expect(end1.preventDefault).toHaveBeenCalledTimes(0);
    expect(end2.preventDefault).toHaveBeenCalledTimes(0);
  });

  it('with onLongPress undefined, no timer is scheduled', () => {
    const { result } = renderCell(jest.fn(), jest.fn(), undefined);

    result.current.onTouchStart(touchEvent([0, 0]));

    expect(jest.getTimerCount()).toBe(0);
  });

  it('with onTap undefined, a tap does not throw', () => {
    const { result } = renderCell(undefined, jest.fn(), jest.fn());

    expect(() => press(result.current, 100)).not.toThrow();
  });

  it('with disabled true, tap, double-tap and long-press all fire nothing', () => {
    const onTap = jest.fn();
    const onDoubleTap = jest.fn();
    const onLongPress = jest.fn();
    const { result } = renderCell(onTap, onDoubleTap, onLongPress, true);

    press(result.current, 0);
    jest.advanceTimersByTime(100);
    press(result.current, 0);
    press(result.current, 700);

    expect(onTap).toHaveBeenCalledTimes(0);
    expect(onDoubleTap).toHaveBeenCalledTimes(0);
    expect(onLongPress).toHaveBeenCalledTimes(0);
  });

  it('with disabled omitted, gestures are enabled', () => {
    const onTap = jest.fn();
    const { result } = renderCell(onTap, undefined, undefined);

    press(result.current, 100);

    expect(onTap).toHaveBeenCalledTimes(1);
  });

  // NOTE(owner): src/client/hooks/useTouchGestures.ts:216-221 builds a new callbacks object on
  // every render, and onTouchStart/onTouchEnd list `callbacks` as a dependency (lines 131 and
  // 168), so those two handlers get a new identity on every render of useCellTouchGestures
  // even with identical arguments; onTouchMove and onTouchCancel stay stable.
  it('returns new onTouchStart and onTouchEnd on every render and stable onTouchMove and onTouchCancel', () => {
    const onTap = jest.fn();
    const onDoubleTap = jest.fn();
    const onLongPress = jest.fn();
    const { result, rerender } = renderCell(onTap, onDoubleTap, onLongPress);
    const before = result.current;

    rerender();

    expect(result.current.onTouchStart).not.toBe(before.onTouchStart);
    expect(result.current.onTouchEnd).not.toBe(before.onTouchEnd);
    expect(result.current.onTouchMove).toBe(before.onTouchMove);
    expect(result.current.onTouchCancel).toBe(before.onTouchCancel);
  });
});
