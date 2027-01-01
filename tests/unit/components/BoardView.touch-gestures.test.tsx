import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import type { BoardState } from '../../../src/shared/types/game';

// Touch timing constants (must match BoardView.tsx)
const LONG_PRESS_DELAY_MS = 500;
const DOUBLE_TAP_DELAY_MS = 300;

// Helper to create empty board state
function createEmptyBoardState(type: 'square8' | 'square19' | 'hexagonal' = 'square8'): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: type === 'square8' ? 8 : type === 'square19' ? 19 : 11,
    type,
  };
}

// Helper to create touch events
function createTouch(target: Element, options: Partial<Touch> = {}): Touch {
  return {
    identifier: 0,
    target,
    clientX: 100,
    clientY: 100,
    pageX: 100,
    pageY: 100,
    screenX: 100,
    screenY: 100,
    radiusX: 0,
    radiusY: 0,
    rotationAngle: 0,
    force: 1,
    ...options,
  };
}

function createTouchEvent(type: string, target: Element, options: Partial<Touch> = {}) {
  const touch = createTouch(target, options);
  return new TouchEvent(type, {
    bubbles: true,
    cancelable: true,
    touches: type === 'touchend' ? [] : [touch],
    targetTouches: type === 'touchend' ? [] : [touch],
    changedTouches: [touch],
  });
}

describe('BoardView Touch Gestures', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  describe('Long Press Detection', () => {
    it('should trigger onCellLongPress after 500ms of continuous touch', async () => {
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellLongPress={onCellLongPress} />);

      const cell = screen.getAllByRole('button')[0];

      // Start touch
      fireEvent(cell, createTouchEvent('touchstart', cell));

      // Before threshold - should not trigger
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS - 100);
      });
      expect(onCellLongPress).not.toHaveBeenCalled();

      // At threshold - should trigger
      act(() => {
        jest.advanceTimersByTime(100);
      });
      expect(onCellLongPress).toHaveBeenCalledTimes(1);
    });

    it('should not trigger long press if touch ends before threshold', () => {
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellLongPress={onCellLongPress} />);

      const cell = screen.getAllByRole('button')[0];

      // Start touch
      fireEvent(cell, createTouchEvent('touchstart', cell));

      // Release before threshold
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS - 100);
      });
      fireEvent(cell, createTouchEvent('touchend', cell));

      // Advance past threshold
      act(() => {
        jest.advanceTimersByTime(200);
      });

      expect(onCellLongPress).not.toHaveBeenCalled();
    });

    it('should cancel long press if touch moves away', () => {
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellLongPress={onCellLongPress} />);

      const cell = screen.getAllByRole('button')[0];

      // Start touch
      fireEvent(cell, createTouchEvent('touchstart', cell));

      // Move touch (cancel gesture)
      act(() => {
        jest.advanceTimersByTime(200);
      });
      fireEvent(cell, createTouchEvent('touchmove', cell, { clientX: 200, clientY: 200 }));

      // Advance past threshold
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });

      expect(onCellLongPress).not.toHaveBeenCalled();
    });

    it.each([
      [LONG_PRESS_DELAY_MS, true],
      [LONG_PRESS_DELAY_MS - 100, false],
    ])('after %i ms, letting go presses nothing under the finger: %s', (elapsed, prevented) => {
      const board = createEmptyBoardState('square8');
      render(<BoardView boardType="square8" board={board} onCellLongPress={jest.fn()} />);
      const cell = screen.getAllByRole('button')[0];
      fireEvent(cell, createTouchEvent('touchstart', cell));
      act(() => {
        jest.advanceTimersByTime(elapsed);
      });
      // Without this the browser sends a click to a dialog the hold has opened.
      const release = createTouchEvent('touchend', cell);
      fireEvent(cell, release);
      expect(release.defaultPrevented).toBe(prevented);
    });

    it('leaves a slow tap to the browser when holding does nothing', () => {
      render(<BoardView boardType="square8" board={createEmptyBoardState('square8')} />);
      const cell = screen.getAllByRole('button')[0];
      fireEvent(cell, createTouchEvent('touchstart', cell));
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      const release = createTouchEvent('touchend', cell);
      fireEvent(cell, release);
      expect(release.defaultPrevented).toBe(false);
    });

    it('should fall back to onCellContextMenu if onCellLongPress not provided', () => {
      const onCellContextMenu = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellContextMenu={onCellContextMenu} />);

      const cell = screen.getAllByRole('button')[0];

      // Start touch and wait for long press
      fireEvent(cell, createTouchEvent('touchstart', cell));
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });

      expect(onCellContextMenu).toHaveBeenCalledTimes(1);
    });
  });

  describe.each(['square8', 'hex8'] as const)('%s touch gestures', (boardType) => {
    function setup(onClearSelection?: () => void) {
      const press = jest.fn();
      const doubleClick = jest.fn();
      const menu = jest.fn();
      const click = jest.fn();
      const { container } = render(
        <BoardView
          boardType={boardType}
          board={{
            ...createEmptyBoardState(),
            type: boardType,
            size: boardType === 'hex8' ? 9 : 8,
          }}
          onClearSelection={onClearSelection}
          onCellLongPress={press}
          onCellDoubleClick={doubleClick}
          onCellContextMenu={menu}
          onCellClick={click}
        />
      );
      const [cell, other] = Array.from(container.querySelectorAll('button[data-x]'));
      fireEvent(cell, createTouchEvent('touchstart', cell));
      return { cell, other, press, menu, click, doubleClick };
    }

    function nativeTouch(cell: Element, type: 'contextmenu' | 'click' | 'dblclick') {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: type === 'dblclick' ? 2 : 1,
      });
      if (type === 'contextmenu') {
        Object.defineProperty(event, 'pointerType', { value: 'touch' });
      } else {
        Object.defineProperty(event, 'sourceCapabilities', { value: { firesTouchEvents: true } });
      }
      fireEvent(cell, event);
    }

    it('does not place on a different cell when the board moves under a released tap', () => {
      const { cell, other, click, doubleClick } = setup();
      fireEvent.touchEnd(cell);
      nativeTouch(other, 'click');
      nativeTouch(other, 'dblclick');
      expect(click).not.toHaveBeenCalled();
      expect(doubleClick).not.toHaveBeenCalled();

      // A retry at the original spot must not take the two-ring shortcut.
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      expect(click).toHaveBeenCalledTimes(1);
      expect(doubleClick).not.toHaveBeenCalled();

      fireEvent(other, createTouchEvent('touchstart', other));
      fireEvent.touchEnd(other);
      nativeTouch(other, 'click');
      expect(click).toHaveBeenCalledTimes(2);
    });

    it('keeps mouse and keyboard input after a tap, even on a different cell', () => {
      const { cell, other, click } = setup();
      fireEvent.touchEnd(cell);
      fireEvent.click(other, { detail: 1 });
      fireEvent.click(other, { detail: 0 });
      expect(click).toHaveBeenCalledTimes(2);
    });

    it('keeps a cancelled tap off a different cell until a new touch begins', () => {
      const { cell, other, click } = setup();
      fireEvent.touchEnd(cell);
      fireEvent.blur(window);
      nativeTouch(other, 'click');
      expect(click).not.toHaveBeenCalled();

      fireEvent(other, createTouchEvent('touchstart', other));
      fireEvent.touchEnd(other);
      nativeTouch(other, 'click');
      expect(click).toHaveBeenCalledTimes(1);
    });

    const interruptions: [string, (cell: Element, other: Element) => void][] = [
      ['touch cancellation', (cell) => fireEvent.touchCancel(cell)],
      [
        'scrolling',
        (cell) => {
          fireEvent(cell, createTouchEvent('touchmove', cell, { clientY: 180 }));
          fireEvent.touchEnd(cell);
        },
      ],
      [
        'a pinch',
        (cell, other) => {
          const fingers = [createTouch(cell), createTouch(other, { identifier: 1 })];
          fireEvent.touchStart(other, { touches: fingers });
          fireEvent.touchEnd(other, { touches: [fingers[0]] });
          fireEvent.touchEnd(cell);
        },
      ],
      [
        'a second finger held outside the board',
        (cell) => {
          const outside = document.body;
          const second = createTouch(outside, { identifier: 1 });
          const fingers = [createTouch(cell), second];
          expect(
            fireEvent.touchStart(outside, { touches: fingers, changedTouches: [second] })
          ).toBe(true);
          act(() => {
            jest.advanceTimersByTime(LONG_PRESS_DELAY_MS + 100);
          });
          fireEvent.touchEnd(outside, { touches: [fingers[0]], changedTouches: [second] });
          fireEvent.touchEnd(cell);
        },
      ],
      [
        'an off-board contact',
        (cell) => {
          // A second finger can start outside the board and only show up at release.
          fireEvent.touchEnd(cell, { touches: [createTouch(document.body, { identifier: 1 })] });
        },
      ],
      [
        'switching apps without a blur or touchcancel',
        (cell) => {
          const hidden = jest.spyOn(document, 'hidden', 'get').mockReturnValue(true);
          try {
            fireEvent(document, new Event('visibilitychange'));
            act(() => {
              jest.advanceTimersByTime(LONG_PRESS_DELAY_MS + 100);
            });
          } finally {
            hidden.mockRestore();
          }
          fireEvent(document, new Event('visibilitychange'));
          fireEvent.touchEnd(cell);
        },
      ],
      [
        'window blur',
        (cell) => {
          fireEvent.blur(window);
          fireEvent.focus(window);
          fireEvent.touchEnd(cell);
        },
      ],
    ];

    it.each(interruptions)('ignores native touch actions after %s', (_, interrupt) => {
      const { cell, other, press, menu, click, doubleClick } = setup();
      interrupt(cell, other);
      nativeTouch(cell, 'contextmenu');
      nativeTouch(cell, 'click');
      nativeTouch(cell, 'dblclick');
      expect([press, menu, click, doubleClick].map((handler) => handler.mock.calls.length)).toEqual(
        [0, 0, 0, 0]
      );

      fireEvent.contextMenu(cell, { button: 2 });
      fireEvent.click(cell, { detail: 0 });
      fireEvent.doubleClick(cell, { detail: 2 });
      expect(menu).toHaveBeenCalledTimes(1);
      expect(click).toHaveBeenCalledTimes(1);
      expect(doubleClick).toHaveBeenCalledTimes(1);
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      expect(click).toHaveBeenCalledTimes(2);
    });

    function clickOnly() {
      const click = jest.fn();
      const { container } = render(
        <BoardView
          boardType={boardType}
          board={{
            ...createEmptyBoardState(),
            type: boardType,
            size: boardType === 'hex8' ? 9 : 8,
          }}
          onCellClick={click}
        />
      );
      const cell = container.querySelector('button[data-x]');
      if (!cell) throw new Error('Missing cell');
      return { click, cell };
    }

    it('leaves both rapid taps to the browser on click-only boards', () => {
      const { cell, click } = clickOnly();
      for (let i = 0; i < 2; i++) {
        fireEvent(cell, createTouchEvent('touchstart', cell));
        if (fireEvent(cell, createTouchEvent('touchend', cell))) nativeTouch(cell, 'click');
      }
      expect(click).toHaveBeenCalledTimes(2);
    });

    it.each(['same cell', 'different cell', 'changed offer', 'blur', 'no first click'])(
      'handles a shortcut redraw during the second tap on %s',
      (change) => {
        const click = jest.fn();
        const shortcut = jest.fn();
        const board = {
          ...createEmptyBoardState(),
          type: boardType,
          size: boardType === 'hex8' ? 9 : 8,
        };
        const view = (editing: boolean) => (
          <BoardView
            boardType={boardType}
            board={board}
            onCellClick={click}
            onCellDoubleClick={editing ? undefined : shortcut}
            touchKey={() => (editing && change === 'changed offer' ? 'other' : 'same')}
          />
        );
        const { container, rerender } = render(view(false));
        const [first, other] = Array.from(container.querySelectorAll('button[data-x]'));
        const second = change === 'different cell' ? other : first;
        fireEvent(first, createTouchEvent('touchstart', first));
        fireEvent.touchEnd(first);
        fireEvent(second, createTouchEvent('touchstart', second));
        if (change !== 'no first click') nativeTouch(first, 'click');
        click.mockClear();
        rerender(view(true));
        if (change === 'blur') fireEvent.blur(window);
        fireEvent.touchEnd(second);
        nativeTouch(second, 'click');
        nativeTouch(second, 'dblclick');
        expect(click).toHaveBeenCalledTimes(change === 'same cell' ? 1 : 0);
        expect(shortcut).not.toHaveBeenCalled();
      }
    );

    it.each(['tap', 'click'])('starts a fresh tap after a %s on another control', (action) => {
      const { cell, click, doubleClick } = setup();
      const undo = render(<button>Take it back</button>).getByText('Take it back');
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      if (action === 'tap') {
        fireEvent(undo, createTouchEvent('touchstart', undo));
        fireEvent.touchEnd(undo);
      } else {
        fireEvent.click(undo);
      }

      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      expect(doubleClick).not.toHaveBeenCalled();
      expect(click).toHaveBeenCalledTimes(2);
    });

    it.each([true, false])(
      'keeps taps together only while the preview survives (undo %s)',
      (undo) => {
        const click = jest.fn();
        const doubleClick = jest.fn();
        const board = {
          ...createEmptyBoardState(),
          type: boardType,
          size: boardType === 'hex8' ? 9 : 8,
        };
        const view = (show: boolean) => (
          <BoardView
            boardType={boardType}
            board={board}
            onCellClick={click}
            onCellDoubleClick={doubleClick}
            pendingRingPlacement={show ? { positionKey: '0,0', playerNumber: 1, count: 1 } : null}
          />
        );
        const { container, rerender } = render(view(false));
        const cell = container.querySelector('button[data-x="0"][data-y="0"]');
        if (!cell) throw new Error('Missing center cell');
        const tap = () => {
          fireEvent(cell, createTouchEvent('touchstart', cell));
          fireEvent.touchEnd(cell);
          nativeTouch(cell, 'click');
        };
        tap();
        rerender(view(true));
        // Escape clears the preview without an intervening touch.
        rerender(view(!undo));
        tap();
        // The browser can still join the taps across a keyboard undo.
        nativeTouch(cell, 'dblclick');
        expect(doubleClick).toHaveBeenCalledTimes(undo ? 0 : 1);
        expect(click).toHaveBeenCalledTimes(undo ? 2 : 1);
      }
    );

    it('starts a fresh tap after Escape clears a stack without a placement preview', () => {
      const clear = jest.fn();
      const { cell, click, doubleClick } = setup(clear);
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      fireEvent.keyDown(cell, { key: 'Escape' });
      expect(clear).toHaveBeenCalledTimes(1);

      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      nativeTouch(cell, 'dblclick');
      expect(doubleClick).not.toHaveBeenCalled();
      expect(click).toHaveBeenCalledTimes(2);
    });

    it('handles a double tap once even with a late native double click', () => {
      const { cell, click, doubleClick } = setup();
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'dblclick');
      expect(doubleClick).toHaveBeenCalledTimes(1);
      expect(click).toHaveBeenCalledTimes(1);
      fireEvent.doubleClick(cell, { detail: 2 });
      expect(doubleClick).toHaveBeenCalledTimes(2);
    });

    it.each([0, LONG_PRESS_DELAY_MS])(
      'protects click-only boards on blur after %i ms but allows a slow tap',
      (delay) => {
        const { cell, click } = clickOnly();
        fireEvent(cell, createTouchEvent('touchstart', cell));
        act(() => {
          jest.advanceTimersByTime(delay);
        });
        fireEvent.blur(window);
        fireEvent.touchEnd(cell);
        nativeTouch(cell, 'click');
        expect(click).not.toHaveBeenCalled();

        fireEvent(cell, createTouchEvent('touchstart', cell));
        act(() => {
          jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
        });
        fireEvent.touchEnd(cell);
        nativeTouch(cell, 'click');
        expect(click).toHaveBeenCalledTimes(1);
      }
    );

    it('allows a tap with a slight wobble', () => {
      const { cell, click } = setup();
      fireEvent(cell, createTouchEvent('touchmove', cell, { clientX: 101 }));
      fireEvent.touchEnd(cell);
      nativeTouch(cell, 'click');
      expect(click).toHaveBeenCalledTimes(1);
    });

    it.each(interruptions)('does not join taps across %s', (_, interrupt) => {
      const { cell, other, doubleClick } = setup();
      const start = () => fireEvent(cell, createTouchEvent('touchstart', cell));
      const end = () => fireEvent(cell, createTouchEvent('touchend', cell));
      end();
      fireEvent.click(cell, { detail: 1 });
      start();
      interrupt(cell, other);
      expect(doubleClick).not.toHaveBeenCalled();

      start();
      end();
      expect(doubleClick).not.toHaveBeenCalled();
      start();
      end();
      expect(doubleClick).toHaveBeenCalledTimes(1);
    });

    it('cancels a held finger when the window loses focus', () => {
      const { press } = setup();
      fireEvent.blur(window);
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      expect(press).not.toHaveBeenCalled();
    });

    it.each([400, 600])('handles the gesture once with contextmenu at %i ms', (elapsed) => {
      const { cell, press, menu } = setup();
      act(() => {
        jest.advanceTimersByTime(elapsed);
      });
      expect(fireEvent.contextMenu(cell)).toBe(false);
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      fireEvent(cell, createTouchEvent('touchend', cell));
      expect(press).toHaveBeenCalledTimes(1);
      expect(menu).not.toHaveBeenCalled();
    });

    it('ignores the touch follow-up after release but keeps mouse, keyboard and new touches', () => {
      const { cell, other, press, menu, click, doubleClick } = setup();
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      fireEvent.contextMenu(other);
      expect(menu).toHaveBeenCalledTimes(1);
      fireEvent(cell, createTouchEvent('touchend', cell));
      nativeTouch(cell, 'contextmenu');
      nativeTouch(cell, 'click');
      nativeTouch(cell, 'dblclick');
      expect(doubleClick).not.toHaveBeenCalled();
      expect(menu).toHaveBeenCalledTimes(1);
      expect(click).not.toHaveBeenCalled();
      fireEvent.contextMenu(cell, { button: 2 });
      fireEvent.click(cell, { detail: 0 });
      expect(menu).toHaveBeenCalledTimes(2);
      expect(click).toHaveBeenCalledTimes(1);
      fireEvent(cell, createTouchEvent('touchstart', cell));
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      fireEvent(cell, createTouchEvent('touchend', cell));
      expect(press).toHaveBeenCalledTimes(2);
    });
  });

  describe('Double Tap Detection', () => {
    it('should trigger onCellDoubleClick for two taps within 300ms', () => {
      const onCellDoubleClick = jest.fn();
      const onCellClick = jest.fn();
      const board = createEmptyBoardState('square8');

      render(
        <BoardView
          boardType="square8"
          board={board}
          onCellClick={onCellClick}
          onCellDoubleClick={onCellDoubleClick}
        />
      );

      const cell = screen.getAllByRole('button')[0];

      // First tap
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent(cell, createTouchEvent('touchend', cell));

      // Second tap within threshold
      act(() => {
        jest.advanceTimersByTime(DOUBLE_TAP_DELAY_MS - 100);
      });
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent(cell, createTouchEvent('touchend', cell));

      expect(onCellDoubleClick).toHaveBeenCalledTimes(1);
    });

    it('should trigger single click for single tap', () => {
      const onCellClick = jest.fn();
      const onCellDoubleClick = jest.fn();
      const board = createEmptyBoardState('square8');

      render(
        <BoardView
          boardType="square8"
          board={board}
          onCellClick={onCellClick}
          onCellDoubleClick={onCellDoubleClick}
        />
      );

      const cell = screen.getAllByRole('button')[0];

      // Regular click (non-touch) should trigger onCellClick
      fireEvent.click(cell);

      expect(onCellClick).toHaveBeenCalledTimes(1);
      expect(onCellDoubleClick).not.toHaveBeenCalled();
    });

    it('should not trigger double click for taps outside threshold', () => {
      const onCellDoubleClick = jest.fn();
      const onCellClick = jest.fn();
      const board = createEmptyBoardState('square8');

      render(
        <BoardView
          boardType="square8"
          board={board}
          onCellClick={onCellClick}
          onCellDoubleClick={onCellDoubleClick}
        />
      );

      const cell = screen.getAllByRole('button')[0];

      // First tap
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent(cell, createTouchEvent('touchend', cell));

      // Wait past threshold
      act(() => {
        jest.advanceTimersByTime(DOUBLE_TAP_DELAY_MS + 100);
      });

      // Second tap - should be separate single tap (not double click)
      fireEvent(cell, createTouchEvent('touchstart', cell));
      fireEvent(cell, createTouchEvent('touchend', cell));

      // Neither tap triggers double click
      expect(onCellDoubleClick).not.toHaveBeenCalled();
      // onCellClick is called via the button's onClick handler, not touch events
      // Touch events only handle double-tap and long-press detection
    });
  });

  describe('Touch vs Click Disambiguation', () => {
    it('should not trigger click after long press', () => {
      const onCellClick = jest.fn();
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(
        <BoardView
          boardType="square8"
          board={board}
          onCellClick={onCellClick}
          onCellLongPress={onCellLongPress}
        />
      );

      const cell = screen.getAllByRole('button')[0];

      // Long press
      fireEvent(cell, createTouchEvent('touchstart', cell));
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS);
      });
      fireEvent(cell, createTouchEvent('touchend', cell));

      // Should trigger long press but not click
      expect(onCellLongPress).toHaveBeenCalledTimes(1);
      expect(onCellClick).not.toHaveBeenCalled();
    });

    it('should handle context menu on right click', () => {
      const onCellContextMenu = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellContextMenu={onCellContextMenu} />);

      const cell = screen.getAllByRole('button')[0];

      // Right click
      fireEvent.contextMenu(cell);

      expect(onCellContextMenu).toHaveBeenCalledTimes(1);
    });
  });

  describe('Multi-touch Handling', () => {
    it('should ignore multi-touch events at start', () => {
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(<BoardView boardType="square8" board={board} onCellLongPress={onCellLongPress} />);

      const cell = screen.getAllByRole('button')[0];

      // Start with multi-touch (should be ignored)
      const touches = [createTouch(cell), createTouch(cell, { identifier: 1 })];
      const multiTouchEvent = new TouchEvent('touchstart', {
        bubbles: true,
        cancelable: true,
        touches,
        targetTouches: touches,
        changedTouches: [touches[0]],
      });
      fireEvent(cell, multiTouchEvent);

      // Advance past threshold
      act(() => {
        jest.advanceTimersByTime(LONG_PRESS_DELAY_MS + 100);
      });

      // Should not trigger - multi-touch is ignored at start
      expect(onCellLongPress).not.toHaveBeenCalled();
    });
  });

  describe('Spectator Mode', () => {
    it('should not trigger interactions when isSpectator is true', () => {
      const onCellClick = jest.fn();
      const onCellLongPress = jest.fn();
      const board = createEmptyBoardState('square8');

      render(
        <BoardView
          boardType="square8"
          board={board}
          onCellClick={onCellClick}
          onCellLongPress={onCellLongPress}
          isSpectator={true}
        />
      );

      const cells = screen.getAllByRole('button');

      // Cells should be disabled in spectator mode
      cells.forEach((cell) => {
        expect(cell).toBeDisabled();
      });
    });
  });
});
