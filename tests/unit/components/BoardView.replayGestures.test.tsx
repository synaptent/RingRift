import { act, fireEvent, render } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s touch across a replay', (boardType) => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  function setup() {
    const board = createTestBoard(boardType);
    const press = jest.fn();
    const doubleTap = jest.fn();
    // SandboxBoardSection keeps the board mounted and removes actions during replay.
    function view(live: boolean) {
      return (
        <BoardView
          boardType={boardType}
          board={board}
          onCellLongPress={live ? (position) => press(position) : undefined}
          onCellContextMenu={live ? press : undefined}
          onCellDoubleClick={live ? doubleTap : undefined}
        />
      );
    }
    const { container, rerender } = render(view(true));
    const cell = container.querySelector<HTMLButtonElement>('button[data-x="0"][data-y="0"]');
    if (!cell) throw new Error('Missing test cell');
    const down = () => fireEvent.touchStart(cell, { touches: [{ identifier: 1 }] });
    const up = () => fireEvent.touchEnd(cell);
    const mode = (live: boolean) => rerender(view(live));
    return { cell, press, doubleTap, down, up, mode };
  }

  it.each(['onCellLongPress', 'onCellContextMenu'] as const)(
    'uses the latest %s permission while a finger is held',
    (handler) => {
      const board = createTestBoard(boardType);
      const place = jest.fn();
      // The online host wraps both actions to block a second move while sending.
      const view = (sending: boolean) => (
        <BoardView
          boardType={boardType}
          board={board}
          {...{ [handler]: () => !sending && place() }}
        />
      );
      const { container, rerender } = render(view(false));
      const cell = container.querySelector('button[data-x="0"][data-y="0"]');
      if (!cell) throw new Error('Missing test cell');
      fireEvent.touchStart(cell, { touches: [{ identifier: 1 }] });
      rerender(view(true));
      act(() => {
        jest.advanceTimersByTime(600);
      });
      fireEvent.touchEnd(cell);
      expect(place).not.toHaveBeenCalled();

      rerender(view(false));
      fireEvent.touchStart(cell, { touches: [{ identifier: 2 }] });
      rerender(view(false));
      act(() => {
        jest.advanceTimersByTime(600);
      });
      fireEvent.touchEnd(cell);
      expect(place).toHaveBeenCalledTimes(1);
    }
  );

  it('cancels a live press before it can place a ring while watching a replay', () => {
    const { down, up, mode, press } = setup();
    down();
    mode(false);
    act(() => {
      jest.advanceTimersByTime(600);
    });
    up();
    expect(press).not.toHaveBeenCalled();

    mode(true);
    down();
    mode(true);
    act(() => {
      jest.advanceTimersByTime(600);
    });
    up();
    expect(press).toHaveBeenCalledTimes(1);
  });

  it('ignores a native touch menu from a replay after returning to play', () => {
    const { cell, down, up, mode, press } = setup();
    mode(false);
    down();
    mode(true);
    up();
    const menu = new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
    Object.defineProperty(menu, 'pointerType', { value: 'touch' });
    fireEvent(cell, menu);
    expect(press).not.toHaveBeenCalled();

    fireEvent.contextMenu(cell, { button: 2 });
    expect(press).toHaveBeenCalledTimes(1);
  });

  it.each([
    'return from replay',
    'blur',
    'a new click-only offer',
    'a new offer after the double-tap interval',
    'an unchanged offer',
  ])('keeps a released touch with its original board across %s', (transition) => {
    const click = jest.fn();
    const doubleClick = jest.fn();
    const menu = jest.fn();
    const board = createTestBoard(boardType);
    const view = (live: boolean, offer: string) => (
      <BoardView
        boardType={boardType}
        board={board}
        traceMode={live ? 'live' : 'replay'}
        onCellClick={live ? click : undefined}
        onCellDoubleClick={
          live && transition !== 'a new click-only offer' ? doubleClick : undefined
        }
        onCellContextMenu={live ? menu : undefined}
        touchKey={live ? () => offer : undefined}
      />
    );
    const { container, rerender } = render(view(transition !== 'return from replay', 'first'));
    const cell = container.querySelector('button[data-x="0"][data-y="0"]');
    if (!cell) throw new Error('Missing test cell');
    function touch(target: Element) {
      fireEvent.touchStart(target, { touches: [{ identifier: 1, clientX: 0, clientY: 0 }] });
      fireEvent.touchEnd(target);
    }
    function nativeEvent(target: Element, type: string) {
      const event = new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        detail: type === 'dblclick' ? 2 : 1,
      });
      Object.defineProperty(event, 'pointerType', { value: 'touch' });
      fireEvent(target, event);
    }
    touch(cell);
    const unchanged = transition === 'an unchanged offer';
    if (transition === 'blur') fireEvent.blur(window);
    else {
      if (transition === 'a new offer after the double-tap interval') {
        act(() => {
          jest.advanceTimersByTime(350);
        });
      }
      rerender(view(true, unchanged ? 'first' : 'second'));
    }
    // The browser generates the native action after the finger is lifted.
    nativeEvent(cell, 'click');
    if (unchanged) {
      expect(click).toHaveBeenCalledTimes(1);
      return;
    }
    nativeEvent(cell, 'dblclick');
    nativeEvent(cell, 'contextmenu');
    expect(click).not.toHaveBeenCalled();
    expect(doubleClick).not.toHaveBeenCalled();
    expect(menu).not.toHaveBeenCalled();

    fireEvent.click(cell, { detail: 0 });
    fireEvent.contextMenu(cell, { button: 2 });
    expect(click).toHaveBeenCalledTimes(1);
    expect(menu).toHaveBeenCalledTimes(1);
    touch(cell);
    nativeEvent(cell, 'click');
    expect(click).toHaveBeenCalledTimes(2);
  });

  it('never combines a replay tap with the first live tap', () => {
    const { down, up, mode, doubleTap } = setup();
    mode(false);
    down();
    up();
    mode(true);
    down();
    up();
    expect(doubleTap).not.toHaveBeenCalled();
    down();
    up();
    expect(doubleTap).toHaveBeenCalledTimes(1);
  });
});
