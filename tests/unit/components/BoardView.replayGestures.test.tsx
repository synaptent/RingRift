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
