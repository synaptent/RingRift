import '@testing-library/jest-dom';
import { act, fireEvent, render } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { createTestBoard } from '../../utils/fixtures';

describe('BoardView touch long-press cleanup edge cases', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('cancels pending long-press timer when BoardView unmounts', () => {
    const onCellLongPress = jest.fn();
    const board = createTestBoard('square8');
    const { container, unmount } = render(
      <BoardView boardType="square8" board={board} onCellLongPress={onCellLongPress} />
    );

    const cell = container.querySelector('button[data-x="0"][data-y="0"]') as HTMLButtonElement;
    expect(cell).toBeTruthy();

    fireEvent.touchStart(cell, { touches: [{ identifier: 1 }] });
    unmount();

    act(() => {
      jest.advanceTimersByTime(1000);
    });

    expect(onCellLongPress).not.toHaveBeenCalled();
  });

  it('cancels pending long-press timer when switching to spectator mode or starting a multi-touch gesture', () => {
    const onCellLongPress = jest.fn();
    const board = createTestBoard('square8');
    const { container, rerender } = render(
      <BoardView
        boardType="square8"
        board={board}
        isSpectator={false}
        onCellLongPress={onCellLongPress}
      />
    );

    const cell = container.querySelector('button[data-x="1"][data-y="1"]') as HTMLButtonElement;
    expect(cell).toBeTruthy();

    // Case 1: second finger starts a pinch/zoom gesture -> must cancel pending long-press
    fireEvent.touchStart(cell, { touches: [{ identifier: 1 }] });
    fireEvent.touchStart(cell, { touches: [{ identifier: 1 }, { identifier: 2 }] });

    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(onCellLongPress).not.toHaveBeenCalled();

    // Case 2: component flips to spectator mid-press -> must cancel pending long-press
    fireEvent.touchStart(cell, { touches: [{ identifier: 1 }] });
    rerender(
      <BoardView
        boardType="square8"
        board={board}
        isSpectator={true}
        onCellLongPress={onCellLongPress}
      />
    );

    act(() => {
      jest.advanceTimersByTime(1000);
    });
    expect(onCellLongPress).not.toHaveBeenCalled();
  });
});
