import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { addMarker, addStack, createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s recovery travel', (boardType) => {
  const pos = (x: number) => (boardType === 'square8' ? { x, y: 0 } : { x, y: 0, z: -x });
  const slide: MoveAnimationData = {
    id: 'recover',
    type: 'move',
    playerNumber: 2,
    from: pos(0),
    to: pos(1),
    asMarker: true,
  };
  const destination = '[data-x="1"][data-y="0"]';

  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('moves the marker once, without a second copy at the destination', () => {
    const board = createTestBoard(boardType);
    addMarker(board, slide.to, 2);
    const view = render(<BoardView boardType={boardType} board={board} pendingAnimation={slide} />);
    const marker = view.container.querySelector(destination + ' [data-piece="marker"]');
    expect(marker).toHaveAttribute('opacity', '0');
    const moving = screen.getByTestId('moving-stack').firstElementChild;
    expect(moving?.innerHTML).toBe(marker?.innerHTML);
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    expect(marker).not.toHaveAttribute('opacity', '0');
    expect(screen.queryByTestId('moving-stack')).not.toBeInTheDocument();
  });

  it('keeps a surviving stack on the board during a marker strike', () => {
    const board = createTestBoard(boardType);
    addStack(board, slide.to, 1, 2);
    const view = render(<BoardView boardType={boardType} board={board} pendingAnimation={slide} />);
    const stack = view.container.querySelector(destination + ' [data-piece="stack"]');
    expect(stack).toHaveAttribute('data-player', '1');
    expect(stack).not.toHaveAttribute('opacity', '0');
    const moving = screen.getByTestId('moving-stack').firstElementChild;
    expect(moving?.innerHTML).not.toBe(stack?.innerHTML);
  });

  it('still hides an ordinary travelling stack until it arrives', () => {
    const board = createTestBoard(boardType);
    addStack(board, slide.to, 2);
    const move = { ...slide, asMarker: false };
    const view = render(<BoardView boardType={boardType} board={board} pendingAnimation={move} />);
    const stack = view.container.querySelector(destination + ' [data-piece="stack"]');
    expect(stack).toHaveAttribute('opacity', '0');
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    expect(stack).not.toHaveAttribute('opacity', '0');
  });
});
