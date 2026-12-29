import { StrictMode } from 'react';
import { act, render } from '@testing-library/react';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { addStack, createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s move completion', (boardType) => {
  const pos = (x: number) => (boardType === 'square8' ? { x, y: 0 } : { x, y: 0, z: -x });
  const slide: MoveAnimationData = {
    id: 'slide',
    type: 'move',
    playerNumber: 1,
    from: pos(0),
    to: pos(2),
  };
  const show = (move: MoveAnimationData, done: () => void) => {
    const board = createTestBoard(boardType);
    addStack(board, move.to, move.playerNumber);
    return (
      <BoardView
        boardType={boardType}
        board={board}
        pendingAnimation={move}
        onAnimationComplete={done}
      />
    );
  };
  const advance = (ms: number) =>
    act(() => {
      jest.advanceTimersByTime(ms);
    });

  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('keeps the slide in progress on refresh and reports arrival once to the current host', () => {
    const initial = jest.fn();
    const latest = jest.fn();
    const view = render(show(slide, initial));
    advance(240);
    expect(initial).not.toHaveBeenCalled();
    view.rerender(show({ ...slide }, latest));
    advance(620);
    expect(initial).not.toHaveBeenCalled();
    expect(latest).toHaveBeenCalledTimes(1);
    const redraw = jest.fn();
    view.rerender(show(slide, redraw));
    advance(1200);
    expect(redraw).not.toHaveBeenCalled();
    expect(latest).toHaveBeenCalledTimes(1);
  });

  it('cancels a replaced move and completes the new one once', () => {
    const old = jest.fn();
    const current = jest.fn();
    const view = render(show(slide, old));
    advance(240);
    view.rerender(show({ ...slide, id: 'correction', to: pos(3) }, current));
    advance(100);
    expect(current).not.toHaveBeenCalled();
    advance(900);
    expect(old).not.toHaveBeenCalled();
    expect(current).toHaveBeenCalledTimes(1);
  });

  it('reports a chain only after its last landing, even with a refresh mid-hop', () => {
    const done = jest.fn();
    const chain: MoveAnimationData = {
      ...slide,
      type: 'chain_capture',
      intermediatePositions: [pos(1)],
    };
    const view = render(show(chain, done));
    advance(220);
    view.rerender(show(chain, done));
    advance(520);
    expect(done).not.toHaveBeenCalled();
    advance(740);
    expect(done).toHaveBeenCalledTimes(1);
  });

  it('does not notify the host after the board closes mid-slide', () => {
    const done = jest.fn();
    const view = render(show(slide, done));
    advance(200);
    view.unmount();
    advance(1400);
    expect(done).not.toHaveBeenCalled();
  });

  it('finishes a placement without travel only once, even under strict effects', () => {
    const done = jest.fn();
    const placement: MoveAnimationData = {
      id: 'place',
      type: 'place',
      playerNumber: 1,
      to: pos(3),
    };
    const view = render(<StrictMode>{show(placement, done)}</StrictMode>);
    view.rerender(<StrictMode>{show(placement, () => done())}</StrictMode>);
    expect(done).toHaveBeenCalledTimes(1);
  });
});
