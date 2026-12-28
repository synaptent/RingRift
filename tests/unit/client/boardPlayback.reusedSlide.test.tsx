import '@testing-library/jest-dom';
import { act, render, renderHook } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { useBoardPlayback } from '../../../src/client/hooks/useBoardPlayback';
import type { GameState, Move } from '../../../src/shared/types/game';
import { addStack, createTestBoard, createTestGameState } from '../../utils/fixtures';

const from = { x: 0, y: 0 };
const first = { x: 3, y: 0 };
const other = { x: 0, y: 3 };
const opening: Move = {
  id: 'opening',
  moveNumber: 1,
  player: 1,
  type: 'place_ring',
  to: from,
  placementCount: 1,
  timestamp: new Date(0),
  thinkTime: 0,
};

function snapshot(to?: typeof first) {
  const board = createTestBoard('square8');
  addStack(board, to ?? from, 1);
  const history: Move[] = [opening];
  if (to)
    history.push({
      id: 'slide',
      type: 'move_stack',
      moveNumber: 2,
      player: 1,
      from,
      to,
      timestamp: new Date(1),
      thinkTime: 0,
    });
  return createTestGameState({
    id: 'one-game',
    board,
    currentPlayer: 1,
    currentPhase: 'movement',
    moveHistory: history,
  });
}

const usePlayback = (state: GameState) => useBoardPlayback(state, { over: false, localSeats: [1] });
function Board({ game }: { game: GameState }) {
  const playback = usePlayback(game);
  return (
    <BoardView
      boardType="square8"
      board={playback.shown?.board ?? game.board}
      pendingAnimation={playback.animation}
      onAnimationComplete={playback.onAnimationComplete}
    />
  );
}

describe('a slide played after taking a move back', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('removes the moving stack when the same landing receives a corrected board', () => {
    const view = render(<Board game={snapshot()} />);
    view.rerender(<Board game={snapshot(first)} />);
    expect(view.getByTestId('moving-stack')).toBeInTheDocument();
    const correction = snapshot(first);
    addStack(correction.board, first, 1, 2);
    view.rerender(<Board game={correction} />);
    expect(view.queryByTestId('moving-stack')).toBeNull();
  });

  it.each([first, other])('shows another flight to %p even at the same move number', async (to) => {
    const view = render(<Board game={snapshot()} />);
    view.rerender(<Board game={snapshot(first)} />);
    expect(view.getByTestId('moving-stack')).toBeInTheDocument();
    await act(() => jest.advanceTimersByTimeAsync(1800));
    expect(view.queryByTestId('moving-stack')).toBeNull();
    view.rerender(<Board game={snapshot()} />);
    view.rerender(<Board game={snapshot(to)} />);
    expect(view.getByTestId('moving-stack')).toBeInTheDocument();
    await act(() => jest.advanceTimersByTimeAsync(1800));
    expect(view.queryByTestId('moving-stack')).toBeNull();
  });

  it('ignores the earlier completion without restarting a slide on refresh', () => {
    const { result, rerender } = renderHook(usePlayback, { initialProps: snapshot() });
    rerender(snapshot(first));
    const oldId = result.current.animation?.id;
    const finishFirst = result.current.onAnimationComplete;
    rerender(snapshot());
    rerender(snapshot(other));
    const id = result.current.animation?.id;
    expect(result.current.animation?.to).toEqual(other);
    rerender(snapshot(other));
    expect(result.current.animation?.id).toBe(id);
    act(finishFirst);
    expect(result.current.playing).toBe(true);
    act(result.current.onAnimationComplete);
    expect(result.current.playing).toBe(false);
    expect(result.current.animation).toMatchObject({ id, settled: true });
    expect(id).not.toBe(oldId);
  });
});
