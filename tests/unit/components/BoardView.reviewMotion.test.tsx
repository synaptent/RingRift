import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { BoardView, type MoveAnimationData } from '../../../src/client/components/BoardView';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import type { BoardState } from '../../../src/shared/types/game';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import hosted from '../../fixtures/hosted-recovery-712.json';
import { addStack, createTestBoard } from '../../utils/fixtures';

const pulse = '.animate-piece-appear, .animate-piece-move, .animate-capture-bounce';

it('restores the four paid rings on rewind without showing a fresh capture', async () => {
  const boards: BoardState[] = [];
  const game = reconstructStateAtMoveWithOptions(
    hosted as unknown as GameRecord,
    hosted.totalMoves,
    {
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
      onBeforeMove(state, step) {
        boards[step] = state.board;
      },
    }
  );
  boards.push(game.board);
  const review = { moves: game.moveHistory, boardAt: (i: number) => boards[i] ?? null };
  render(<GameReviewDialog load={async () => review} onBack={jest.fn()} offline />);
  const scrub = await screen.findByLabelText('Move scrubber');
  const seek = (value: string) => fireEvent.change(scrub, { target: { value } });
  seek('131');
  expect(screen.getByTestId('review-step')).toHaveTextContent('remove 4 rings from b7');
  expect(boards[131].stacks.get('1,1')?.stackHeight).toBe(3);
  seek('130');
  expect(boards[130].stacks.get('1,1')?.stackHeight).toBe(7);
  const payer = document.querySelector('[data-x="1"][data-y="1"]');
  expect(payer).toHaveAccessibleName(/stack height 7/i);
  expect(payer?.querySelector(pulse)).toBeNull();
});

describe.each(['square8', 'hex8'] as const)('%s snapshot navigation', (shape) => {
  const at = (x: number) => (shape === 'square8' ? { x, y: 0 } : { x, y: 0, z: -x });
  function view(
    mode: 'live' | 'replay' | 'history',
    heights: number[],
    pendingAnimation?: MoveAnimationData
  ) {
    const board = createTestBoard(shape);
    heights.forEach((height, x) => addStack(board, at(x), 1, height));
    return (
      <BoardView
        boardType={shape}
        board={board}
        traceMode={mode}
        {...(pendingAnimation && { pendingAnimation })}
      />
    );
  }

  it('drops a live pulse on entering history, then resumes from the returned live board', () => {
    const { container, rerender } = render(view('live', []));
    const animation = () => container.querySelector(pulse);
    rerender(view('live', [1]));
    expect(animation()).toHaveClass('animate-piece-appear');
    rerender(view('history', [1]));
    expect(animation()).toBeNull();
    rerender(view('history', [3, 1]));
    expect(animation()).toBeNull();
    rerender(view('live', [4, 1, 1]));
    expect(animation()).toBeNull();
    rerender(view('live', [5, 1, 1]));
    expect(animation()).toHaveClass('animate-capture-bounce');
  });

  it('animates only a recorded placement when seeking across unrelated stack changes', () => {
    jest.useFakeTimers();
    try {
      const { container, rerender } = render(view('replay', [1]));
      rerender(
        view('replay', [4, 1, 1], { type: 'place', to: at(1), playerNumber: 1, id: 'step' })
      );
      const cell = container.querySelector('[data-x="1"][data-y="0"]');
      expect(cell?.querySelector('.animate-piece-appear')).toBeInTheDocument();
      expect(container.querySelectorAll(pulse)).toHaveLength(1);
      act(() => {
        jest.advanceTimersByTime(450);
      });
      expect(container.querySelector(pulse)).toBeNull();
      // A recorded pass keeps the last trace, with no repeat of its placement.
      rerender(
        view('replay', [4, 1, 1], {
          type: 'place',
          to: at(1),
          playerNumber: 1,
          id: 'pass',
          settled: true,
        })
      );
      expect(container.querySelector(pulse)).toBeNull();
      rerender(view('replay', [5, 1, 1, 1]));
      expect(container.querySelector(pulse)).toBeNull();
    } finally {
      jest.useRealTimers();
    }
  });
});
