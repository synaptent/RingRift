import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { SAMPLE_HEX8_RGN } from '../../../src/client/components/NotationImportDialog';
import { replayGameNotation } from '../../../src/shared/engine/gameNotation';
import type { GameReview } from '../../../src/client/services/gameReview';
import { createTestBoard, createTestMove } from '../../utils/fixtures';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('GameReviewDialog edge cases', () => {
  it.each(['complete', 'before record', 'board only'] as const)(
    'explains an optional jump only at its decision, with %s snapshots',
    async (mode) => {
      const { moves, states } = replayGameNotation(SAMPLE_HEX8_RGN);
      const review: GameReview = {
        moves,
        boardAt: (step) => states[step]?.board ?? null,
        stateAt: (step) => {
          const state = states[step];
          if (!state || mode === 'board only') return null;
          if (mode === 'before record') {
            return { ...state, moveHistory: state.moveHistory.slice(0, -1) };
          }
          return state;
        },
      };
      const history = moves.map((m) => m.type);
      render(<GameReviewDialog load={async () => review} onBack={jest.fn()} offline />);
      const caption = await screen.findByTestId('review-step');
      const slider = screen.getByRole('slider', { name: 'Move scrubber' });
      const skip = history.indexOf('skip_capture') + 1;
      fireEvent.change(slider, { target: { value: String(skip) } });
      expect(caption).toHaveTextContent('Player 2 chose not to jump.');
      if (mode === 'board only') {
        expect(caption).not.toHaveTextContent('One option');
      } else {
        expect(caption).toHaveTextContent(/One option was to jump from c5 over f5 to [ghi]5\./);
      }
      fireEvent.click(screen.getByRole('button', { name: 'Step forward' }));
      expect(caption).toHaveTextContent('had no line to settle');
      expect(caption).not.toHaveTextContent('One option');
      expect(moves.map((m) => m.type)).toEqual(history);
    }
  );

  it('describes a move that has no board coordinates', async () => {
    const board = createTestBoard('square8');
    const moveWithoutCoords = {
      ...createTestMove(1, { id: 'm-choice' }),
      type: 'choose_line_option',
      from: undefined,
      to: undefined,
      captureTarget: undefined,
    };
    const review: GameReview = {
      moves: [moveWithoutCoords as unknown as GameReview['moves'][number]],
      boardAt: () => board,
    };

    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    });

    fireEvent.click(screen.getByRole('button', { name: /next|forward|step forward/i }));

    expect(screen.getByTestId('review-step')).toHaveTextContent(
      /^Player 1 chose what to do with a line\.$/
    );
  });
});
