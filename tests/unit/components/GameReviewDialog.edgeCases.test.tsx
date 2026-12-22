import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import type { GameReview } from '../../../src/client/services/gameReview';
import { createTestBoard, createTestMove } from '../../utils/fixtures';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('GameReviewDialog edge cases', () => {
  it('omits trailing separator when describing a move with no board coordinates', async () => {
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

    const stepText = screen.getByTestId('review-step').textContent ?? '';
    expect(stepText).toContain('Player 1 ·');
    expect(stepText.trim()).not.toMatch(/·\s*$/);
  });
});
