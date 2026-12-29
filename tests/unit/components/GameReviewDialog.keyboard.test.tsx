import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { createTestBoard, createTestMove } from '../../utils/fixtures';

it.each(['square8', 'hex8'] as const)(
  'lets Escape leave the %s review after navigating into the board',
  async (boardType) => {
    const board = createTestBoard(boardType);
    const back = jest.fn();
    const review = {
      moves: [{ ...createTestMove(1), type: 'place_ring' as const }],
      boardAt: () => board,
    };
    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={back} />);
    });
    const region = screen.getByTestId('board-view');
    act(() => region.focus());
    fireEvent.keyDown(region, { key: 'Home' });
    const cell = document.activeElement;
    if (!(cell instanceof HTMLButtonElement) || !region.contains(cell))
      throw new Error('Keyboard focus did not reach a board cell');
    fireEvent.keyDown(cell, { key: 'Escape' });
    expect(back).toHaveBeenCalledTimes(1);
    expect(region).not.toHaveTextContent('Selection cleared');
    expect(region).toHaveAccessibleName(/arrow keys to navigate/i);
    expect(region).not.toHaveAccessibleName(/select|question mark/i);
  }
);
