import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { ReviewScoreChart } from '../../../src/client/components/ReviewScoreChart';
import type { GameReview } from '../../../src/client/services/gameReview';
import { createTestGameState, createTestMove, createTestPlayer } from '../../utils/fixtures';

const frames = [[0, 0], [2, 0], [2, 0], [2, 7], [5, 7], [5, 11]].map((points, step) =>
  createTestGameState({
    gameStatus: step === 5 ? 'finished' : 'active',
    rulesOptions: { scoring: 'multiplier' },
    turnPoints: { points, ringsAtTurnStart: 0 },
    players: [
      createTestPlayer(1, { name: step < 2 ? 'Ada' : 'Bea' }),
      createTestPlayer(2, { name: step < 2 ? 'Bea' : 'Ada' }),
    ],
  })
);

const review: GameReview = {
  moves: frames.slice(1).map<GameReview['moves'][number]>((_, i) => ({
    ...createTestMove(1),
    type: i === 1 ? 'swap_sides' : 'place_ring',
  })),
  stateAt: (step) => frames[step] ?? null,
  boardAt: (step) => frames[step]?.board ?? null,
};

it('follows colours across a swap and seeks to the three largest recorded gains', () => {
  const seek = jest.fn();
  const { rerender } = render(<ReviewScoreChart review={review} step={2} onSeek={seek} />);
  fireEvent.click(screen.getByText('Points over time'));
  expect(screen.getByText('Colour 1: 2')).toBeInTheDocument();
  expect(screen.getAllByRole('img')).toHaveLength(2);
  const buttons = screen.getAllByRole('button');
  expect(buttons.map((b) => b.textContent)).toEqual([
    'Step 3 · Colour 2 +7',
    'Step 5 · Colour 2 +4',
    'Step 4 · Colour 1 +3',
  ]);
  fireEvent.click(buttons[0]);
  expect(seek).toHaveBeenCalledWith(3);
  rerender(<ReviewScoreChart review={review} step={3} onSeek={seek} />);
  expect(screen.getByText('Colour 2: 7')).toBeInTheDocument();
});

it('uses rings for a classic game ending on the clock', () => {
  const classic: GameReview = {
    ...review,
    clockEnding: { expiredSeat: 2, winner: 1 },
    stateAt: (step) =>
      createTestGameState({
        players: [createTestPlayer(1, { eliminatedRings: step }), createTestPlayer(2)],
      }),
  };
  render(<ReviewScoreChart review={classic} step={4} onSeek={jest.fn()} />);
  fireEvent.click(screen.getByText('Rings eliminated over time'));
  expect(screen.getByText('Colour 1: 4')).toBeInTheDocument();
});

it('leaves playback alone for an unfinished game or a missing frame', () => {
  for (const missing of [3, 5]) {
    const partial = { ...review, stateAt: (i: number) => (i === missing ? null : frames[i]) };
    const { container } = render(<ReviewScoreChart review={partial} step={0} onSeek={jest.fn()} />);
    expect(container).toBeEmptyDOMElement();
  }
  const active = { ...review, moves: review.moves.slice(0, 3) };
  const { container } = render(<ReviewScoreChart review={active} step={0} onSeek={jest.fn()} />);
  expect(container).toBeEmptyDOMElement();
});
