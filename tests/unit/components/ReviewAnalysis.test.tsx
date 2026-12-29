import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { ReviewAnalysis } from '../../../src/client/components/ReviewAnalysis';
import type { GameReview } from '../../../src/client/services/gameReview';
import { analysisRequest, readAnalysis } from '../../../src/client/services/reviewAnalysis';
import { createTestGameState } from '../../utils/fixtures';

function fixture() {
  const opening = createTestGameState({ currentPlayer: 1 });
  const end = createTestGameState({ gameStatus: 'completed', winner: 2 });
  const [played, preferred] = getValidMoves(opening).filter((m) => m.type === 'place_ring');
  const review: GameReview = {
    moves: [played],
    boardAt: () => opening.board,
    stateAt: (i) => (i === 0 ? opening : end),
  };
  const file = {
    rules: 'classic-2p-no-swap',
    board: 'square8',
    moves: [{ ...played, moveNumber: 1 }],
    values: [[0.5, -0.5], [-1, 1]],
    drops: [{ step: 1, player: 1, drop: 1.5, preferred: { ...preferred, moveNumber: 1 } }],
  };
  return { review, file, played, preferred };
}

it('seeks to the pre-move board and clears the old chart on an invalid replacement', async () => {
  const { review, file } = fixture();
  const seek = jest.fn();
  render(<ReviewAnalysis review={review} step={0} onSeek={seek} />);
  fireEvent.click(screen.getByText('Import analysis'));
  const pick = (text: string) => {
    const input = { text: async () => text, size: text.length };
    fireEvent.change(screen.getByLabelText('Analysis file'), { target: { files: [input] } });
  };
  pick(JSON.stringify(file));
  fireEvent.click(await screen.findByRole('button', { name: /Step 1.*Preferred/ }));
  expect(seek).toHaveBeenCalledWith(0);
  expect(screen.getByText('Player 2: -0.50')).toBeVisible();
  pick('{');
  expect(await screen.findByRole('alert')).toBeVisible();
  expect(screen.queryByRole('img')).not.toBeInTheDocument();
});

it('rejects a wrong game, unsupported rules, invalid values or misleading alternatives', () => {
  const { review, file, played, preferred } = fixture();
  const drop = file.drops[0];
  for (const patch of [
    { moves: [preferred] },
    { board: 'hex8' },
    { rules: 'points' },
    { values: [[0.5, 0.5], [-1, 1]] },
    { values: [[0.5, -0.5], [1, -1]] },
    { drops: [{ ...drop, preferred: played }] },
    { drops: [{ ...drop, preferred: { ...preferred, to: { x: 20, y: 1 } } }] },
    { drops: [{ ...drop, drop: 0.5 }] },
    { drops: [drop, drop] },
  ]) {
    expect(() => readAnalysis(review, JSON.stringify({ ...file, ...patch }))).toThrow();
  }
});

it('exports only action data with synthetic IDs, including nested positions', () => {
  const { review, played } = fixture();
  const move = {
    ...played,
    id: 'private-id',
    rrn: 'private-comment',
    thinkTime: 1440,
    to: { ...played.to, note: 'private-note' },
  };
  const request = analysisRequest({ ...review, moves: [move] });
  expect(request).toEqual({
    board: 'square8',
    rules: 'classic-2p-no-swap',
    moves: [{
      id: 'review-1',
      player: 1,
      type: 'place_ring',
      to: played.to,
      placementCount: played.placementCount,
    }],
  });
  expect(() => analysisRequest({
    ...review, moves: [{ ...move, extractionStacks: ['private-tag'] }],
  })).toThrow();
});

it('does not export departures or offer analysis for a non-board ending', () => {
  const { review, played } = fixture();
  for (const type of ['timeout', 'resign', 'swap_sides'] as const) {
    expect(() => analysisRequest({ ...review, moves: [{ ...played, type }] })).toThrow();
  }
  expect(() => analysisRequest({ ...review, resignationWinner: 2 })).toThrow();
});

it('does not offer an import for a points game', () => {
  const { review } = fixture();
  const stateAt = (step: number) => ({
    ...createTestGameState({ currentPlayer: 1, gameStatus: step ? 'completed' : 'active', winner: 2 }),
    rulesOptions: { scoring: 'multiplier' as const },
  });
  const { container } = render(
    <ReviewAnalysis review={{ ...review, stateAt }} step={0} onSeek={jest.fn()} />
  );
  expect(container).toBeEmptyDOMElement();
});
