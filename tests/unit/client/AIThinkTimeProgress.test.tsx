import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AIThinkTimeProgress } from '../../../src/client/components/AIThinkTimeProgress';
import type { BoardType } from '../../../src/shared/types/game';

function thinking(level: number, elapsedMs: number, boardType: BoardType, playerCount: number) {
  const { container } = render(
    <AIThinkTimeProgress
      isAiThinking
      thinkingStartedAt={Date.now() - elapsedMs}
      aiDifficulty={level}
      boardType={boardType}
      playerCount={playerCount}
    />
  );
  return container.querySelector('p');
}

describe('AIThinkTimeProgress', () => {
  it('shows a typical time for a strong level early in its search', () => {
    thinking(10, 1_000, 'square8', 2);
    expect(screen.getByText('Level 10 usually takes about 30 seconds.')).toBeInTheDocument();
  });

  it('explains a long search instead of looking stuck', () => {
    thinking(10, 35_000, 'square8', 2);
    expect(
      screen.getByText('Still looking. Level 10 can take up to 90 seconds.')
    ).toBeInTheDocument();
  });

  it.each([
    ['hex8', 8],
    ['square8', 6],
    ['hexagonal', 10],
    ['square19', 8],
  ] as const)('gives the measured level 6 time on %s until an answer is late', (board, seconds) => {
    const text = `Level 6 usually takes about ${seconds} seconds for each step, and a turn often has two or more steps.`;
    expect(thinking(6, 1_000, board, 2)).toHaveTextContent(text);
    expect(thinking(6, (seconds + 1.5) * 1_000, board, 2)).toHaveTextContent(text);
    expect(thinking(6, (seconds + 2.5) * 1_000, board, 2)).toHaveTextContent(
      'Still looking. Level 6 can take up to 30 seconds.'
    );
  });

  it.each([3, 4])('gives no level 6 time with %i players', (players) => {
    expect(thinking(6, 1_000, 'hexagonal', players)?.textContent).toBe(
      'Level 6 needs some time for each step, and a turn often has two or more steps.'
    );
  });

  it.each([
    [5, 'Level 5 usually takes about 5 seconds.'],
    [7, 'Level 7 usually takes about 10 seconds.'],
  ])('keeps the level %i text the same on every board', (level, text) => {
    expect(thinking(level, 1_000, 'hexagonal', 2)?.textContent).toBe(text);
    expect(thinking(level, 1_000, 'hex8', 4)?.textContent).toBe(text);
  });

  it.each([
    ['hexagonal', 2, 6, 5_000, 0.5],
    ['hex8', 2, 6, 4_000, 0.5],
    ['hexagonal', 3, 6, 2_500, 0.5],
    ['hexagonal', 2, 5, 2_500, 0.5],
    ['hexagonal', 2, 6, 10_500, 1],
  ] as const)(
    'fills the bar on %s with %i players at level %i after %i ms to %d',
    (board, players, level, elapsedMs, expected) => {
      jest.spyOn(Date, 'now').mockReturnValue(1_000_000);
      thinking(level, elapsedMs, board, players);
      const bar = screen.getByTestId('ai-think-time-progress').querySelector('[style]');
      expect(bar).toHaveStyle({ width: `${expected * 100}%` });
      jest.restoreAllMocks();
    }
  );
});
