import { act, cleanup, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AIThinkTimeProgress } from '../../../src/client/components/AIThinkTimeProgress';
import type { BoardType, RulesOptions } from '../../../src/shared/types/game';

function thinking(
  level: number,
  elapsedMs: number,
  boardType: BoardType,
  playerCount: number,
  rules?: RulesOptions
) {
  const { container } = render(
    <AIThinkTimeProgress
      isAiThinking
      thinkingStartedAt={Date.now() - elapsedMs}
      aiDifficulty={level}
      game={{ boardType, players: Array(playerCount).fill({}), rulesOptions: rules }}
    />
  );
  return container.querySelector('p');
}

describe('AIThinkTimeProgress', () => {
  beforeEach(() => {
    // Rendering on a busy runner must not count toward the computer's turn.
    jest.useFakeTimers({ now: 1_000_000 });
  });

  afterEach(() => {
    cleanup();
    jest.useRealTimers();
  });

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
    const message = thinking(6, 1_000, board, 2);
    expect(message).toHaveTextContent(text);

    // Keep the usual estimate through the two-second grace period.
    act(() => jest.advanceTimersByTime(seconds * 1_000 + 1_000));
    expect(message).toHaveTextContent(text);
    act(() => jest.advanceTimersByTime(250));
    expect(message).toHaveTextContent('Still looking. Level 6 can take up to 30 seconds.');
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
      thinking(level, elapsedMs, board, players);
      const bar = screen.getByTestId('ai-think-time-progress').querySelector('[style]');
      expect(bar).toHaveStyle({ width: `${expected * 100}%` });
    }
  );

  describe('with the new ladder', () => {
    const rules: RulesOptions = {
      swapRuleEnabled: false,
      ringsPerPlayer: 24,
      scoring: 'multiplier',
    };
    const answer = (players: string[]) => ({
      tiers: players.map((player, i) => ({
        difficulty: i + 1,
        board_type: 'square8',
        num_players: 2,
        availability: 'available',
        ai_type: 'whole_turn',
        rules,
        artifacts: { new_ladder: { player } },
      })),
    });
    const original = global.fetch;
    const fetchLevels = jest.fn();
    beforeAll(() => {
      global.fetch = fetchLevels;
    });
    afterAll(() => {
      global.fetch = original;
    });

    it('says how long its own players take, and asks the service only once', async () => {
      // A failed question is asked again.
      fetchLevels.mockResolvedValueOnce({ ok: false });
      thinking(2, 100, 'square8', 2, rules);
      expect(await screen.findByText('Level 2 usually takes about 1 second.')).toBeInTheDocument();
      await Promise.resolve();
      cleanup();

      fetchLevels.mockResolvedValue({
        ok: true,
        json: async () => answer([...Array(10).fill('greedy'), 'styles']),
      });
      thinking(10, 100, 'square8', 2, rules);
      expect(await screen.findByText('Level 10 usually takes about 1 second.')).toBeInTheDocument();
      cleanup();
      thinking(11, 5_000, 'square8', 2, rules);
      expect(
        await screen.findByText('Level 11 usually takes about 4 seconds.')
      ).toBeInTheDocument();
      // Not "up to 90 seconds": that is the limit of the usual level 10.
      act(() => jest.advanceTimersByTime(1_500));
      expect(
        screen.getByText('Still looking. This turn takes longer than usual.')
      ).toBeInTheDocument();
      expect(fetchLevels).toHaveBeenCalledTimes(2);
    });

    it('keeps the usual times in a game with other rules', async () => {
      thinking(10, 100, 'square8', 2, { ...rules, ringsPerPlayer: 18 });
      await act(async () => undefined);
      expect(screen.getByText('Level 10 usually takes about 30 seconds.')).toBeInTheDocument();
      fetchLevels.mockClear();
      thinking(10, 100, 'hex8', 2, { swapRuleEnabled: true });
      expect(fetchLevels).not.toHaveBeenCalled();
    });
  });
});
