/** @jest-environment jsdom */
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { AILevelAvailability } from '../../../src/client/components/AILevelAvailability';
import { describeLevel, matchingTier } from '../../../src/client/utils/aiLevels';
import { DIFFICULTY_DESCRIPTORS } from '../../../src/client/utils/difficultyUx';

test('generic level copy does not promise a particular engine or a proven ranking across boards', () => {
  expect(DIFFICULTY_DESCRIPTORS.map((d) => d.id)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  for (const descriptor of DIFFICULTY_DESCRIPTORS) {
    expect(Object.values(descriptor).join(' ')).not.toMatch(
      /strongest|canonical D\d+ .*profile|heuristic-only|rarely blunders|maximum-strength|canonical ladder tier/i
    );
  }
});

const original = global.fetch;
afterEach(() => {
  global.fetch = original;
  jest.useRealTimers();
});

const levels = (['hex8', 'square8', 'hexagonal', 'square19'] as const).flatMap((board_type) =>
  [2, 3, 4].flatMap((num_players) =>
    Array.from({ length: 10 }, (_, i) => ({
      board_type,
      num_players,
      difficulty: i + 1,
      availability: i === 7 ? 'unverified' : i >= 8 ? 'missing_checkpoint' : 'available',
      ai_type: 'mcts',
      use_neural_net: i >= 7,
      think_time_ms: 9600,
    }))
  )
);
const inventory = { tiers: levels };
const response = { ok: true, json: async () => inventory };

test('only unique exact assignments are shown for each of 120 selections', () => {
  for (const tier of levels) {
    const { board_type, num_players, difficulty } = tier;
    expect(matchingTier(inventory, board_type, num_players, difficulty)).toBe(tier);
    expect(
      describeLevel(
        matchingTier({ tiers: [null, ...levels, { ...tier }] }, board_type, num_players, difficulty)
      ).status
    ).toBe('Unknown');
  }
});

test('checks inventory on demand, never starts a search and limits calibration to four levels', async () => {
  global.fetch = jest.fn().mockResolvedValue(response);
  const { rerender } = render(<AILevelAvailability board="square8" players={2} />);
  expect(global.fetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Check AI levels'));
  const table = await screen.findByRole('table');
  expect(global.fetch).toHaveBeenCalledTimes(1);
  expect(global.fetch).toHaveBeenCalledWith(
    expect.stringMatching(/health\?boardType=square8&numPlayers=2$/),
    expect.objectContaining({ cache: 'no-store' })
  );
  expect(within(table).getAllByRole('rowheader')).toHaveLength(10);
  expect(screen.getAllByText('Available')).toHaveLength(7);
  expect(screen.getAllByText('MCTS + network')).toHaveLength(3);
  expect(screen.getAllByText('9.6 s')).toHaveLength(10);
  expect(screen.getAllByText('Model missing')).toHaveLength(2);
  expect(screen.getByText('Check at start')).toBeTruthy();
  rerender(<AILevelAvailability board="square8" players={2} calibration />);
  expect(
    within(table)
      .getAllByRole('rowheader')
      .map((el) => el.textContent)
  ).toEqual(['D2', 'D4', 'D6', 'D8']);
});

test('ignores an old board reply, allows retry after timeout and aborts when collapsed', async () => {
  jest.useFakeTimers();
  let finish!: (r: typeof response) => void;
  const pending = new Promise<typeof response>((resolve) => {
    finish = resolve;
  });
  const fetchStatus = jest
    .fn()
    .mockReturnValueOnce(pending)
    .mockImplementation(() => new Promise(() => {}));
  global.fetch = fetchStatus;
  const { rerender } = render(<AILevelAvailability board="hex8" players={2} />);
  fireEvent.click(screen.getByText('Check AI levels'));
  rerender(<AILevelAvailability board="square8" players={3} />);
  expect(fetchStatus.mock.calls[0][1].signal.aborted).toBe(true);
  await act(async () => {
    finish(response);
  });
  expect(screen.queryByRole('table')).toBeNull();
  act(() => {
    jest.advanceTimersByTime(12000);
  });
  expect(fetchStatus.mock.calls[1][1].signal.aborted).toBe(true);
  expect(screen.getByText(/Could not check/)).toBeTruthy();
  fireEvent.click(screen.getByText('Refresh levels'));
  fireEvent.click(screen.getByText('Hide AI levels'));
  expect(fetchStatus.mock.calls[2][1].signal.aborted).toBe(true);
});
