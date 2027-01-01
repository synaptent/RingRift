import { screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { openRecording } from './SelfPlayBrowser.testutil';

describe('SelfPlayBrowser edge cases', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.resetAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('uses explicit type="button" on the header Close button', async () => {
    await openRecording();
    const closeBtn = screen.getByRole('button', { name: 'Close' });
    expect(closeBtn).toHaveAttribute('type', 'button');
  });

  it('falls back cleanly instead of rendering "Invalid Date" or negative/NaN durations', async () => {
    const { load } = await openRecording(
      { createdAt: 'not-a-valid-iso-date', durationMs: -5000, totalMoves: 0 },
      { createdAt: 'not-a-valid-iso-date', durationMs: -5000 }
    );
    expect(screen.queryByText(/Invalid Date/i)).not.toBeInTheDocument();
    expect(screen.getByText('not-a-valid-iso-date')).toBeInTheDocument();

    const scenario = await load();
    expect(scenario.description).not.toContain('Invalid Date');
    expect(scenario.description).not.toContain('-5s');
    expect(scenario.description).toContain('unknown duration');
  });

  it('sanitizes invalid move timestamps and negative/non-finite thinkTime', async () => {
    const { load } = await openRecording(
      {},
      {
        durationMs: Number.NaN,
        moves: [
          {
            moveNumber: 1,
            turnNumber: 1,
            player: 1,
            phase: 'ring_placement',
            moveType: 'place_ring',
            move: {
              id: 'm1',
              type: 'place_ring',
              player: 1,
              to: { x: 0, y: 0 },
              timestamp: 'definitely-not-a-timestamp',
              thinkTime: -42,
              moveNumber: 1,
            },
            thinkTimeMs: Number.NaN,
            engineEval: null,
          },
        ],
      }
    );
    const scenario = await load();
    expect(scenario.description).toContain('unknown duration');
    expect(scenario.description).not.toContain('NaN');

    const normalizedMove = scenario.selfPlayMeta?.moves?.[0];
    expect(normalizedMove).toBeDefined();
    expect(normalizedMove?.timestamp instanceof Date).toBe(true);
    expect(Number.isNaN((normalizedMove?.timestamp as Date).getTime())).toBe(false);
    expect(normalizedMove?.thinkTime).toBe(0);
  });

  it.each([undefined, null])(
    'allows a zero-action recording when detail.moves is %s',
    async (moves) => {
      const { load, close } = await openRecording(
        { totalMoves: 0, winner: null, completedAt: null },
        { moves }
      );
      const scenario = await load();
      expect(scenario.selfPlayMeta?.rows).toEqual([]);
      expect(scenario.selfPlayMeta?.moves).toEqual([]);
      expect(close).toHaveBeenCalledTimes(1);
    }
  );
});
