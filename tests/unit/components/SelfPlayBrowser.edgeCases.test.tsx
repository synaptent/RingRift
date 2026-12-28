import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import { SelfPlayBrowser } from '../../../src/client/components/SelfPlayBrowser';

describe('SelfPlayBrowser edge cases', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.resetAllMocks();
  });

  afterAll(() => {
    global.fetch = originalFetch;
  });

  function setupFetch(
    gameSummaryOverrides: Record<string, unknown>,
    detailOverrides: Record<string, unknown>
  ) {
    const databasesResponse = {
      success: true,
      databases: [
        {
          path: '/tmp/selfplay.db',
          name: 'selfplay.db',
          gameCount: 1,
          createdAt: '2025-12-01T10:56:51.370554Z',
        },
      ],
    };

    const baseSummary = {
      gameId: 'game-edge-1',
      boardType: 'square8',
      numPlayers: 2,
      winner: 1,
      totalMoves: 1,
      totalTurns: 1,
      createdAt: '2025-12-01T10:56:51.370554Z',
      completedAt: '2025-12-01T10:57:51.370554Z',
      source: 'selfplay',
      terminationReason: null,
      durationMs: 60000,
      ...gameSummaryOverrides,
    };

    const gamesResponse = {
      success: true,
      games: [baseSummary],
      pagination: {
        limit: 100,
        offset: 0,
        returned: 1,
      },
    };

    const gameDetailResponse = {
      success: true,
      game: {
        ...baseSummary,
        initialState: {},
        moves: [],
        players: [],
        ...detailOverrides,
      },
    };

    const fetchMock = jest.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.startsWith('/api/selfplay/databases')) {
        return { ok: true, status: 200, json: async () => databasesResponse } as Response;
      }
      if (url.startsWith('/api/selfplay/games?')) {
        return { ok: true, status: 200, json: async () => gamesResponse } as Response;
      }
      if (url.startsWith('/api/selfplay/games/game-edge-1')) {
        return { ok: true, status: 200, json: async () => gameDetailResponse } as Response;
      }
      throw new Error(`Unexpected fetch URL: ${url}`);
    });

    global.fetch = fetchMock as unknown as typeof fetch;
    return fetchMock;
  }

  it('uses explicit type="button" on the header Close button', async () => {
    setupFetch({}, {});
    render(<SelfPlayBrowser isOpen={true} onClose={jest.fn()} onSelectGame={jest.fn()} />);

    const closeBtn = await screen.findByRole('button', { name: 'Close' });
    expect(closeBtn).toHaveAttribute('type', 'button');
  });

  it('falls back cleanly instead of rendering "Invalid Date" or negative/NaN durations', async () => {
    setupFetch(
      { createdAt: 'not-a-valid-iso-date', durationMs: -5000, totalMoves: 0 },
      { createdAt: 'not-a-valid-iso-date', durationMs: -5000 }
    );
    const onSelectGame = jest.fn<void, [LoadableScenario]>();

    render(<SelfPlayBrowser isOpen={true} onClose={jest.fn()} onSelectGame={onSelectGame} />);

    const loadButton = await screen.findByRole('button', { name: 'Load' });
    expect(screen.queryByText(/Invalid Date/i)).not.toBeInTheDocument();
    expect(screen.getByText('not-a-valid-iso-date')).toBeInTheDocument();

    fireEvent.click(loadButton);

    await waitFor(() => expect(onSelectGame).toHaveBeenCalledTimes(1));
    const scenario = onSelectGame.mock.calls[0][0];
    expect(scenario.description).not.toContain('Invalid Date');
    expect(scenario.description).not.toContain('-5s');
    expect(scenario.description).toContain('unknown duration');
  });

  it('sanitizes invalid move timestamps and negative/non-finite thinkTime', async () => {
    setupFetch(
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
    const onSelectGame = jest.fn<void, [LoadableScenario]>();

    render(<SelfPlayBrowser isOpen={true} onClose={jest.fn()} onSelectGame={onSelectGame} />);
    const loadButton = await screen.findByRole('button', { name: 'Load' });
    fireEvent.click(loadButton);

    await waitFor(() => expect(onSelectGame).toHaveBeenCalledTimes(1));
    const scenario = onSelectGame.mock.calls[0][0];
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
      setupFetch({ totalMoves: 0, winner: null, completedAt: null }, { moves });
      const onSelectGame = jest.fn<void, [LoadableScenario]>();
      const onClose = jest.fn();

      render(<SelfPlayBrowser isOpen={true} onClose={onClose} onSelectGame={onSelectGame} />);
      const loadButton = await screen.findByRole('button', { name: 'Load' });
      fireEvent.click(loadButton);

      await waitFor(() => expect(onSelectGame).toHaveBeenCalledTimes(1));
      const scenario = onSelectGame.mock.calls[0][0];
      expect(scenario.selfPlayMeta?.rows).toEqual([]);
      expect(scenario.selfPlayMeta?.moves).toEqual([]);
      expect(onClose).toHaveBeenCalledTimes(1);
    }
  );
});
