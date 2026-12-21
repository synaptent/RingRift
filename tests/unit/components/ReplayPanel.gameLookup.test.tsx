import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { gameApi, type UserGamesResponse } from '../../../src/client/services/api';

let mockUserId: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  // The account can be stable across renders even if its object is not.
  useAuth: () => ({ user: mockUserId ? { id: mockUserId } : null }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

describe('completed game browser', () => {
  const list = jest.mocked(gameApi.getUserGames);
  const props = {
    onStateChange: jest.fn(),
    onReplayModeChange: jest.fn(),
    onForkFromPosition: jest.fn(),
    defaultCollapsed: false,
  };
  const panel = () => <ReplayPanel {...props} />;
  const toggle = () => fireEvent.click(screen.getByText('Game Replay'));
  function rows(...ids: string[]): UserGamesResponse {
    return {
      games: ids.map((id) => ({
        id,
        boardType: 'hex8',
        status: 'completed',
        playerCount: 2,
        maxPlayers: 2,
        moveCount: 3,
        createdAt: '2026-01-01T00:00:00Z',
      })),
      pagination: { total: ids.length, limit: 100, offset: 0, hasMore: false },
    };
  }
  function pending() {
    let resolve!: (response: UserGamesResponse) => void;
    const promise = new Promise<UserGamesResponse>((done) => {
      resolve = done;
    });
    list.mockReturnValueOnce(promise);
    return resolve;
  }
  beforeEach(() => {
    jest.clearAllMocks();
    mockUserId = 'player';
    list.mockReset().mockResolvedValue(rows('first', 'second'));
  });

  describe('completed game filters', () => {
    it('keeps hex8 separate from the large hex and both square boards', async () => {
      const response = rows('small', 'large', 'square', 'big');
      response.games[1].boardType = 'hexagonal';
      response.games[2].boardType = 'square8';
      response.games[3].boardType = 'square19';
      list.mockResolvedValueOnce(response);
      await act(async () => {
        render(panel());
      });
      const filter = screen.getByLabelText('Filter by board type');
      expect(screen.getByRole('option', { name: 'Hex 8' })).toHaveValue('hex8');
      for (const game of response.games) {
        fireEvent.change(filter, { target: { value: game.boardType } });
        expect(screen.getByText(game.id)).toBeVisible();
        for (const other of response.games.filter((g) => g.id !== game.id)) {
          expect(screen.queryByText(other.id)).toBeNull();
        }
      }
      fireEvent.change(filter, { target: { value: '' } });
      expect(screen.getByRole('button', { name: /small.*Hex 8/ })).toBeVisible();
      expect(list).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['territory', 'territory_control', 'territory', 'Territory'],
      ['last_player_standing', 'last_player_standing', 'lps', 'LPS'],
    ])(
      'matches both spellings of %s without rewriting the result',
      async (value, standard, legacy, label) => {
        const response = rows('saved', 'old', 'other');
        response.games[0].outcome = standard;
        response.games[1].resultReason = legacy;
        response.games[2].outcome = 'ring_elimination';
        list.mockResolvedValueOnce(response);
        await act(async () => {
          render(panel());
        });
        fireEvent.change(screen.getByLabelText('Filter by outcome'), { target: { value } });
        for (const id of ['saved', 'old']) {
          expect(screen.getByRole('button', { name: new RegExp(id + '.*' + label) })).toBeVisible();
        }
        expect(screen.queryByText('other')).toBeNull();
        expect(response.games[0].outcome).toBe(standard);
        expect(response.games[1].resultReason).toBe(legacy);
      }
    );

    it.each(['timeout', 'resignation', 'draw', 'abandonment'])(
      'can isolate the recorded %s outcome',
      async (outcome) => {
        const response = rows('selected', 'other');
        response.games[0].outcome = outcome;
        list.mockResolvedValueOnce(response);
        await act(async () => {
          render(panel());
        });
        fireEvent.change(screen.getByLabelText('Filter by outcome'), {
          target: { value: outcome },
        });
        expect(screen.getByText('selected')).toBeVisible();
        expect(screen.queryByText('other')).toBeNull();
      }
    );
  });

  it('resolves the sandbox sidebar import to the file component', () => {
    expect(require.resolve('../../../src/client/components/ReplayPanel')).toMatch(
      /\/ReplayPanel\.tsx$/
    );
  });
  it('displays both real list entries and accepts a selection after a delayed response', async () => {
    const finish = pending();
    const page = render(panel());
    expect(screen.getByText('Loading games...')).toBeVisible();
    page.rerender(panel());
    await act(async () => {
      finish(rows('first', 'second'));
    });
    expect(screen.queryByText('Loading games...')).toBeNull();
    expect(screen.getByText('first')).toBeVisible();
    expect(list).toHaveBeenCalledTimes(1);
    jest.mocked(gameApi.getGameHistory).mockRejectedValueOnce(new Error('History unavailable'));
    await act(async () => {
      fireEvent.click(screen.getByText('second'));
    });
    expect(gameApi.getGameHistory).toHaveBeenCalledWith('second');
    expect(gameApi.getGameDetails).toHaveBeenCalledWith('second');
  });
  it.each(['empty', 'error'])(
    'settles a single %s response and retries on explicit re-expansion',
    async (outcome) => {
      if (outcome === 'empty') list.mockResolvedValueOnce(rows());
      else list.mockRejectedValueOnce(new Error('Service unavailable'));
      const page = render(panel());
      await act(async () => {
        page.rerender(panel());
      });
      expect(
        screen.getByText(outcome === 'empty' ? /No games found/ : /Service unavailable/)
      ).toBeVisible();
      expect(list).toHaveBeenCalledTimes(1);
      toggle();
      await act(async () => {
        toggle();
      });
      expect(screen.getByText('first')).toBeVisible();
      expect(list).toHaveBeenCalledTimes(2);
    }
  );
  it('drops a closed lookup and accepts its replacement', async () => {
    const stale = pending();
    render(panel());
    toggle();
    await act(async () => {
      toggle();
    });
    await act(async () => {
      stale(rows('obsolete'));
    });
    expect(list).toHaveBeenCalledTimes(2);
    expect(screen.getByText('second')).toBeVisible();
    expect(screen.queryByText('obsolete')).toBeNull();
  });
  it('retains a nonempty list on reopen until the viewer changes', async () => {
    const page = render(panel());
    await act(async () => {
      page.rerender(panel());
    });
    toggle();
    toggle();
    expect(screen.getByText('first')).toBeVisible();
    expect(list).toHaveBeenCalledTimes(1);
    mockUserId = 'other';
    const finish = pending();
    page.rerender(panel());
    expect(screen.queryByText('first')).toBeNull();
    expect(list).toHaveBeenLastCalledWith(
      'other',
      expect.objectContaining({ status: 'completed' })
    );
    await act(async () => {
      finish(rows('new'));
    });
    expect(screen.getByText('new')).toBeVisible();
  });
  it('discards a signed-out lookup and ignores a final response after unmount', async () => {
    const old = pending();
    const page = render(panel());
    mockUserId = null;
    page.rerender(panel());
    await act(async () => {
      old(rows('old'));
    });
    expect(screen.getByText(/Log in to view/)).toBeVisible();
    expect(screen.queryByText('old')).toBeNull();
    const last = pending();
    mockUserId = 'fresh';
    page.rerender(panel());
    expect(list).toHaveBeenCalledTimes(2);
    page.unmount();
    jest.clearAllMocks();
    await act(async () => {
      last(rows('departed'));
    });
    expect(props.onStateChange).not.toHaveBeenCalled();
    expect(props.onReplayModeChange).not.toHaveBeenCalled();
  });
});
