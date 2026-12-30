import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import api from '../../../src/client/services/api';

// A cross-tab change reaches storage before the old viewer's panel re-renders.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'first' } }),
}));

function signIn(userId: string) {
  const token = 'mock.' + btoa(JSON.stringify({ userId })) + '.test';
  localStorage.setItem('token', token);
  return token;
}

const row = {
  id: 'game1',
  boardType: 'hex8',
  status: 'completed',
  playerCount: 2,
  maxPlayers: 2,
  moveCount: 0,
  createdAt: '2026-01-01T00:00:00Z',
};

describe('signed-in replay browser', () => {
  const adapter = api.defaults.adapter;
  const sent = jest.fn();
  const mode = jest.fn();
  let previous: string | null;
  let first: string;
  const open = () =>
    render(
      <ReplayPanel
        defaultCollapsed={false}
        onStateChange={jest.fn()}
        onReplayModeChange={mode}
        onForkFromPosition={jest.fn()}
      />
    );
  const select = () => fireEvent.click(screen.getByRole('button', { name: /game1/ }));

  beforeEach(() => {
    previous = localStorage.getItem('token');
    first = signIn('first');
    sent.mockReset();
    mode.mockClear();
    api.defaults.adapter = async (config) => {
      sent(config.url, config.headers.Authorization);
      const respond = (data: object) => ({
        config,
        data: { success: true, data },
        status: 200,
        statusText: 'OK',
        headers: {},
      });
      if (config.url?.startsWith('/games/user/first?')) {
        return respond({
          games: [row],
          pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
        });
      }
      if (config.url === '/games/game1/history') {
        return respond({
          gameId: row.id,
          moves: [],
          totalMoves: 0,
          result: { reason: 'abandonment' },
        });
      }
      if (config.url === '/games/game1') {
        return respond({
          game: { ...row, moves: [], player1: { id: 'first', username: 'First', rating: 1200 } },
        });
      }
      throw new Error('Unexpected replay request');
    };
  });

  afterEach(() => {
    if (adapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = adapter;
    if (previous === null) localStorage.removeItem('token');
    else localStorage.setItem('token', previous);
  });

  it('refuses the old list before sending and retries under the original viewer', async () => {
    signIn('second');
    await act(async () => {
      open();
    });
    expect(sent).not.toHaveBeenCalled();
    signIn('first');
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    });
    expect(screen.getByText('game1')).toBeVisible();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith(
      expect.stringContaining('/games/user/first?'),
      'Bearer ' + first
    );
  });

  it('keeps both halves of a selection out of a replacement sign-in even in the queue', async () => {
    await act(async () => {
      open();
    });
    sent.mockClear();
    const index = api.interceptors.request.use((config) => {
      signIn('second');
      return config;
    });
    try {
      await act(async () => {
        select();
      });
      expect(sent).not.toHaveBeenCalled();
      expect(mode).not.toHaveBeenCalledWith(true);
    } finally {
      api.interceptors.request.eject(index);
    }
  });

  it('only opens the recording when both replies still belong to the player', async () => {
    await act(async () => {
      open();
    });
    sent.mockClear();
    sent.mockImplementationOnce(() => {}).mockImplementationOnce(() => signIn('second'));
    await act(async () => {
      select();
    });
    expect(sent).toHaveBeenCalledTimes(2);
    expect(mode).not.toHaveBeenCalledWith(true);
    signIn('first');
    sent.mockClear();
    await act(async () => {
      select();
    });
    expect(sent).toHaveBeenCalledWith('/games/game1/history', 'Bearer ' + first);
    expect(sent).toHaveBeenCalledWith('/games/game1', 'Bearer ' + first);
    expect(mode).toHaveBeenCalledWith(true);
  });
});
