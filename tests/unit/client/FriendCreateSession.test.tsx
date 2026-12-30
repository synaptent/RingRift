import '@testing-library/jest-dom';
import { AxiosError } from 'axios';
import LobbyPage from '../../../src/client/pages/LobbyPage';
import type { ReactNode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import FriendPage from '../../../src/client/pages/FriendPage';
import api from '../../../src/client/services/api';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'viewer' } }),
}));
jest.mock('../../../src/client/components/Layout', () => ({
  __esModule: true,
  default: ({ children }: { children: ReactNode }) => children,
}));

jest.mock('socket.io-client', () => ({
  io: () => ({
    connected: true,
    on: jest.fn(),
    off: jest.fn(),
    emit: jest.fn(),
    disconnect: jest.fn(),
    io: { on: jest.fn(), off: jest.fn() },
  }),
}));
jest.mock('../../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));

const original = api.defaults.adapter;
const token = (id: string) => 'header.' + btoa(JSON.stringify({ userId: id })) + '.first';

afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.removeItem('token');
});

it.each(['before click', 'queued', 'success', 'failure', 'same viewer'])(
  'only opens the private game for the viewer who requested it (%s)',
  async (stage) => {
    const sent: unknown[] = [];
    const change = () => localStorage.setItem('token', token('other'));
    localStorage.setItem('token', token('viewer'));
    api.defaults.adapter = async (config) => {
      sent.push([config.method, config.url, config.headers.Authorization]);
      if (stage === 'same viewer') localStorage.setItem('token', token('viewer') + '2');
      else change();
      if (stage === 'failure') throw new Error('Previous viewer error');
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { data: { game: { id: 'room' } } },
      };
    };
    const interceptor = api.interceptors.request.use((config) => {
      if (stage === 'queued') change();
      return config;
    });
    try {
      render(
        <MemoryRouter initialEntries={['/friend']}>
          <Routes>
            <Route path="/friend" element={<FriendPage />} />
            <Route path="/game/room" element={<div>Private room</div>} />
          </Routes>
        </MemoryRouter>
      );
      if (stage === 'before click') change();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Create the game' }));
      });
      expect(sent).toEqual(
        stage === 'before click' || stage === 'queued'
          ? []
          : [['post', '/games', 'Bearer ' + token('viewer')]]
      );
      if (stage === 'same viewer') expect(screen.getByText('Private room')).toBeVisible();
      else {
        expect(screen.queryByText('Private room')).toBeNull();
        expect(screen.queryByText('Previous viewer error')).toBeNull();
        expect(screen.getByText(/sign-in changed/i)).toBeVisible();
        expect(screen.getByRole('button', { name: 'Create the game' })).toBeEnabled();
      }
    } finally {
      api.interceptors.request.eject(interceptor);
    }
  }
);

it.each(['timeout', 'invalid', 'refused'])(
  'checks for an existing private room without posting twice (%s)',
  async (outcome) => {
    localStorage.setItem('token', token('viewer'));
    const posts: string[] = [];
    api.defaults.adapter = async (config) => {
      const response = { config, status: 200, statusText: 'OK', headers: {} };
      if (config.method === 'post') {
        posts.push(config.url ?? '');
        if (outcome === 'timeout') throw new AxiosError('timeout', 'ECONNABORTED', config);
        if (outcome === 'refused') throw new Error('Unsupported time control');
        return { ...response, data: { success: true, data: { game: { id: '../bad' } } } };
      }
      const games =
        config.url === '/games'
          ? [
              {
                id: 'private',
                status: 'waiting',
                boardType: 'square8',
                player1: { id: 'viewer', username: 'Host' },
                player1Id: 'viewer',
                maxPlayers: 2,
                playerCount: 1,
                allowSpectators: false,
                inviteCode: 'abcdefgh',
                createdAt: '2026-01-01T00:00:00Z',
                isRated: false,
                timeControl: { type: 'rapid', initialTime: 900, increment: 10 },
              },
            ]
          : [];
      return {
        ...response,
        data: {
          success: true,
          data: { games, pagination: { limit: 20, offset: 0, total: games.length } },
        },
      };
    };
    render(
      <MemoryRouter initialEntries={['/friend']}>
        <Routes>
          <Route path="/friend" element={<FriendPage />} />
          <Route path="/lobby" element={<LobbyPage />} />
          <Route path="/game/private" element={<p>Recovered private room</p>} />
        </Routes>
      </MemoryRouter>
    );
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create the game' }));
    });
    if (outcome === 'refused') {
      expect(screen.queryByRole('link', { name: 'Check my games' })).toBeNull();
      expect(screen.getByRole('button', { name: 'Create the game' })).toBeEnabled();
    } else {
      const link = screen.getByRole('link', { name: 'Check my games' });
      expect(link).toHaveAttribute('href', '/lobby');
      expect(screen.getByRole('button', { name: 'Create another game' })).toBeEnabled();
      await act(async () => {
        fireEvent.click(link);
      });
      fireEvent.click(await screen.findByRole('button', { name: 'Return to game' }));
      expect(await screen.findByText('Recovered private room')).toBeVisible();
    }
    expect(posts).toEqual(['/games']);
  }
);
