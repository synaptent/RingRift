import '@testing-library/jest-dom';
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
