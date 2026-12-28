import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { AuthProvider, useAuth } from '../../../src/client/contexts/AuthContext';
import JoinByInvitePage from '../../../src/client/pages/JoinByInvitePage';
import api from '../../../src/client/services/api';

function Back() {
  const navigate = useNavigate();
  return <button onClick={() => navigate(-1)}>Back</button>;
}

function InviteRoutes() {
  const { user, isLoading } = useAuth();
  const { state } = useLocation();
  if (isLoading) return null;
  return (
    <Routes>
      <Route path="/" element="Home" />
      <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
      <Route path="/lobby" element={<Back />} />
      <Route path="/login" element={user ? <Navigate to={state?.from ?? '/'} /> : <Back />} />
      <Route path="/game/:gameId" element={<div>Game board</div>} />
    </Routes>
  );
}

const alice = 'header.' + btoa(JSON.stringify({ userId: 'alice' })) + '.first';
const bob = 'header.' + btoa(JSON.stringify({ userId: 'bob' })) + '.next';

it.each([
  'lookup',
  'join',
  'full',
  'logout',
  'logout during join',
  'switch back',
  'pending profile',
  'separate sign-in',
  'back from sign-in',
  'back from lobby',
])('requires a fresh seat decision after a storage event during an invite (%s)', async (stage) => {
  const original = api.defaults.adapter;
  const joins: string[] = [];
  const lookups: string[] = [];
  const joining = stage === 'join' || stage === 'logout during join';
  const logout = stage === 'logout' || stage === 'logout during join';
  const pendingProfile = ['pending profile', 'separate sign-in', 'back from sign-in'].includes(
    stage
  );
  const expected = joining ? ['alice'] : [];
  let release!: () => void;
  const inFlight = new Promise<void>((done) => {
    release = done;
  });
  const game = {
    id: 'room',
    inviteCode: 'abcdefgh',
    boardType: 'hex8',
    status: 'waiting',
    playerCount: 1,
    players: [{ id: 'host' }],
    maxPlayers: 2,
    allowSpectators: true,
  };
  localStorage.setItem('token', alice);
  api.defaults.adapter = async (config) => {
    const auth = config.headers.Authorization;
    const id = auth === 'Bearer ' + alice ? 'alice' : auth === 'Bearer ' + bob ? 'bob' : 'unknown';
    const profile = config.url === '/users/profile';
    if (profile && id === 'bob' && pendingProfile) await inFlight;
    if (!profile) {
      const posting = config.method === 'post';
      if (posting) joins.push(id);
      else lookups.push(id);
      if (id === 'alice' && posting === joining) await inFlight;
    }
    const data = profile ? { user: { id, username: id } } : { game };
    return { config, status: 200, statusText: 'OK', headers: {}, data: { data } };
  };
  try {
    await act(async () => {
      render(
        <MemoryRouter initialEntries={['/join/abcdefgh']}>
          <AuthProvider>
            <InviteRoutes />
          </AuthProvider>
        </MemoryRouter>
      );
    });
    expect(lookups).toEqual(['alice']);
    expect(joins).toEqual(expected);
    const switchViewer = (newValue: string | null) =>
      act(async () => {
        const oldValue = localStorage.getItem('token');
        if (newValue) localStorage.setItem('token', newValue);
        else localStorage.removeItem('token');
        window.dispatchEvent(new StorageEvent('storage', { key: 'token', oldValue, newValue }));
      });
    await switchViewer(logout ? null : bob);
    if (pendingProfile) {
      // A login return remounts the invitation. An outstanding profile can
      // complete that redirect without the new player entering credentials.
      expect(screen.getByRole('status')).toHaveTextContent(/once your account loads/i);
      expect(screen.queryByRole('link', { name: 'Sign in to join' })).toBeNull();
      if (stage === 'separate sign-in' || stage === 'back from sign-in') {
        fireEvent.click(screen.getByRole('link', { name: 'Sign in separately' }));
        const back = screen.getByRole('button', { name: 'Back' });
        if (stage === 'back from sign-in') fireEvent.click(back);
      }
    }
    if (stage === 'switch back') await switchViewer(alice);
    await act(async () => {
      release();
    });
    expect(joins).toEqual(expected);
    expect(screen.queryByText('Game board')).toBeNull();
    if (stage === 'separate sign-in') {
      expect(screen.getByText('Home')).toBeVisible();
      expect(lookups).toEqual(['alice']);
      return;
    }
    if (logout) {
      expect(screen.getByRole('link', { name: 'Sign in to join' })).toHaveAttribute(
        'href',
        '/login'
      );
      expect(lookups).toEqual(['alice']);
      return;
    }
    if (stage === 'switch back') {
      expect(lookups).toEqual(['alice', 'bob', 'alice']);
      expect(screen.getByText('Join this game as alice?')).toBeVisible();
      expect(screen.getByRole('link', { name: 'Go to the lobby' })).toHaveAttribute(
        'href',
        '/lobby'
      );
      return;
    }
    expect(screen.getByText('Join this game as bob?')).toBeVisible();
    expect(screen.getByText(/board, 1 of 2 seats taken/i)).toBeVisible();
    if (stage === 'back from lobby') {
      fireEvent.click(screen.getByRole('link', { name: 'Go to the lobby' }));
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Back' }));
      });
      expect(joins).toEqual([]);
      expect(screen.getByText('Join this game as bob?')).toBeVisible();
      return;
    }
    if (stage === 'full') game.playerCount = 2;
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Join this game' }));
    });
    expect(lookups).toEqual(['alice', 'bob', 'bob']);
    if (stage === 'full') {
      expect(screen.getByText(/game is full/i)).toBeVisible();
      expect(joins).toEqual([]);
      return;
    }
    expect(joins).toEqual([...expected, 'bob']);
    expect(screen.getByText('Game board')).toBeVisible();
  } finally {
    release();
    if (original === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = original;
    localStorage.removeItem('token');
  }
});
