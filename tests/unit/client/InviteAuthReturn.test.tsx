import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { BrowserRouter } from 'react-router-dom';
import App from '../../../src/client/App';
import { AuthProvider } from '../../../src/client/contexts/AuthContext';
import api from '../../../src/client/services/api';

function mockBoard({ gameId }: { gameId: string }) {
  return <div>Opened {gameId}</div>;
}

// The route loads lazily after the invite request. Give only the board
// transition extra time on busy runners, keeping the consent checks separate.
async function expectRoomOpen() {
  expect(await screen.findByText('Opened room', {}, { timeout: 5_000 })).toBeVisible();
}

jest.mock('../../../src/client/pages/BackendGameHost', () => ({
  BackendGameHost: mockBoard,
}));

const original = api.defaults.adapter;
const code = 'Old1-a_7';
const from = '/join/' + code;
const viewer = { id: 'guest', username: 'Rowan', rating: 1200 };
const token = 'header.' + btoa(JSON.stringify({ userId: viewer.id })) + '.synthetic';
const reads: string[] = [];
const joins: string[] = [];

function renderApp(seated = false) {
  api.defaults.adapter = async (config) => {
    const url = config.url ?? '';
    if (config.method === 'post' && (url === '/auth/login' || url === '/auth/register')) {
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { success: true, data: { user: viewer, accessToken: token } },
      };
    }
    const profile = url === '/users/profile';
    if (config.headers.Authorization !== 'Bearer ' + token) throw new Error('Wrong account');
    if (!profile) {
      if (config.method === 'post') joins.push(url);
      else reads.push(url);
    }
    const players = seated ? [viewer] : [{ ...viewer, id: 'host', username: 'Player' }];
    const game = {
      id: 'room',
      inviteCode: code,
      boardType: 'hex8',
      maxPlayers: 2,
      status: 'waiting',
      isRated: false,
      allowSpectators: false,
      playerCount: 1,
      players,
    };
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: { success: true, data: profile ? { user: viewer } : { game } },
    };
  };
  return render(
    <BrowserRouter>
      <AuthProvider>
        <App />
      </AuthProvider>
    </BrowserRouter>
  );
}

afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  window.history.replaceState(null, '', '/');
  localStorage.removeItem('token');
  reads.length = 0;
  joins.length = 0;
});

it.each(['login', 'register'])(
  'joins once after submitting the invitation %s form',
  async (form) => {
    window.history.replaceState(null, '', from);
    await renderRestoredApp();
    const create = await screen.findByRole('link', { name: 'Create an account' });
    if (form === 'register') fireEvent.click(create);
    const submit = await screen.findByRole('button', {
      name: form === 'register' ? 'Create account' : 'Sign in',
    });
    const fill = (label: string, value: string) =>
      fireEvent.change(screen.getByLabelText(label), { target: { value } });
    fill('Email', 'guest@example.invalid');
    fill('Password', 'Example123');
    if (form === 'register') {
      fill('Username', viewer.username);
      fill('Confirm password', 'Example123');
    }
    // Flush sign-in, the invite lookup and the lazy game route before the board wait.
    await act(async () => {
      fireEvent.click(submit);
    });
    await expectRoomOpen();
    expect(window.location.pathname).toBe('/game/room');
    expect(reads).toEqual(['/games/invite/' + code]);
    expect(joins).toEqual(['/games/invite/' + code + '/join']);
  }
);

// Flush the in-memory profile lookup and router redirect before waiting
// for the invitation. A plain render returns on the authentication spinner.
async function renderRestoredApp(seated = false) {
  await act(async () => {
    renderApp(seated);
  });
}

async function reloadWithSession(route: string, seated = false) {
  window.history.replaceState(null, '', from);
  const page = renderApp();
  const register = await screen.findByRole('link', { name: 'Create an account' });
  if (route === '/register') fireEvent.click(register);
  await waitFor(() => expect(window.location.pathname).toBe(route));
  // A guest tab ignores a different tab's sign-in until a reload.
  localStorage.setItem('token', token);
  await act(async () => {
    fireEvent(window, new StorageEvent('storage', { key: 'token', newValue: token }));
  });
  expect(reads).toEqual([]);
  expect(joins).toEqual([]);
  page.unmount();
  await renderRestoredApp(seated);
}

it.each(['/login', '/register'])(
  'asks before seating a restored account after reloading %s',
  async (route) => {
    await reloadWithSession(route);
    expect(await screen.findByText('Join this game as Rowan?')).toBeVisible();
    expect(joins).toEqual([]);
    expect(reads).toEqual(['/games/invite/' + code]);
    fireEvent.click(screen.getByRole('button', { name: 'Join this game' }));
    await expectRoomOpen();
    expect(joins).toEqual(['/games/invite/' + code + '/join']);
    expect(reads).toHaveLength(2);
  }
);

it('reopens an existing seat after login without submitting another join', async () => {
  await reloadWithSession('/login', true);
  await expectRoomOpen();
  expect(joins).toEqual([]);
  expect(reads).toEqual(['/games/invite/' + code]);
});

it('keeps a direct signed-in link to one lookup and one join', async () => {
  window.history.replaceState(null, '', from);
  localStorage.setItem('token', token);
  await renderRestoredApp();
  await expectRoomOpen();
  expect(joins).toEqual(['/games/invite/' + code + '/join']);
  expect(reads).toEqual(['/games/invite/' + code]);
});

it.each(['remembered', 'sent', 'recovery header', 'registration header'])(
  'preserves only the invitation when returning to sign in via %s',
  async (entry) => {
    window.history.replaceState(null, '', from);
    const page = renderApp();
    const register = await screen.findByRole('link', { name: 'Create an account' });
    if (entry === 'registration header') {
      fireEvent.click(register);
    } else {
      fireEvent.click(screen.getByRole('link', { name: 'Forgot your password?' }));
      const email = await screen.findByLabelText('Email');
      expect(window.location.pathname).toBe('/forgot-password');
      expect(window.location.search + window.location.hash).toBe('');
      fireEvent.change(email, { target: { value: 'guest@example.invalid' } });
      if (entry === 'sent') {
        const originalFetch = global.fetch;
        const request = jest.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
        global.fetch = request;
        try {
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: /send reset link/i }));
          });
          expect(request).toHaveBeenCalledTimes(1);
          expect(request.mock.calls[0][0]).toMatch(/\/auth\/forgot-password$/);
          expect(JSON.parse(request.mock.calls[0][1].body)).toEqual({
            email: 'guest@example.invalid',
          });
        } finally {
          global.fetch = originalFetch;
        }
      }
    }

    const root = entry.endsWith('header')
      ? within(screen.getByRole('navigation'))
      : within(screen.getByRole('main'));
    fireEvent.click(
      root.getByRole('link', { name: entry === 'sent' ? /Back to (sign in|login)/ : 'Sign in' })
    );
    await screen.findByRole('link', { name: 'Forgot your password?' });
    expect(window.location.pathname).toBe('/login');
    expect(window.location.search + window.location.hash).toBe('');
    expect(window.history.state.usr).toEqual({ from });
    expect(joins).toEqual([]);

    page.unmount();
    localStorage.setItem('token', token);
    await renderRestoredApp();
    expect(await screen.findByText('Join this game as Rowan?')).toBeVisible();
    expect(reads).toEqual(['/games/invite/' + code]);
    expect(joins).toEqual([]);
  }
);

it.each([
  ['/game/another-room', '/game/another-room'],
  ['//other.invalid/room', '/'],
  ['/reset-password?token=example', '/'],
])('copies only a local return path from recovery state (%s)', async (target, expected) => {
  window.history.replaceState(
    { usr: { from: target, email: 'guest@example.invalid', extra: 'ignored' } },
    '',
    '/forgot-password'
  );
  renderApp();
  const email = await screen.findByLabelText('Email');
  const form = email.closest('form');
  if (!form) throw new Error('Expected a recovery form');
  fireEvent.click(within(form).getByRole('link', { name: 'Sign in' }));
  await screen.findByRole('link', { name: 'Forgot your password?' });
  expect(window.history.state.usr).toEqual({ from: expected });
  expect(window.location.pathname).toBe('/login');
  expect(window.location.search + window.location.hash).toBe('');
});
