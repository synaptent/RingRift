import '@testing-library/jest-dom';
import { act, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import JoinByInvitePage from '../../../src/client/pages/JoinByInvitePage';
import api from '../../../src/client/services/api';

// Another tab can change the credentials used by Axios before the browser
// delivers its storage event. Keep the page on the original viewer until then.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'alice' } }),
}));

const originalAdapter = api.defaults.adapter;
const waiting = {
  id: 'room',
  inviteCode: 'abcdefgh',
  boardType: 'hex8',
  status: 'waiting',
  playerCount: 1,
  players: [{ id: 'host' }],
  maxPlayers: 2,
  allowSpectators: true,
};
const alice = 'header.' + btoa(JSON.stringify({ userId: 'alice' })) + '.first';
const bob = 'header.' + btoa(JSON.stringify({ userId: 'bob' })) + '.next';
const sent: [string | undefined, unknown][] = [];

function transport(reply: (method: string | undefined) => unknown) {
  api.defaults.adapter = async (config) => {
    sent.push([config.method, config.headers.Authorization]);
    const game = reply(config.method);
    return { config, status: 200, statusText: 'OK', headers: {}, data: { data: { game } } };
  };
}

async function openInvite() {
  await act(async () => {
    render(
      <MemoryRouter initialEntries={['/join/abcdefgh']}>
        <Routes>
          <Route path="/join/:inviteCode" element={<JoinByInvitePage />} />
          <Route path="/game/:gameId" element={<div>Game board</div>} />
        </Routes>
      </MemoryRouter>
    );
  });
}

beforeEach(() => {
  sent.length = 0;
  localStorage.setItem('token', alice);
});
afterEach(() => {
  if (originalAdapter === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = originalAdapter;
  localStorage.removeItem('token');
});

it.each([bob, 'unreadable', null])(
  'stops a lookup opened with different credentials (%#)',
  async (token) => {
    if (token) localStorage.setItem('token', token);
    else localStorage.removeItem('token');
    transport(() => waiting);
    await openInvite();
    expect(sent).toEqual([]);
    expect(screen.getByText(/sign-in changed/i)).toBeVisible();
  }
);

it.each(['waiting', 'member'])(
  'discards the original %s result after an account switch',
  async (mode) => {
    transport(() => {
      localStorage.setItem('token', bob);
      return mode === 'member' ? { ...waiting, players: [{ id: 'alice' }] } : waiting;
    });
    await openInvite();
    expect(sent).toEqual([['get', 'Bearer ' + alice]]);
    expect(screen.queryByText('Game board')).toBeNull();
    expect(screen.getByText(/sign-in changed/i)).toBeVisible();
  }
);

it('refuses a queued join if credentials change just before the authorization header is set', async () => {
  transport(() => waiting);
  const interceptor = api.interceptors.request.use((config) => {
    if (config.method === 'post') localStorage.setItem('token', bob);
    return config;
  });
  try {
    await openInvite();
    expect(sent).toEqual([['get', 'Bearer ' + alice]]);
    expect(screen.queryByText('Game board')).toBeNull();
  } finally {
    api.interceptors.request.eject(interceptor);
  }
});

it.each(['accepted', 'lost'])(
  'does not follow a late %s join or recover it as another player',
  async (result) => {
    transport((method) => {
      if (method === 'post') {
        localStorage.setItem('token', bob);
        if (result === 'lost') throw new Error('Lost reply');
      }
      return waiting;
    });
    await openInvite();
    expect(sent).toEqual([
      ['get', 'Bearer ' + alice],
      ['post', 'Bearer ' + alice],
    ]);
    expect(screen.queryByText('Game board')).toBeNull();
    expect(screen.getByText(/sign-in changed/i)).toBeVisible();
  }
);

it('still joins once with a renewed token for the same account', async () => {
  const renewed = alice.replace('.first', '.renewed');
  transport(() => {
    localStorage.setItem('token', renewed);
    return waiting;
  });
  await openInvite();
  expect(sent).toEqual([
    ['get', 'Bearer ' + alice],
    ['post', 'Bearer ' + renewed],
  ]);
  expect(screen.getByText('Game board')).toBeVisible();
});

it.each(['failed preview', 'duplicate seats', 'verified seat'])(
  'handles contradictory invitation replies with %s',
  async (outcome) => {
    const methods: (string | undefined)[] = [];
    api.defaults.adapter = async (config) => {
      methods.push(config.method);
      const recovery = methods.length === 3;
      const viewer = { id: 'alice' };
      const game = recovery
        ? {
            ...waiting,
            playerCount: 2,
            players: [outcome === 'verified seat' ? { id: 'host' } : viewer, viewer],
          }
        : waiting;
      const error = config.method === 'post' || outcome === 'failed preview' ? 'stale' : null;
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { success: true, error, data: { game } },
      };
    };

    await openInvite();
    expect(methods).toEqual(outcome === 'failed preview' ? ['get'] : ['get', 'post', 'get']);
    if (outcome === 'verified seat') {
      expect(screen.getByText('Game board')).toBeVisible();
    } else {
      expect(screen.queryByText('Game board')).toBeNull();
      expect(
        screen.getByText(/could not (verify the invitation|confirm your seat)/i)
      ).toBeVisible();
    }
  }
);
