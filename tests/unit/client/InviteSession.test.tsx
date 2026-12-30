import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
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
  isRated: false,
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

it.each([
  ['someone else', { player2Id: 'bob' }, false],
  ['an empty seat', { player2Id: null }, false],
  ['a display profile for an empty seat', { player2Id: null, player2: { id: 'alice' } }, false],
  ['a roster of empty profiles', { player1Id: undefined, player1: null, player2: null }, false],
  ['a player beyond capacity', { player2Id: null, player3Id: 'alice' }, false],
  ['an extra ID after my seat', { player2Id: 'alice', player3Id: 'bob' }, false],
  ['an extra profile after my seat', { player2Id: 'alice', player4: { id: 'bob' } }, false],
  ['a different profile', { player2: { id: 'bob' } }, false],
  ['a late seat', { player2Id: 'bob' }, true],
] as const)(
  'rechecks a numbered invite roster showing %s before opening the board',
  async (_, seats, recovered) => {
    transport((method) => {
      if (method === 'post') return { id: waiting.id, maxPlayers: 2, player1Id: 'host', ...seats };
      return sent.length === 3 && recovered
        ? { ...waiting, playerCount: 2, players: [{ id: 'host' }, { id: 'alice' }] }
        : waiting;
    });
    await openInvite();
    expect(sent.map(([method]) => method)).toEqual(['get', 'post', 'get']);
    if (recovered) expect(screen.getByText('Game board')).toBeVisible();
    else {
      expect(screen.queryByText('Game board')).toBeNull();
      expect(screen.getByRole('button', { name: 'Check my seat' })).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    }
  }
);

describe('invite join response', () => {
  const joined = {
    id: waiting.id,
    inviteCode: waiting.inviteCode,
    boardType: waiting.boardType,
    maxPlayers: 2,
    player1Id: 'host',
    player2Id: 'alice',
    status: 'waiting',
    isRated: false,
    allowSpectators: true,
  };
  const taken = { ...waiting, playerCount: 2, players: [{ id: 'host' }, { id: 'alice' }] };
  const methods = () => sent.map(([method]) => method);

  it.each([
    { isRated: true },
    { isRated: 'false' },
    { allowSpectators: false },
    { allowSpectators: null },
    { status: 'cancelled' },
    { status: 'abandoned' },
  ])('checks a contradictory reply once without sending a second join (%j)', async (change) => {
    transport((method) => {
      if (method === 'post') return { ...joined, ...change };
      return sent.length === 4 ? taken : waiting;
    });
    await openInvite();
    expect(methods()).toEqual(['get', 'post', 'get']);
    expect(screen.queryByText('Game board')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Check my seat' }));
    });
    expect(methods()).toEqual(['get', 'post', 'get', 'get']);
    expect(screen.getByText('Game board')).toBeVisible();
  });

  it('respects cancellation even when the new read still lists the player', async () => {
    transport((method) => {
      if (method === 'post') return { ...joined, status: 'cancelled' };
      return sent.length === 3 ? { ...taken, status: 'cancelled' } : waiting;
    });
    await openInvite();
    expect(screen.getByText('This game was cancelled.')).toBeVisible();
    expect(methods()).toEqual(['get', 'post', 'get']);
    expect(screen.queryByText('Game board')).toBeNull();
  });

  it('uses current access for a missed start after a contradictory reply', async () => {
    transport((method) => {
      if (method === 'post') return { ...joined, isRated: true };
      return sent.length === 3 ? { ...waiting, status: 'active', allowSpectators: false } : waiting;
    });
    await openInvite();
    expect(methods()).toEqual(['get', 'post', 'get']);
    expect(screen.queryByRole('button', { name: /Watch this game|Spectate/i })).toBeNull();
    expect(screen.queryByText('Game board')).toBeNull();
    expect(screen.getByText(/already in progress/i)).toBeVisible();
  });

  it.each(['waiting', 'active'])('accepts a matching %s response immediately', async (status) => {
    transport((method) => (method === 'post' ? { ...joined, status } : waiting));
    await openInvite();
    expect(methods()).toEqual(['get', 'post']);
    expect(screen.getByText('Game board')).toBeVisible();
  });
});

it.each([
  { id: waiting.id },
  { id: waiting.id, maxPlayers: 2, player1Id: 'host', player2Id: 'alice' },
  { id: waiting.id, player1Id: 'host', player2Id: 'alice' },
  {
    id: waiting.id,
    maxPlayers: 2,
    player1Id: 'host',
    player2Id: 'alice',
    player3Id: null,
    player4: null,
  },
  { id: waiting.id, maxPlayers: 2, player1: { id: 'host' }, player2: { id: 'alice' } },
  {
    id: waiting.id,
    maxPlayers: 4,
    player1Id: 'host',
    player2Id: 'alice',
    player3Id: null,
    player4Id: null,
    gameState: { aiOpponents: { count: 2 } },
  },
])('keeps a confirmed invite reply on the fast path (%#)', async (game) => {
  const preview = 'gameState' in game ? { ...waiting, maxPlayers: 4, playerCount: 3 } : waiting;
  transport((method) => (method === 'post' ? game : preview));
  await openInvite();
  expect(sent.map(([method]) => method)).toEqual(['get', 'post']);
  expect(screen.getByText('Game board')).toBeVisible();
});
