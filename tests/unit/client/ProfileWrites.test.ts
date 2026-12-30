import api, { authApi, gameApi, userApi } from '../../../src/client/services/api';

function signIn(userId: string) {
  const token = 'header.' + btoa(JSON.stringify({ userId })) + '.signature';
  localStorage.setItem('token', token);
  return token;
}

const requests = [
  {
    method: 'get',
    url: '/users/stats',
    send: () => userApi.getStats(new AbortController().signal, 'first'),
  },
  {
    method: 'get',
    url: '/games/user/first?limit=100&status=completed',
    send: () =>
      gameApi.getUserGames(
        'first',
        { limit: 100, status: 'completed', signal: new AbortController().signal },
        'first'
      ),
  },
  {
    method: 'get',
    url: '/users/profile',
    send: () => authApi.getProfile(new AbortController().signal, 'first'),
  },
  {
    method: 'put',
    url: '/users/profile',
    send: () => authApi.updateProfile({ username: 'After' }, 'first'),
  },
  { method: 'delete', url: '/users/me', send: () => authApi.deleteAccount('first') },
];

describe.each(requests)('profile $method $url request ownership', ({ method, url, send }) => {
  const adapter = api.defaults.adapter;
  let previous: string | null;
  let first: string;
  const sent = jest.fn();

  beforeEach(() => {
    previous = localStorage.getItem('token');
    first = signIn('first');
    sent.mockClear();
    // Keep real interceptors. The transport is entirely in memory.
    api.defaults.adapter = async (config) => {
      sent(config.method, config.url, config.headers.Authorization);
      const data =
        url === '/users/stats'
          ? { stats: { ratingHistory: [] } }
          : url.startsWith('/games/')
            ? { games: [] }
            : { user: { id: 'first', username: 'After' } };
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { success: true, data },
      };
    };
  });

  afterEach(() => {
    if (adapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = adapter;
    if (previous === null) localStorage.removeItem('token');
    else localStorage.setItem('token', previous);
  });

  it.each(['signed out', 'other player', 'unreadable'])(
    'refuses a stale form when %s',
    async (scenario) => {
      if (scenario === 'signed out') localStorage.removeItem('token');
      else if (scenario === 'other player') signIn('second');
      else localStorage.setItem('token', 'unknown');
      await expect(send()).rejects.toThrow();
      expect(sent).not.toHaveBeenCalled();
    }
  );

  it('cancels when the account changes in the request queue', async () => {
    const index = api.interceptors.request.use((config) => {
      signIn('second');
      return config;
    });
    try {
      await expect(send()).rejects.toThrow();
      expect(sent).not.toHaveBeenCalled();
    } finally {
      api.interceptors.request.eject(index);
    }
  });

  if (method === 'get') {
    it('discards the answer when the account changes during a profile check', async () => {
      sent.mockImplementationOnce(() => signIn('second'));
      await expect(send()).rejects.toThrow();
      expect(sent).toHaveBeenCalledWith(method, url, 'Bearer ' + first);
    });
  }

  if (method === 'get' && url === '/users/profile') {
    it('rejects a successful reply naming another player', async () => {
      const index = api.interceptors.response.use((response) => {
        response.data.data.user.id = 'second';
        return response;
      });
      try {
        await expect(send()).rejects.toThrow(/could not load your profile/i);
        expect(sent).toHaveBeenCalledTimes(1);
      } finally {
        api.interceptors.response.eject(index);
      }
    });
  }

  if (method === 'put') {
    it('discards an edit response if the player changed during the save', async () => {
      sent.mockImplementationOnce(() => signIn('second'));
      await expect(send()).rejects.toThrow(/sign-in changed/);
      expect(sent).toHaveBeenCalledTimes(1);
      expect(sent).toHaveBeenCalledWith(method, url, 'Bearer ' + first);
    });
  }

  it('sends once as the player who opened the form', async () => {
    await send();
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent).toHaveBeenCalledWith(method, url, 'Bearer ' + first);
  });
});
