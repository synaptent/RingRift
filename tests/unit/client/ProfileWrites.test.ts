import api, { authApi } from '../../../src/client/services/api';

function signIn(userId: string) {
  const token = 'header.' + btoa(JSON.stringify({ userId })) + '.signature';
  localStorage.setItem('token', token);
  return token;
}

const writes = [
  {
    method: 'put',
    url: '/users/profile',
    send: () => authApi.updateProfile({ username: 'After' }, 'first'),
  },
  { method: 'delete', url: '/users/me', send: () => authApi.deleteAccount('first') },
];

describe.each(writes)('profile $method request ownership', ({ method, url, send }) => {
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
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { success: true, data: { user: { id: 'first', username: 'After' } } },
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
