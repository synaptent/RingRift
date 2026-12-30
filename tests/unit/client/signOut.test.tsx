import axios, { type AxiosResponse, type InternalAxiosRequestConfig } from 'axios';
import { act, renderHook } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../../src/client/contexts/AuthContext';
import api, { authApi, refreshAccessToken } from '../../../src/client/services/api';
import { bindSocketSession } from '../../../src/client/services/socketSession';

type Config = InternalAxiosRequestConfig;
const reply = (config: Config, data: unknown): AxiosResponse => ({
  config,
  status: 200,
  statusText: 'OK',
  headers: {},
  data: { success: true, data },
});
const refuse = (config: Config) =>
  Object.assign(new Error('Unauthorized'), { config, response: { status: 401 } });
let issued = 0;
const accessToken = (userId: string) =>
  `header.${btoa(JSON.stringify({ userId, issued: ++issued }))}.signature`;
const accountOf = (token: string) =>
  (JSON.parse(atob(token.split('.')[1])) as { userId: string }).userId;
const settle = () => act(async () => void (await new Promise((resolve) => setTimeout(resolve, 0))));

describe('signing out', () => {
  const globalAdapter = axios.defaults.adapter;
  const apiAdapter = api.defaults.adapter;
  // The browser's httpOnly refresh cookie. Any reply can change it, even one
  // whose result the page no longer wants.
  let cookie: string | null;
  // Sessions that the server still accepts, by cookie.
  let sessions: Map<string, string>;
  let expired: Set<string>;
  let served: string[];
  let calls: string[];
  // Replies held back until the test lets them through.
  let held: Map<string, Promise<void>>;
  let offline: boolean;
  // The server renews the session, but its reply never arrives.
  let loseRenewal: boolean;

  function hold(path: string) {
    let release = () => {};
    held.set(path, new Promise((resolve) => (release = resolve)));
    return () => {
      held.delete(path);
      release();
    };
  }

  function open(userId: string) {
    const id = `${userId}-${++issued}`;
    sessions.set(id, userId);
    return id;
  }

  async function auth(path: string, config: Config) {
    calls.push(path);
    const sent = cookie;
    if (offline) throw Object.assign(new Error('Network Error'), { config });
    if (path === '/auth/logout') {
      if (sent) sessions.delete(sent);
      await held.get(path);
      cookie = null;
      return reply(config, {});
    }
    const user =
      path === '/auth/login'
        ? (JSON.parse(config.data as string) as { email: string }).email
        : sessions.get(sent ?? '');
    if (!user) throw refuse(config);
    if (path === '/auth/refresh') sessions.delete(sent ?? '');
    const next = open(user);
    await held.get(path);
    if (loseRenewal && path === '/auth/refresh') {
      throw Object.assign(new Error('Network Error'), { config });
    }
    cookie = next;
    return reply(config, { user: { id: user }, accessToken: accessToken(user) });
  }

  beforeEach(() => {
    localStorage.clear();
    cookie = null;
    sessions = new Map();
    expired = new Set();
    served = [];
    calls = [];
    held = new Map();
    offline = false;
    loseRenewal = false;
    axios.defaults.adapter = (config) =>
      auth(String(config.url).replace(/^.*\/api(?=\/auth)/, ''), config);
    api.defaults.adapter = async (config) => {
      if (config.url?.startsWith('/auth')) return auth(config.url, config);
      const token = String(config.headers.Authorization ?? '').replace('Bearer ', '');
      if (!token || expired.has(token)) throw refuse(config);
      await held.get('profile:' + accountOf(token));
      served.push(accountOf(token));
      const id = accountOf(token);
      return reply(config, { user: { id, username: id } });
    };
  });

  afterEach(() => {
    if (globalAdapter === undefined) delete axios.defaults.adapter;
    else axios.defaults.adapter = globalAdapter;
    if (apiAdapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = apiAdapter;
  });

  const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks');
  const setLocks = (locks: unknown) =>
    Object.defineProperty(navigator, 'locks', { configurable: true, value: locks });
  function restoreLocks() {
    if (originalLocks) Object.defineProperty(navigator, 'locks', originalLocks);
    else Reflect.deleteProperty(navigator, 'locks');
  }

  const openTab = () => renderHook(() => useAuth(), { wrapper: AuthProvider }).result;
  const signIn = async (tab: ReturnType<typeof openTab>, name: string) =>
    act(() => tab.current.login(name, 'password'));
  const expireToken = () => expired.add(localStorage.getItem('token') ?? '');

  it('ends the session on the server and forgets the cookie', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    act(() => tab.current.logout());
    expect(tab.current.user).toBeNull();
    await settle();
    expect(cookie).toBeNull();
    expect(sessions.size).toBe(0);
  });

  it('works after the access token has expired', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    expireToken();
    act(() => tab.current.logout());
    await settle();
    expect(calls).toEqual(['/auth/login', '/auth/logout']);
    expect(sessions.size).toBe(0);
  });

  it('signs the page out at once when the server cannot be reached, and it stays signed out', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    offline = true;
    act(() => tab.current.logout());
    expect(tab.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
    await settle();

    // Back online, the old cookie is still there. Nothing may use it.
    offline = false;
    expect(cookie).not.toBeNull();
    await expect(api.get('/games')).rejects.toThrow();
    await expect(refreshAccessToken()).resolves.toBeNull();
    expect(calls).not.toContain('/auth/refresh');
    expect(localStorage.getItem('token')).toBeNull();
    expect(served).toEqual([]);

    await signIn(tab, 'ben');
    expect(tab.current.user?.id).toBe('ben');
  });

  it('ends a session whose refresh is still under way', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    const release = hold('/auth/refresh');
    const refresh = refreshAccessToken();
    act(() => tab.current.logout());
    expect(tab.current.user).toBeNull();
    await settle();
    expect(calls).not.toContain('/auth/logout');

    release();
    await expect(refresh).resolves.toBeNull();
    await settle();
    expect(calls).toEqual(['/auth/login', '/auth/refresh', '/auth/logout']);
    expect(cookie).toBeNull();
    expect(sessions.size).toBe(0);
    expect(localStorage.getItem('token')).toBeNull();
  });

  it('a late sign-out reply does not end the next sign-in', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    const release = hold('/auth/logout');
    act(() => tab.current.logout());
    let next: Promise<void> | undefined;
    act(() => void (next = tab.current.login('ben', 'password')));
    await settle();
    release();
    await act(async () => next);

    expect(tab.current.user?.id).toBe('ben');
    expect([...sessions.values()]).toEqual(['ben']);
    expect(sessions.get(cookie ?? '')).toBe('ben');
    // The new session also survives its first renewal.
    expireToken();
    await act(async () => void (await api.get('/users/profile')));
    expect(served).toEqual(['ben']);
  });

  it('never goes on as the account whose sign-in arrived too late', async () => {
    const tab = openTab();
    await signIn(tab, 'ben');
    cookie = open('ann');
    expireToken();
    await act(async () => expect(api.get('/users/profile')).rejects.toThrow());
    expect(served).toEqual([]);
    expect(localStorage.getItem('token')).toBeNull();
    expect(tab.current.user).toBeNull();
  });

  it('still renews an expired sign-in for the same account', async () => {
    const tab = openTab();
    await signIn(tab, 'ann');
    expireToken();
    await act(async () => void (await api.get('/users/profile')));
    expect(served).toEqual(['ann']);
    expect(tab.current.user?.id).toBe('ann');
  });

  describe('with two tabs that share one cookie', () => {
    let alarms: number;
    let spent: Set<string>;
    let request: (
      name: string,
      options: { signal: AbortSignal },
      work: () => Promise<unknown>
    ) => Promise<unknown>;

    beforeEach(() => {
      // One queue for the whole browser, first come first served.
      let last: Promise<unknown> = Promise.resolve();
      request = (_name, { signal }, work) =>
        new Promise((resolve, reject) => {
          let waiting = true;
          signal.addEventListener('abort', () => {
            if (!waiting) return;
            waiting = false;
            reject(new DOMException('Gave up waiting', 'AbortError'));
          });
          last = last.then(async () => {
            if (!waiting) return;
            waiting = false;
            await work().then(resolve, reject);
          });
        });
      setLocks({ request });
      alarms = 0;
      spent = new Set();
    });

    afterEach(() => {
      jest.useRealTimers();
      restoreLocks();
    });

    // A second copy of the page's code, on the same storage and the same server.
    function openSecondTab() {
      let tab!: typeof import('../../../src/client/services/api');
      let transport!: typeof axios;
      jest.isolateModules(() => {
        transport = require('axios').default ?? require('axios');
        tab = require('../../../src/client/services/api');
      });
      // As the server does: a cookie used twice counts as stolen.
      const strict = async (path: string, config: Config) => {
        const sent = cookie ?? '';
        if (path === '/auth/refresh' && spent.has(sent)) {
          calls.push(path);
          alarms += 1;
          sessions.clear();
          throw refuse(config);
        }
        if (path !== '/auth/login') spent.add(sent);
        return auth(path, config);
      };
      const adapter = (config: Config) =>
        strict(String(config.url).replace(/^.*\/api(?=\/auth)/, ''), config);
      axios.defaults.adapter = adapter;
      transport.defaults.adapter = adapter;
      return tab;
    }

    it('renews once when both tabs need it at the same moment', async () => {
      const first = openTab();
      await signIn(first, 'ann');
      const second = openSecondTab();
      const release = hold('/auth/refresh');
      const renewals = Promise.all([refreshAccessToken(), second.refreshAccessToken()]);
      await settle();
      release();
      const [one, two] = await renewals;
      expect(one).toBe(localStorage.getItem('token'));
      expect(two).toBe(one);
      expect(calls).toEqual(['/auth/login', '/auth/refresh']);
      expect(alarms).toBe(0);
    });

    // The server may have used up the cookie. Sent again, it would look stolen.
    describe('when a renewal gets no answer', () => {
      function openGame() {
        const on = new Map<string, (error: Error) => void>();
        const socket = {
          auth: { token: localStorage.getItem('token') },
          connect: jest.fn(),
          io: { on: jest.fn() },
          on: (name: string, listener: (error: Error) => void) => on.set(name, listener),
        };
        const fail = jest.fn();
        bindSocketSession(socket as never, fail);
        on.get('connect_error')?.(new Error('Authentication error'));
        return fail;
      }

      it.each([
        ['a page request', () => void api.get('/users/profile').catch(() => undefined)],
        ['a game request', () => void api.get('/games').catch(() => undefined)],
        ['a live game', () => void openGame()],
      ])('for %s, no tab sends the cookie again', async (_name, start) => {
        const first = openTab();
        await signIn(first, 'ann');
        const second = openSecondTab();
        expireToken();
        loseRenewal = true;
        const release = hold('/auth/refresh');
        start();
        await settle();
        const waiting = second.refreshAccessToken();
        release();
        await settle();
        loseRenewal = false;

        await expect(waiting).resolves.toBeNull();
        expect(first.current.user).toBeNull();
        expect(localStorage.getItem('token')).toBeNull();
        await expect(api.get('/users/profile')).rejects.toThrow();
        openGame();
        await settle();
        expect(calls).toEqual(['/auth/login', '/auth/refresh']);
        expect(alarms).toBe(0);

        await signIn(first, 'ann');
        expect(first.current.user?.id).toBe('ann');
      });

      it('gives its request the refusal that it was sent for', async () => {
        const tab = openTab();
        await signIn(tab, 'ann');
        openSecondTab();
        expireToken();
        loseRenewal = true;
        const requests = ['/games', '/users/profile'].map((path) => api.get(path));
        const results = act(() => Promise.allSettled(requests));
        for (const result of await results) {
          expect(result).toMatchObject({ reason: { response: { status: 401 } } });
        }
        expect(calls).toEqual(['/auth/login', '/auth/refresh']);
      });
    });

    it('sends no renewal once another tab has begun to sign out', async () => {
      const first = openTab();
      await signIn(first, 'ann');
      const second = openSecondTab();
      const release = hold('/auth/logout');
      const signOut = authApi.logout();
      const renewal = second.refreshAccessToken();
      localStorage.removeItem('token');
      await settle();
      release();
      await signOut;
      await expect(renewal).resolves.toBeNull();
      expect(calls).toEqual(['/auth/login', '/auth/logout']);
      expect(alarms).toBe(0);
      expect(cookie).toBeNull();
    });

    it('ends the session that another tab is just renewing', async () => {
      const first = openTab();
      await signIn(first, 'ann');
      const second = openSecondTab();
      const release = hold('/auth/refresh');
      const renewal = second.refreshAccessToken();
      await settle();
      act(() => first.current.logout());
      await settle();
      expect(first.current.user).toBeNull();
      release();
      await expect(renewal).resolves.toBeNull();
      await settle();
      expect(calls).toEqual(['/auth/login', '/auth/refresh', '/auth/logout']);
      expect(sessions.size).toBe(0);
      expect(cookie).toBeNull();
      expect(alarms).toBe(0);
    });

    it('a late sign-out reply does not end a sign-in made in the other tab', async () => {
      const first = openTab();
      await signIn(first, 'ann');
      const second = openSecondTab();
      if (!api.defaults.adapter) throw new Error('Missing test transport');
      second.default.defaults.adapter = api.defaults.adapter;
      const release = hold('/auth/logout');
      act(() => first.current.logout());
      const next = second.authApi.login('ben', 'password');
      await settle();
      release();
      await next;
      expect(sessions.get(cookie ?? '')).toBe('ben');
    });

    describe('when a frozen tab never gives up its turn', () => {
      const freezeAnotherTab = () => {
        jest.useFakeTimers();
        void request('ringrift-session', new AbortController(), () => new Promise(() => {}));
      };

      it('signs out, and in again, within a few seconds', async () => {
        const tab = openTab();
        await signIn(tab, 'ann');
        freezeAnotherTab();
        act(() => tab.current.logout());
        expect(tab.current.user).toBeNull();
        await act(() => jest.advanceTimersByTimeAsync(4_100));
        expect(calls).toEqual(['/auth/login', '/auth/logout']);
        expect(sessions.size).toBe(0);

        const next = authApi.login('ben', 'password');
        await act(() => jest.advanceTimersByTimeAsync(4_100));
        await next;
        expect(sessions.get(cookie ?? '')).toBe('ben');
      });

      it('a sign-out does not wait for a renewal that has not been sent', async () => {
        const tab = openTab();
        await signIn(tab, 'ann');
        freezeAnotherTab();
        const renewal = refreshAccessToken();
        act(() => tab.current.logout());
        await act(() => jest.advanceTimersByTimeAsync(4_100));
        expect(calls).toEqual(['/auth/login', '/auth/logout']);
        await act(() => jest.advanceTimersByTimeAsync(20_000));
        await expect(renewal).resolves.toBeNull();
        expect(calls).toEqual(['/auth/login', '/auth/logout']);
        expect(sessions.size).toBe(0);
      });

      it('still renews the sign-in', async () => {
        const tab = openTab();
        await signIn(tab, 'ann');
        freezeAnotherTab();
        const renewal = refreshAccessToken();
        await act(() => jest.advanceTimersByTimeAsync(15_100));
        await expect(renewal).resolves.toBe(localStorage.getItem('token'));
        expect(calls).toEqual(['/auth/login', '/auth/refresh']);
      });
    });
  });

  describe.each([
    ['lacks the Web Locks API', undefined],
    [
      'blocks the Web Locks API',
      { request: () => Promise.reject(new DOMException('Denied', 'SecurityError')) },
    ],
  ])('in a browser that %s', (_name, locks) => {
    beforeEach(() => setLocks(locks));
    afterEach(restoreLocks);

    it('signs in, renews, signs out and signs in again', async () => {
      const tab = openTab();
      await signIn(tab, 'ann');
      const renewed = await refreshAccessToken();
      expect(renewed).not.toBeNull();
      expect(localStorage.getItem('token')).toBe(renewed);
      act(() => tab.current.logout());
      await settle();
      expect(calls).toEqual(['/auth/login', '/auth/refresh', '/auth/logout']);
      expect(sessions.size).toBe(0);
      expect(cookie).toBeNull();
      await signIn(tab, 'ben');
      expect(sessions.get(cookie ?? '')).toBe('ben');
    });

    it('ends a session whose refresh is still under way', async () => {
      const tab = openTab();
      await signIn(tab, 'ann');
      const release = hold('/auth/refresh');
      const renewal = refreshAccessToken();
      await settle();
      act(() => tab.current.logout());
      await settle();
      release();
      await expect(renewal).resolves.toBeNull();
      await settle();
      expect(calls).toEqual(['/auth/login', '/auth/refresh', '/auth/logout']);
      expect(sessions.size).toBe(0);
    });
  });

  describe('from another tab', () => {
    // The browser tells every other tab about the change, not the one that made it.
    const elsewhere = (token: string | null) => {
      if (token) localStorage.setItem('token', token);
      else localStorage.removeItem('token');
      act(
        () =>
          void window.dispatchEvent(new StorageEvent('storage', { key: 'token', newValue: token }))
      );
    };

    it.each(['logout', 'replacement'])(
      'retires a late profile after a second tab change to %s',
      async (event) => {
        const tab = openTab();
        await signIn(tab, 'ann');
        const release = hold('profile:ben');
        elsewhere(accessToken('ben'));
        await settle();
        expect(tab.current.user).toBeNull();
        elsewhere(event === 'logout' ? null : accessToken('charlie'));
        await settle();
        release();
        await settle();
        expect(served).toEqual(event === 'logout' ? ['ben'] : ['charlie', 'ben']);
        expect(tab.current.user?.id).toBe(event === 'logout' ? undefined : 'charlie');
      }
    );

    it('signs this tab out and does not bring the account back', async () => {
      const tab = openTab();
      await signIn(tab, 'ann');
      elsewhere(null);
      expect(tab.current.user).toBeNull();
      await expect(api.get('/games')).rejects.toThrow();
      expect(calls).toEqual(['/auth/login']);
      expect(localStorage.getItem('token')).toBeNull();
    });

    it('shows the account that signed in instead', async () => {
      const tab = openTab();
      await signIn(tab, 'ann');
      elsewhere(accessToken('ben'));
      expect(tab.current.user).toBeNull();
      await settle();
      expect(tab.current.user?.id).toBe('ben');
      expect(calls).toEqual(['/auth/login']);
    });

    it('changes nothing when the other tab only renewed the sign-in', async () => {
      const tab = openTab();
      await signIn(tab, 'ann');
      elsewhere(accessToken('ann'));
      act(() => void window.dispatchEvent(new StorageEvent('storage', { key: 'theme' })));
      expect(tab.current.user?.id).toBe('ann');
      expect(served).toEqual([]);
    });
  });
});
