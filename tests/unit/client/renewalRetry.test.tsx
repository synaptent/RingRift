import axios, { AxiosError, type AxiosResponse, type InternalAxiosRequestConfig } from 'axios';
import { act, renderHook } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../../src/client/contexts/AuthContext';
import api, { authApi, refreshAccessToken } from '../../../src/client/services/api';
import {
  bindSocketSession,
  ServerUnreachableError,
} from '../../../src/client/services/socketSession';
import { extractErrorMessage } from '../../../src/client/utils/errorReporting';

type Config = InternalAxiosRequestConfig;
type Fault = (config: Config) => Error;
let issued = 0;
const accessToken = (userId: string) =>
  `header.${btoa(JSON.stringify({ userId, issued: ++issued }))}.signature`;
const accountOf = (token: string) =>
  (JSON.parse(atob(token.split('.')[1])) as { userId: string }).userId;

const answer = (config: Config, status: number, data: unknown): AxiosResponse => ({
  config,
  status,
  statusText: '',
  headers: {},
  data,
});
const failure = (config: Config, status: number, data: unknown) =>
  new AxiosError(`status ${status}`, undefined, config, {}, answer(config, status, data));
const refused =
  (status: number, code = 'REFUSED'): Fault =>
  (config) =>
    failure(config, status, { success: false, error: { code, message: 'From the server' } });
const proxyPage =
  (status: number): Fault =>
  (config) =>
    failure(config, status, '<html>Bad gateway</html>');
const dropped: Fault = (config) => new AxiosError('Network Error', 'ERR_NETWORK', config, {});
const timedOut: Fault = (config) =>
  new AxiosError('timeout of 10000ms exceeded', 'ECONNABORTED', config, {});

describe('a renewal that fails', () => {
  const globalAdapter = axios.defaults.adapter;
  const apiAdapter = api.defaults.adapter;
  const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks');
  let cookie: string | null;
  // Cookies that the server still accepts, and those already used once.
  let sessions: Map<string, string>;
  let spent: Set<string>;
  let alarms: number;
  let expired: Set<string>;
  let fault: Fault | null;
  // The server renews the session, but its reply is lost.
  let loseReply: boolean;
  let renewals: number[];
  let start: number;

  function open(userId: string) {
    const id = `${userId}-${++issued}`;
    sessions.set(id, userId);
    return id;
  }

  async function auth(path: string, config: Config) {
    if (path === '/auth/login') {
      const { email } = JSON.parse(config.data as string) as { email: string };
      sessions.clear();
      cookie = open(email);
      return answer(config, 200, {
        success: true,
        data: { user: { id: email }, accessToken: accessToken(email) },
      });
    }
    if (path === '/auth/refresh') renewals.push(Date.now() - start);
    if (fault && !loseReply) throw fault(config);
    const sent = cookie ?? '';
    if (path === '/auth/logout') {
      sessions.delete(sent);
      cookie = null;
      return answer(config, 200, {});
    }
    if (spent.has(sent)) {
      alarms += 1;
      sessions.clear();
    }
    const user = sessions.get(sent);
    if (!user) throw refused(401)(config);
    spent.add(sent);
    sessions.delete(sent);
    const next = open(user);
    if (fault) throw fault(config);
    cookie = next;
    return answer(config, 200, { data: { accessToken: accessToken(user) } });
  }

  const globalTransport = (config: Config) =>
    auth(String(config.url).replace(/^.*\/api(?=\/auth)/, ''), config);

  beforeEach(() => {
    localStorage.clear();
    cookie = null;
    sessions = new Map();
    spent = new Set();
    expired = new Set();
    alarms = 0;
    fault = null;
    loseReply = false;
    renewals = [];
    jest.spyOn(console, 'error').mockImplementation(() => {});
    jest.useFakeTimers();
    axios.defaults.adapter = globalTransport;
    api.defaults.adapter = async (config) => {
      if (config.url?.startsWith('/auth')) return auth(config.url, config);
      const token = String(config.headers.Authorization ?? '').replace('Bearer ', '');
      if (!token || expired.has(token)) throw refused(401)(config);
      const id = accountOf(token);
      return answer(config, 200, { success: true, data: { user: { id, username: id } } });
    };
    // Grants the lock in order, as the browser does. jsdom has none.
    let last: Promise<unknown> = Promise.resolve();
    Object.defineProperty(navigator, 'locks', {
      configurable: true,
      value: {
        request: (_name: string, _options: unknown, work: () => Promise<unknown>) => {
          const turn = last.then(work);
          last = turn.catch(() => undefined);
          return turn;
        },
      },
    });
  });

  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
    if (globalAdapter === undefined) delete axios.defaults.adapter;
    else axios.defaults.adapter = globalAdapter;
    if (apiAdapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = apiAdapter;
    if (originalLocks) Object.defineProperty(navigator, 'locks', originalLocks);
    else Reflect.deleteProperty(navigator, 'locks');
  });

  const pass = (ms: number) => act(() => jest.advanceTimersByTimeAsync(ms));

  async function signedIn() {
    const tab = renderHook(() => useAuth(), { wrapper: AuthProvider }).result;
    await act(() => tab.current.login('ann', 'password'));
    expired.add(localStorage.getItem('token') ?? '');
    start = Date.now();
    return tab;
  }

  // Record how a request ends, and when.
  function follow(request: Promise<unknown>) {
    const seen: { value?: unknown; error?: unknown; after?: number } = {};
    request.then(
      (value) => Object.assign(seen, { value, after: Date.now() - start }),
      (error: unknown) => Object.assign(seen, { error, after: Date.now() - start })
    );
    return seen;
  }

  const openTabs = (count: number) =>
    Array.from({ length: count }, () => {
      let tab!: typeof import('../../../src/client/services/api');
      jest.isolateModules(() => {
        const transport = require('axios').default ?? require('axios');
        tab = require('../../../src/client/services/api');
        transport.defaults.adapter = globalTransport;
      });
      return tab;
    });

  describe.each([
    ['500', refused(500, 'INTERNAL_ERROR')],
    ['503', refused(503, 'DATABASE_UNAVAILABLE')],
    ['429', refused(429, 'RATE_LIMIT_EXCEEDED')],
  ])('because the server answers %s', (_name, trouble) => {
    it('is tried again, and the request goes through', async () => {
      const tab = await signedIn();
      fault = trouble;
      const request = follow(authApi.getProfile());
      await pass(1);
      expect(tab.current.user).toEqual({ id: 'ann' });
      fault = null;
      await pass(2_500);
      expect(request.value).toEqual({ id: 'ann', username: 'ann' });
      expect(renewals).toHaveLength(2);
      expect(tab.current.user).toEqual({ id: 'ann' });
      expect(alarms).toBe(0);
    });

    it('gives the request a clear error in the end, and keeps the sign-in', async () => {
      const tab = await signedIn();
      fault = trouble;
      const request = follow(authApi.getProfile());
      await pass(30_000);
      expect(request.after).toBeLessThanOrEqual(25_000);
      expect(extractErrorMessage(request.error, '')).toMatch(/still signed in/i);
      expect(tab.current.user).toEqual({ id: 'ann' });
      const waits = renewals.slice(1).map((at, i) => at - renewals[i]);
      expect(waits.length).toBeGreaterThanOrEqual(3);
      expect(waits[1]).toBeGreaterThan(waits[0]);
      expect(waits[2]).toBeGreaterThan(waits[1]);

      fault = null;
      await pass(10_000);
      const later = follow(authApi.getProfile());
      await pass(1);
      expect(later.value).toEqual({ id: 'ann', username: 'ann' });
      expect(alarms).toBe(0);
    });
  });

  it.each([401, 403])('signs out at once when the server answers %s', async (status) => {
    const tab = await signedIn();
    fault = refused(status);
    const request = follow(authApi.getProfile());
    await pass(1);
    expect(request.error).toMatchObject({ response: { status: 401 } });
    expect(renewals).toHaveLength(1);
    expect(tab.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  // The server may have renewed the session already. The same cookie again would
  // look stolen, and end the account's sessions on every device.
  it.each([
    ['a dropped connection', dropped],
    ['a timeout', timedOut],
    ["a proxy's error page", proxyPage(502)],
  ])('never sends the same cookie again after %s', async (_name, trouble) => {
    const tab = await signedIn();
    fault = trouble;
    loseReply = true;
    const request = follow(authApi.getProfile());
    await pass(30_000);
    expect(request.error).toBeDefined();
    fault = null;
    follow(authApi.getProfile());
    await pass(30_000);
    expect(renewals).toHaveLength(1);
    expect(alarms).toBe(0);
    expect(tab.current.user).toBeNull();
  });

  it('is tried by one tab at a time, however many are waiting', async () => {
    await signedIn();
    const tabs = openTabs(5);
    fault = refused(500);
    const requests = tabs.map((tab) => follow(tab.refreshAccessToken()));
    await pass(5_000);
    // One tab alone would have tried as often.
    expect(renewals.length).toBeGreaterThanOrEqual(2);
    expect(renewals.length).toBeLessThanOrEqual(3);
    expect(new Set(renewals).size).toBe(renewals.length);
    fault = null;
    await pass(10_000);
    const token = localStorage.getItem('token');
    expect(requests.map((r) => r.value)).toEqual(tabs.map(() => token));
    expect(sessions.size).toBe(1);
    expect(alarms).toBe(0);
  });

  // Tabs that cannot take turns would send the same cookie together.
  it.each([
    ['lacks', undefined],
    ['blocks', { request: () => Promise.reject(new DOMException('Blocked', 'SecurityError')) }],
  ])('is not repeated by itself in a browser that %s Web Locks', async (_name, locks) => {
    const tab = await signedIn();
    Object.defineProperty(navigator, 'locks', { configurable: true, value: locks });
    const tabs = openTabs(5);
    fault = refused(500);
    const requests = tabs.map((each) => follow(each.refreshAccessToken()));
    await pass(1);
    for (const request of requests) {
      expect(extractErrorMessage(request.error, '')).toMatch(/still signed in/i);
    }
    // Requests during the pause do not reach the server.
    const early = follow(authApi.getProfile());
    await pass(1);
    expect(extractErrorMessage(early.error, '')).toMatch(/still signed in/i);
    fault = null;
    await pass(30_000);
    expect(renewals).toHaveLength(5);
    expect(tab.current.user).toEqual({ id: 'ann' });

    const later = follow(authApi.getProfile());
    await pass(1);
    expect(later.value).toEqual({ id: 'ann', username: 'ann' });
    expect(alarms).toBe(0);
  });

  it('is not stopped by an unusable pause in the storage', async () => {
    await signedIn();
    localStorage.setItem('renewalPause', 'null');
    const request = follow(authApi.getProfile());
    await pass(1);
    expect(request.value).toEqual({ id: 'ann', username: 'ann' });
  });

  it('is tried with the same pauses when the storage is full', async () => {
    const tab = await signedIn();
    const save = Storage.prototype.setItem;
    jest.spyOn(Storage.prototype, 'setItem').mockImplementation(function (
      this: Storage,
      key: string,
      value: string
    ) {
      if (key === 'renewalPause') throw new DOMException('Full', 'QuotaExceededError');
      save.call(this, key, value);
    });
    // Without a pause, the tries would follow each other for ever.
    fault = (config) => (renewals.length > 50 ? refused(401) : refused(500))(config);
    const request = follow(authApi.getProfile());
    await pass(30_000);
    expect(request.after).toBeLessThanOrEqual(25_000);
    expect(extractErrorMessage(request.error, '')).toMatch(/still signed in/i);
    expect(renewals.length).toBeLessThanOrEqual(6);
    expect(tab.current.user).toEqual({ id: 'ann' });
  });

  it('does not hold up a sign-out, and is not tried again after it', async () => {
    const tab = await signedIn();
    fault = refused(500);
    const request = follow(authApi.getProfile());
    await pass(1);
    fault = null;
    act(() => tab.current.logout());
    expect(tab.current.user).toBeNull();
    await pass(1);
    expect(sessions.size).toBe(0);
    expect(cookie).toBeNull();
    await pass(30_000);
    expect(request.error).toBeDefined();
    expect(renewals).toHaveLength(1);
    expect(tab.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it('leaves the page signed out when the server stays away during the sign-out', async () => {
    const tab = await signedIn();
    fault = refused(500);
    follow(authApi.getProfile());
    await pass(1);
    fault = dropped;
    act(() => tab.current.logout());
    await pass(30_000);
    fault = null;
    follow(authApi.getProfile());
    await pass(30_000);
    expect(tab.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
    expect(renewals).toHaveLength(1);
  });

  it('does not disturb another account that signs in meanwhile', async () => {
    const tab = await signedIn();
    fault = refused(500);
    const request = follow(authApi.getProfile());
    await pass(1);
    fault = null;
    act(() => tab.current.logout());
    await act(() => tab.current.login('bob', 'password'));
    await pass(30_000);
    expect(request.error).toMatchObject({ code: 'ERR_CANCELED' });
    expect(tab.current.user).toEqual({ id: 'bob' });
    expect(accountOf(localStorage.getItem('token') ?? '')).toBe('bob');
    expect(renewals).toHaveLength(1);
  });

  it('tells a game that the server cannot be reached, not that its sign-in is bad', async () => {
    await signedIn();
    const on = new Map<string, (error: Error) => void>();
    const socket = {
      auth: { token: localStorage.getItem('token') },
      connect: jest.fn(),
      io: { on: jest.fn() },
      on: (name: string, listener: (error: Error) => void) => on.set(name, listener),
    };
    const fail = jest.fn();
    bindSocketSession(socket as never, fail);
    fault = refused(503);
    on.get('connect_error')?.(new Error('Authentication error'));
    await pass(30_000);
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(expect.any(ServerUnreachableError));
    expect(socket.connect).not.toHaveBeenCalled();
    expect(localStorage.getItem('token')).not.toBeNull();
  });

  it('is still shared by requests of one tab', async () => {
    await signedIn();
    fault = refused(500);
    const both = [follow(refreshAccessToken()), follow(refreshAccessToken())];
    await pass(1);
    fault = null;
    await pass(3_000);
    expect(both[0].value).toBe(localStorage.getItem('token'));
    expect(both[1].value).toBe(both[0].value);
    expect(renewals).toHaveLength(2);
  });
});
