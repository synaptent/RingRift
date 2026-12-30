import axios, { type AxiosResponse, type InternalAxiosRequestConfig } from 'axios';
import api, { authApi, refreshAccessToken } from '../../src/client/services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../../src/client/utils/authEvents';

function pause() {
  let resume!: () => void;
  const wait = new Promise<void>((resolve) => {
    resume = resolve;
  });
  return { resume, wait };
}

function response(config: InternalAxiosRequestConfig, data: unknown): AxiosResponse {
  return { config, status: 200, statusText: 'OK', headers: {}, data: { success: true, data } };
}

const edit = () => authApi.updateProfile({ username: 'edited' });
const saved = { id: 'u1', username: 'edited' };

describe('session ownership of delayed 401 responses', () => {
  const apiAdapter = api.defaults.adapter;
  const globalAdapter = axios.defaults.adapter;
  const expired = jest.fn();
  let requests: { authorization: unknown; data: unknown }[];
  let refreshes: number;
  let rejectEdit: (index: number) => Promise<boolean>;
  let refresh: () => Promise<string>;
  let stored: string | null;

  beforeEach(() => {
    stored = localStorage.getItem('token');
    localStorage.setItem('token', 'first');
    window.addEventListener(AUTH_UNAUTHORIZED_EVENT, expired);
    requests = [];
    refreshes = 0;
    rejectEdit = async (index) => index === 1;
    refresh = async () => 'rotated';
    // Both transports are in memory. Keep Axios interceptors and retry merging intact.
    axios.defaults.adapter = async (config) => {
      if (config.method !== 'post' || !config.url?.endsWith('/auth/refresh'))
        throw new Error('Unexpected refresh');
      refreshes++;
      return response(config, { accessToken: await refresh() });
    };
    api.defaults.adapter = async (config) => {
      if (config.method !== 'put' || config.url !== '/users/profile')
        throw new Error('Unexpected edit');
      requests.push({ authorization: config.headers.Authorization, data: config.data });
      if (await rejectEdit(requests.length))
        throw Object.assign(new Error('expired'), { config, response: { status: 401 } });
      return response(config, { user: saved });
    };
  });

  afterEach(() => {
    if (apiAdapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = apiAdapter;
    if (globalAdapter === undefined) delete axios.defaults.adapter;
    else axios.defaults.adapter = globalAdapter;
    window.removeEventListener(AUTH_UNAUTHORIZED_EVENT, expired);
    expired.mockClear();
    if (stored === null) localStorage.removeItem('token');
    else localStorage.setItem('token', stored);
  });

  it.each(['switch', 'switch and refresh failure', 'logout', 'guest to member'])(
    'does not act on the new session after a late 401 (%s)',
    async (change) => {
      if (change === 'guest to member') localStorage.removeItem('token');
      if (change === 'switch and refresh failure')
        refresh = async () => {
          throw new Error('expired refresh');
        };
      const sent = pause();
      const reply = pause();
      rejectEdit = async (index) => {
        if (index !== 1) return false;
        sent.resume();
        await reply.wait;
        return true;
      };
      const result = edit();
      await sent.wait;
      if (change === 'logout') localStorage.removeItem('token');
      else localStorage.setItem('token', 'other');
      reply.resume();
      await expect(result).rejects.toMatchObject({ code: 'ERR_CANCELED' });
      expect(refreshes).toBe(0);
      expect(requests).toHaveLength(1);
      expect(localStorage.getItem('token')).toBe(change === 'logout' ? null : 'other');
      expect(expired).not.toHaveBeenCalled();
    }
  );

  it('keeps the new login when a retry comes back unauthorized', async () => {
    rejectEdit = async (index) => {
      if (index === 2) localStorage.setItem('token', 'other');
      return true;
    };
    await expect(edit()).rejects.toMatchObject({ code: 'ERR_CANCELED' });
    expect(requests).toHaveLength(2);
    expect(refreshes).toBe(1);
    expect(localStorage.getItem('token')).toBe('other');
    expect(expired).not.toHaveBeenCalled();
  });

  it('stops a queued retry before dispatch when the account changes', async () => {
    // Newer Axios request interceptors run before the one registered by api.ts.
    const index = api.interceptors.request.use((config) => {
      if (refreshes) localStorage.setItem('token', 'other');
      return config;
    });
    try {
      await expect(edit()).rejects.toMatchObject({ code: 'ERR_CANCELED' });
      expect(requests).toHaveLength(1);
      expect(localStorage.getItem('token')).toBe('other');
      expect(expired).not.toHaveBeenCalled();
    } finally {
      api.interceptors.request.eject(index);
    }
  });

  it('discards the old refresh if the account changes while it is pending', async () => {
    refresh = async () => {
      localStorage.setItem('token', 'other');
      return 'rotated';
    };
    await expect(edit()).rejects.toMatchObject({ code: 'ERR_CANCELED' });
    expect(requests).toHaveLength(1);
    expect(localStorage.getItem('token')).toBe('other');
    expect(expired).not.toHaveBeenCalled();
  });

  it('retries the same edit once after a local refresh', async () => {
    await expect(edit()).resolves.toEqual(saved);
    expect(refreshes).toBe(1);
    expect(requests.map((r) => r.authorization)).toEqual(['Bearer first', 'Bearer rotated']);
    expect(requests[1].data).toEqual(requests[0].data);
    expect(expired).not.toHaveBeenCalled();
  });

  it.each(['concurrent', 'staggered'])(
    'finishes two %s requests with one local refresh',
    async (timing) => {
      const second = pause();
      rejectEdit = async (index) => {
        if (index === 2 && timing === 'staggered') await second.wait;
        return index <= 2;
      };
      const first = edit();
      const other = edit();
      await expect(first).resolves.toEqual(saved);
      second.resume();
      await expect(other).resolves.toEqual(saved);
      expect(refreshes).toBe(1);
      expect(requests).toHaveLength(4);
      expect(expired).not.toHaveBeenCalled();
    }
  );

  it('does not sign the next account out while a previous refresh is pending', async () => {
    const pending = pause();
    const started = pause();
    refresh = async () => {
      started.resume();
      await pending.wait;
      return 'rotated';
    };
    jest.useFakeTimers();
    try {
      const old = refreshAccessToken();
      await started.wait;
      localStorage.setItem('token', 'other');
      const current = edit().catch((error: unknown) => error);
      await jest.advanceTimersByTimeAsync(0);
      pending.resume();
      await expect(old).resolves.toBeNull();
      await expect(current).resolves.toMatchObject({ code: 'ERR_CANCELED' });
      expect(refreshes).toBe(1);
      expect(requests).toHaveLength(1);
      expect(localStorage.getItem('token')).toBe('other');
      expect(expired).not.toHaveBeenCalled();
    } finally {
      pending.resume();
      jest.useRealTimers();
    }
  });

  it('still expires a current retry on its second 401 without retrying twice', async () => {
    rejectEdit = async () => true;
    await expect(edit()).rejects.toThrow('expired');
    expect(requests).toHaveLength(2);
    expect(refreshes).toBe(1);
    expect(localStorage.getItem('token')).toBeNull();
    expect(expired).toHaveBeenCalledTimes(1);
  });

  it('still expires the current login when refresh fails', async () => {
    refresh = async () => {
      throw new Error('expired refresh');
    };
    await expect(edit()).rejects.toThrow('expired');
    expect(requests).toHaveLength(1);
    expect(refreshes).toBe(1);
    expect(localStorage.getItem('token')).toBeNull();
    expect(expired).toHaveBeenCalledTimes(1);
  });
});
