import { act, render, waitFor } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../src/client/contexts/AuthContext';
import { authApi } from '../../src/client/services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../../src/client/utils/authEvents';

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  authApi: { getProfile: jest.fn(), login: jest.fn(), register: jest.fn() },
}));

const getProfile = authApi.getProfile as jest.Mock;
const USER = { id: 'u1', username: 'alice', email: 'a@example.com' };

let latest: ReturnType<typeof useAuth>;
function Probe() {
  latest = useAuth();
  return null;
}

function renderProvider() {
  return render(
    <AuthProvider>
      <Probe />
    </AuthProvider>
  );
}

const httpError = (status: number) =>
  Object.assign(new Error(`HTTP ${status}`), { response: { status } });

describe('AuthProvider start-up profile request', () => {
  beforeEach(() => {
    localStorage.clear();
    getProfile.mockReset();
  });

  describe('when the stored account lookup stalls', () => {
    beforeEach(() => {
      jest.useFakeTimers({ doNotFake: ['queueMicrotask'] });
      localStorage.setItem('token', 'tok');
    });

    afterEach(() => {
      jest.useRealTimers();
    });

    function slowProfile() {
      let resolve!: (user: typeof USER) => void;
      let reject!: (reason: unknown) => void;
      getProfile.mockReturnValueOnce(
        new Promise((yes, no) => {
          resolve = yes;
          reject = no;
        })
      );
      return { resolve, reject };
    }

    it.each(['success', '401'])(
      'opens guest routes and ignores a late %s without losing the token',
      async (reply) => {
        const pending = slowProfile();
        renderProvider();
        await act(async () => {
          jest.advanceTimersByTime(14_999);
        });
        expect(latest.isLoading).toBe(true);
        await act(async () => {
          jest.advanceTimersByTime(1);
        });
        expect(latest.isLoading).toBe(false);
        expect(latest.user).toBeNull();
        expect(getProfile.mock.calls[0][0].aborted).toBe(true);
        await act(async () => {
          if (reply === 'success') pending.resolve(USER);
          else pending.reject(httpError(401));
        });
        expect(latest.user).toBeNull();
        expect(localStorage.getItem('token')).toBe('tok');
        expect(getProfile).toHaveBeenCalledTimes(1);
      }
    );

    it('gives a replacement account its own deadline and cancels the earlier read', async () => {
      slowProfile();
      const next = slowProfile();
      renderProvider();
      act(() => {
        jest.advanceTimersByTime(14_000);
        localStorage.setItem('token', 'new');
        window.dispatchEvent(new StorageEvent('storage', { key: 'token' }));
      });
      await act(async () => {
        jest.advanceTimersByTime(2_000);
      });
      expect(latest.isLoading).toBe(true);
      expect(getProfile.mock.calls[0][0].aborted).toBe(true);
      expect(getProfile.mock.calls[1][0].aborted).toBe(false);
      await act(async () => next.resolve(USER));
      expect(latest.isLoading).toBe(false);
      expect(latest.user).toEqual(USER);
      expect(jest.getTimerCount()).toBe(0);
    });

    it.each(['unmount', 'unauthorized'])('cancels the lookup and timer on %s', async (event) => {
      const pending = slowProfile();
      const view = renderProvider();
      if (event === 'unmount') view.unmount();
      else
        act(() => {
          window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT));
        });
      expect(getProfile.mock.calls[0][0].aborted).toBe(true);
      expect(jest.getTimerCount()).toBe(0);
      await act(async () => pending.resolve(USER));
      expect(latest.user).toBeNull();
    });
  });

  it('sets the user and keeps the token when the profile loads', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockResolvedValue(USER);
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toEqual(USER);
    expect(localStorage.getItem('token')).toBe('tok');
  });

  it('removes the token when the credentials are rejected with 401', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockRejectedValue(httpError(401));
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it.each([
    ['a network error', new Error('Network Error')],
    ['a 500', httpError(500)],
    ['a 503', httpError(503)],
    ['a 429', httpError(429)],
    ['a string', 'boom'],
    ['undefined', undefined],
  ])('keeps the token when the request fails with %s', async (_name, failure) => {
    localStorage.setItem('token', 'tok');
    getProfile.mockRejectedValue(failure);
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBe('tok');
  });

  it('does not request the profile without a token', async () => {
    renderProvider();
    await waitFor(() => expect(latest.isLoading).toBe(false));
    expect(getProfile).not.toHaveBeenCalled();
    expect(latest.user).toBeNull();
  });

  it('still clears the token and user on the unauthorized event', async () => {
    localStorage.setItem('token', 'tok');
    getProfile.mockResolvedValue(USER);
    renderProvider();
    await waitFor(() => expect(latest.user).toEqual(USER));
    act(() => {
      window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT));
    });
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });
});

describe('another tab changes the account during a profile read', () => {
  const token = (id: string, serial = 0) =>
    `header.${btoa(JSON.stringify({ userId: id, serial }))}.test`;
  function elsewhere(id: string | null, serial = 0) {
    if (id) localStorage.setItem('token', token(id, serial));
    else localStorage.clear();
    window.dispatchEvent(new StorageEvent('storage', { key: id ? 'token' : null }));
  }

  function delayProfile() {
    let finish!: (profile: typeof USER) => void;
    let refuse!: (error: Error) => void;
    getProfile.mockReturnValueOnce(
      new Promise((resolve, reject) => {
        finish = resolve;
        refuse = reject;
      })
    );
    return { finish, refuse };
  }

  beforeEach(() => {
    localStorage.clear();
    getProfile.mockReset();
    localStorage.setItem('token', token(USER.id));
  });

  it.each(['startup', 'replacement'])('keeps sign-out final during %s', async (stage) => {
    if (stage === 'replacement') getProfile.mockResolvedValueOnce(USER);
    const { finish } = delayProfile();
    await act(async () => {
      renderProvider();
    });
    if (stage === 'replacement') act(() => elsewhere('second'));
    act(() => elsewhere(null));
    expect(latest.isLoading).toBe(false);
    expect(latest.user).toBeNull();
    await act(async () => {
      finish(stage === 'startup' ? USER : { ...USER, id: 'second' });
    });
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it.each(['startup', 'replacement'])(
    'follows the latest account during %s, even when replies arrive in reverse',
    async (stage) => {
      if (stage === 'replacement') getProfile.mockResolvedValueOnce(USER);
      const { finish } = delayProfile();
      await act(async () => {
        renderProvider();
      });
      if (stage === 'replacement') act(() => elsewhere('second'));
      const final = { ...USER, id: 'last' };
      getProfile.mockResolvedValueOnce(final);
      await act(async () => {
        elsewhere('last');
      });
      expect(latest.user).toEqual(final);
      expect(latest.isLoading).toBe(false);
      await act(async () => {
        finish(stage === 'startup' ? USER : { ...USER, id: 'second' });
      });
      expect(latest.user).toEqual(final);
      expect(localStorage.getItem('token')).toBe(token('last'));
    }
  );

  it('keeps loading the replacement when the previous lookup is refused first', async () => {
    const original = delayProfile();
    const replacement = delayProfile();
    renderProvider();
    act(() => elsewhere('last'));
    await act(async () => original.refuse(httpError(401)));
    expect(latest.isLoading).toBe(true);
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBe(token('last'));
    const last = { ...USER, id: 'last' };
    await act(async () => replacement.finish(last));
    expect(latest.isLoading).toBe(false);
    expect(latest.user).toEqual(last);
  });

  it.each(['login', 'register'] as const)(
    'keeps an explicit %s that completed after another tab started a profile read',
    async (action) => {
      getProfile.mockResolvedValueOnce(USER);
      await act(async () => {
        renderProvider();
      });
      const profile = delayProfile();
      const local = { ...USER, id: 'local' };
      (authApi[action] as jest.Mock).mockResolvedValueOnce({ user: local, token: token(local.id) });
      const pending =
        action === 'login'
          ? latest.login(local.email, 'example')
          : latest.register(local.email, local.username, 'example', 'example');
      act(() => elsewhere('second'));
      expect(getProfile).toHaveBeenCalledTimes(2);
      await act(async () => {
        await pending;
        profile.finish({ ...USER, id: 'second' });
      });
      expect(latest.user).toEqual(local);
      expect(localStorage.getItem('token')).toBe(token(local.id));
    }
  );

  it.each(['success', 'refusal'])(
    'rechecks a switch back before either storage event after a late %s',
    async (outcome) => {
      const { finish, refuse } = delayProfile();
      renderProvider();
      localStorage.setItem('token', token('second'));
      await act(async () => {
        if (outcome === 'success') finish(USER);
        else refuse(httpError(401));
      });
      expect(latest.user).toBeNull();
      expect(localStorage.getItem('token')).toBe(token('second'));
      getProfile.mockResolvedValueOnce(USER);
      localStorage.setItem('token', token(USER.id));
      await act(async () => {
        for (const id of ['second', USER.id]) {
          window.dispatchEvent(new StorageEvent('storage', { key: 'token', newValue: token(id) }));
        }
      });
      expect(latest.user).toEqual(USER);
      expect(latest.isLoading).toBe(false);
      expect(localStorage.getItem('token')).toBe(token(USER.id));
      expect(getProfile).toHaveBeenCalledTimes(2);
    }
  );

  it('ignores an obsolete success before the storage event is delivered', async () => {
    const { finish } = delayProfile();
    renderProvider();
    localStorage.removeItem('token');
    await act(async () => {
      finish(USER);
    });
    expect(latest.user).toBeNull();
    expect(latest.isLoading).toBe(false);
  });

  it('does not clear a new sign-in when an older lookup is refused', async () => {
    getProfile.mockImplementationOnce(async () => {
      localStorage.setItem('token', token('last'));
      throw httpError(401);
    });
    await act(async () => {
      renderProvider();
    });
    expect(latest.user).toBeNull();
    expect(localStorage.getItem('token')).toBe(token('last'));
    const last = { ...USER, id: 'last' };
    getProfile.mockResolvedValueOnce(last);
    await act(async () => elsewhere('last'));
    expect(latest.user).toEqual(last);
  });

  it('keeps a different account’s profile out of the current session', async () => {
    getProfile.mockResolvedValueOnce({ ...USER, id: 'another' });
    await act(async () => {
      renderProvider();
    });
    expect(latest.user).toBeNull();
    expect(latest.isLoading).toBe(false);
    expect(localStorage.getItem('token')).toBe(token(USER.id));
  });

  it('does not restore the viewer if storage is no longer readable', async () => {
    const { finish } = delayProfile();
    renderProvider();
    const read = jest.spyOn(Storage.prototype, 'getItem').mockImplementationOnce(() => {
      throw new Error('Storage unavailable');
    });
    try {
      await act(async () => {
        finish(USER);
      });
      expect(latest.user).toBeNull();
      expect(latest.isLoading).toBe(false);
    } finally {
      read.mockRestore();
    }
  });

  it('accepts a same-account renewal in flight without repeating the read', async () => {
    const { finish } = delayProfile();
    renderProvider();
    act(() => elsewhere(USER.id, 1));
    await act(async () => {
      finish(USER);
    });
    expect(getProfile).toHaveBeenCalledTimes(1);
    expect(latest.user).toEqual(USER);
  });

  it.each(['no token', 'failed lookup', 'mismatched profile', 'failed login'])(
    'leaves a guest tab alone after %s',
    async (reason) => {
      if (reason === 'no token') localStorage.clear();
      if (reason === 'failed lookup') getProfile.mockRejectedValueOnce(httpError(503));
      if (reason === 'mismatched profile')
        getProfile.mockResolvedValueOnce({ ...USER, id: 'other' });
      if (reason === 'failed login') delayProfile();
      await act(async () => {
        renderProvider();
      });
      if (reason === 'failed login') {
        jest.mocked(authApi.login).mockRejectedValueOnce(new Error('offline'));
        await act(async () => {
          await expect(latest.login(USER.email, 'example')).rejects.toThrow('offline');
        });
      }
      expect(latest.isLoading).toBe(false);
      expect(latest.user).toBeNull();
      getProfile.mockClear().mockResolvedValueOnce({ ...USER, id: 'another' });
      await act(async () => elsewhere('another'));
      expect(latest.user).toBeNull();
      expect(getProfile).not.toHaveBeenCalled();
    }
  );
});
