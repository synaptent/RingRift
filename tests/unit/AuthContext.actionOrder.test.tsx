import { act, renderHook } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../src/client/contexts/AuthContext';
import { authApi } from '../../src/client/services/api';
import { AUTH_UNAUTHORIZED_EVENT } from '../../src/client/utils/authEvents';

jest.mock('../../src/client/services/api', () => ({
  authApi: { getProfile: jest.fn(), login: jest.fn(), register: jest.fn(), logout: jest.fn() },
}));

function reply(id: string) {
  return { user: { id }, token: 'session-' + id };
}

function pending(action: 'login' | 'register') {
  let resolve!: (value: ReturnType<typeof reply>) => void;
  const promise = new Promise<ReturnType<typeof reply>>((done) => {
    resolve = done;
  });
  (authApi[action] as jest.Mock).mockReturnValueOnce(promise);
  return resolve;
}

function setup() {
  const hook = renderHook(() => useAuth(), { wrapper: AuthProvider });
  return {
    ...hook,
    login: () => hook.result.current.login('first@example.test', 'fake'),
    register: () => hook.result.current.register('second@example.test', 'second', 'fake', 'fake'),
  };
}

afterEach(() => {
  jest.restoreAllMocks();
  jest.resetAllMocks();
  localStorage.clear();
});

describe.each(['login', 'register'] as const)('late %s completion', (first) => {
  const second = first === 'login' ? 'register' : 'login';

  it('cannot replace a newer account from the other form', async () => {
    const finish = pending(first);
    (authApi[second] as jest.Mock).mockResolvedValueOnce(reply('new'));
    const auth = setup();
    const old = auth[first]();
    await act(async () => auth[second]());
    expect(auth.result.current.user?.id).toBe('new');
    await act(async () => {
      finish(reply('old'));
      await old;
    });
    expect(auth.result.current.user?.id).toBe('new');
    expect(localStorage.getItem('token')).toBe('session-new');
  });

  it('does not sign in after an explicit logout', async () => {
    const finish = pending(first);
    const auth = setup();
    const old = auth[first]();
    act(() => auth.result.current.logout());
    await act(async () => {
      finish(reply('old'));
      await old;
    });
    expect(auth.result.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it('does not publish credentials after disposal', async () => {
    const finish = pending(first);
    const auth = setup();
    const old = auth[first]();
    auth.unmount();
    finish(reply('old'));
    await old;
    expect(localStorage.getItem('token')).toBeNull();
  });

  it('stays superseded even if the newer request fails', async () => {
    const finish = pending(first);
    (authApi[second] as jest.Mock).mockRejectedValueOnce(new Error('denied'));
    const auth = setup();
    const old = auth[first]();
    await act(async () => {
      await expect(auth[second]()).rejects.toThrow('denied');
      finish(reply('old'));
      await old;
    });
    expect(auth.result.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();
  });

  it('releases startup loading when the current action cannot persist its session', async () => {
    localStorage.setItem('token', 'prior');
    let finishStartup!: (user: { id: string }) => void;
    (authApi.getProfile as jest.Mock).mockReturnValueOnce(
      new Promise((resolve) => {
        finishStartup = resolve;
      })
    );
    const auth = setup();
    expect(auth.result.current.isLoading).toBe(true);
    (authApi[first] as jest.Mock).mockResolvedValueOnce(reply('fresh'));
    jest.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(() => {
      throw new Error('storage unavailable');
    });
    await act(async () => {
      await expect(auth[first]()).rejects.toThrow('storage unavailable');
    });
    expect(auth.result.current.isLoading).toBe(false);
    await act(async () => {
      finishStartup({ id: 'prior' });
    });
    expect(auth.result.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBe('prior');
  });

  it('can finish after a passive expiration of the previous session', async () => {
    const finish = pending(first);
    const auth = setup();
    const current = auth[first]();
    await act(async () => {
      window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT));
      finish(reply('fresh'));
      await current;
    });
    expect(auth.result.current.user?.id).toBe('fresh');
    expect(localStorage.getItem('token')).toBe('session-fresh');
  });
});
