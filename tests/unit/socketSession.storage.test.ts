/** @jest-environment jsdom */

import axios from 'axios';
import { Manager } from 'socket.io-client';
import * as api from '../../src/client/services/api';
import { bindSocketSession, ServerUnreachableError } from '../../src/client/services/socketSession';

function denied(): never {
  throw new DOMException('Storage denied', 'SecurityError');
}

describe('socket credentials after initial setup', () => {
  const authError = new Error('Authentication failed');
  let release: () => void;

  function session() {
    const manager = new Manager({ autoConnect: false });
    const open = jest.spyOn(manager, 'open').mockReturnThis();
    const socket = manager.socket('/', { auth: { token: 'expired' } });
    const connect = jest.spyOn(socket, 'connect').mockReturnThis();
    const fail = jest.fn();
    const retry = jest.fn();
    const close = bindSocketSession(socket, fail, retry);
    release = () => {
      close();
      manager._close();
    };
    // The emitter ignores the returned promise. Await the listener directly to
    // ensure a storage exception cannot produce an unhandled rejection.
    const [reject] = socket.listeners('connect_error');
    const [attempt] = manager.listeners('reconnect_attempt');
    return { manager, open, socket, connect, fail, retry, close, attempt, reject };
  }

  beforeEach(() => {
    jest.useFakeTimers();
    jest.spyOn(axios, 'post').mockRejectedValue(new Error('No live HTTP'));
  });

  afterEach(() => {
    release?.();
    jest.restoreAllMocks();
    jest.useRealTimers();
  });

  it('lets the manager reopen the transport when storage becomes inaccessible', () => {
    const { manager, open, socket, retry } = session();
    jest.spyOn(Storage.prototype, 'getItem').mockImplementation(denied);
    // Run Socket.IO's retry timer with transport creation stubbed out.
    manager['reconnect']();
    jest.runOnlyPendingTimers();
    expect(open).toHaveBeenCalledTimes(1);
    expect(socket.auth).toEqual({});
    expect(retry).toHaveBeenCalledTimes(1);
  });

  it.each(['storage getter', 'getItem'])('clears stale auth if %s throws', (where) => {
    const { attempt, socket, retry, connect } = session();
    if (where === 'storage getter') {
      jest.spyOn(window, 'localStorage', 'get').mockImplementation(denied);
    } else {
      jest.spyOn(Storage.prototype, 'getItem').mockImplementation(denied);
    }
    expect(() => attempt(1)).not.toThrow();
    expect(socket.auth).toEqual({});
    expect(retry).toHaveBeenCalledTimes(1);
    expect(connect).not.toHaveBeenCalled();
  });

  it('reports the namespace error without refreshing if the first read fails', async () => {
    const { reject, fail, retry, connect } = session();
    const refresh = jest.spyOn(api, 'refreshAccessToken');
    jest.spyOn(Storage.prototype, 'getItem').mockImplementation(denied);
    await expect(reject(authError)).resolves.toBeUndefined();
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(authError);
    expect(refresh).not.toHaveBeenCalled();
    expect(retry).not.toHaveBeenCalled();
    expect(connect).not.toHaveBeenCalled();
  });

  it('never reconnects with a refresh that storage can no longer confirm', async () => {
    const { reject, fail, connect } = session();
    jest
      .spyOn(Storage.prototype, 'getItem')
      .mockReturnValueOnce('expired')
      .mockImplementation(denied);
    const refresh = jest.spyOn(api, 'refreshAccessToken').mockResolvedValue('fresh');
    await expect(reject(authError)).resolves.toBeUndefined();
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(authError);
    expect(connect).not.toHaveBeenCalled();
  });

  it('handles storage loss inside the actual refresh helper', async () => {
    const { reject, fail, connect } = session();
    jest
      .spyOn(Storage.prototype, 'getItem')
      .mockReturnValueOnce('expired')
      .mockImplementation(denied);
    await expect(reject(authError)).resolves.toBeUndefined();
    expect(fail).toHaveBeenCalledTimes(1);
    expect(fail).toHaveBeenCalledWith(authError);
    expect(connect).not.toHaveBeenCalled();
  });

  it.each(['throws', 'rejects'])(
    'reports the original error once when refresh %s',
    async (mode) => {
      const { reject, fail, connect, socket, retry } = session();
      jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('expired');
      const refresh = jest.spyOn(api, 'refreshAccessToken');
      if (mode === 'throws') refresh.mockImplementation(denied);
      else refresh.mockRejectedValue(new Error('Refresh unavailable'));

      await expect(reject(authError)).resolves.toBeUndefined();

      expect(refresh).toHaveBeenCalledTimes(1);
      expect(retry).toHaveBeenCalledTimes(1);
      expect(fail).toHaveBeenCalledTimes(1);
      expect(fail.mock.calls[0][0]).toBe(authError);
      expect(connect).not.toHaveBeenCalled();
      expect(socket.auth).toEqual({ token: 'expired' });
      await reject(authError);
      expect(refresh).toHaveBeenCalledTimes(1);
      expect(fail).toHaveBeenCalledTimes(2);
    }
  );

  it.each(['readable', 'lost'])(
    'does not call the sign-in bad when the server cannot renew it, storage %s',
    async (storage) => {
      const { reject, fail, connect } = session();
      const read = jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('expired');
      const refresh = jest.spyOn(api, 'refreshAccessToken').mockImplementation(async () => {
        if (storage === 'lost') read.mockImplementation(denied);
        throw new api.RenewalUnavailableError();
      });
      await expect(reject(authError)).resolves.toBeUndefined();
      expect(refresh).toHaveBeenCalledTimes(1);
      expect(fail).toHaveBeenCalledTimes(1);
      expect(fail.mock.calls[0][0]).toBeInstanceOf(ServerUnreachableError);
      expect(fail.mock.calls[0][0].original).toBe(authError);
      expect(connect).not.toHaveBeenCalled();
    }
  );

  it.each(['cleanup', 'a successful connection'])(
    'ignores a late rejection after %s',
    async (transition) => {
      const { reject, fail, connect, socket, close } = session();
      jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('expired');
      let rejectRefresh!: (reason: Error) => void;
      const deferred = new Promise<string>((_, rejectRequest) => {
        rejectRefresh = rejectRequest;
      });
      const refresh = jest.spyOn(api, 'refreshAccessToken').mockReturnValue(deferred);

      const pending = reject(authError);
      if (transition === 'cleanup') close();
      else socket.listeners('connect')[0]();
      rejectRefresh(new Error('Late failure'));
      await expect(pending).resolves.toBeUndefined();

      expect(refresh).toHaveBeenCalledTimes(1);
      expect(fail).not.toHaveBeenCalled();
      expect(connect).not.toHaveBeenCalled();
    }
  );

  it('uses the current token on each attempt and clears it on logout', () => {
    const { attempt, socket } = session();
    const read = jest
      .spyOn(Storage.prototype, 'getItem')
      .mockReturnValueOnce('rotated')
      .mockReturnValue(null);
    attempt(1);
    expect(socket.auth).toEqual({ token: 'rotated' });
    attempt(2);
    expect(socket.auth).toEqual({});
    expect(read.mock.calls).toEqual([['token'], ['token']]);
  });

  it.each([true, false])(
    'allows one verified refresh, transient storage loss = %s',
    async (transient) => {
      const { reject, attempt, connect, fail, socket } = session();
      const read = jest.spyOn(Storage.prototype, 'getItem');
      if (transient) {
        read.mockImplementationOnce(denied);
        attempt(1);
        expect(socket.auth).toEqual({});
      }
      read.mockReturnValueOnce('expired').mockReturnValue('fresh');
      const refresh = jest.spyOn(api, 'refreshAccessToken').mockResolvedValue('fresh');
      await reject(authError);
      expect(socket.auth).toEqual({ token: 'fresh' });
      expect(fail).not.toHaveBeenCalled();
      await reject(authError);
      expect(refresh).toHaveBeenCalledTimes(1);
      expect(connect).toHaveBeenCalledTimes(1);
      expect(fail).toHaveBeenCalledTimes(1);
    }
  );

  it('passes unrelated failures through without touching storage', async () => {
    const { reject, fail, connect } = session();
    const read = jest.spyOn(Storage.prototype, 'getItem');
    const err = new Error('Connection refused');
    await reject(err);
    expect(fail).toHaveBeenCalledWith(err);
    expect(read).not.toHaveBeenCalled();
    expect(axios.post).not.toHaveBeenCalled();
    expect(connect).not.toHaveBeenCalled();
  });

  it('ignores a late refresh and queued attempt after cleanup', async () => {
    const { reject, close, attempt, connect, fail } = session();
    const read = jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('expired');
    const refresh = jest.spyOn(api, 'refreshAccessToken').mockResolvedValue('fresh');
    const pending = reject(authError);
    close();
    attempt(1);
    await pending;
    expect(read).toHaveBeenCalledTimes(1);
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(fail).not.toHaveBeenCalled();
    expect(connect).not.toHaveBeenCalled();
  });
});
