import type { Socket } from 'socket.io-client';
import { refreshAccessToken, RenewalUnavailableError } from './api';

function readStoredToken(): string | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    return localStorage.getItem('token');
  } catch {
    return null;
  }
}

/** The server could not be reached, as opposed to it refusing the connection. */
export class ServerUnreachableError extends Error {
  constructor(readonly original: Error) {
    super('The game server could not be reached. Check your internet connection and try again.');
    this.name = 'ServerUnreachableError';
  }
}

/** The Manager reconnects the transport. Only Socket.connect confirms
 * namespace authentication. A middleware rejection needs an explicit retry.
 */
export function bindSocketSession(
  socket: Socket,
  fail: (error: Error) => void,
  retry?: () => void,
  // A viewer-bound caller can retire its socket before a reconnect borrows
  // a different tab's credentials, including after an asynchronous renewal.
  acceptToken?: (token: string | null) => boolean
) {
  let closed = false;
  let retried = false;
  let connectedEpoch = 0;
  const attempt = () => {
    if (closed) return;
    const token = readStoredToken();
    if (acceptToken && !acceptToken(token)) return;
    socket.auth = token ? { token } : {};
    retry?.();
  };
  const connected = () => {
    connectedEpoch++;
    retried = false;
  };
  const error = async (err: Error) => {
    if (closed) return;
    if (retried || !/authentication|access_denied|token/i.test(err.message)) {
      fail(err);
      return;
    }
    const previous = readStoredToken();
    if (acceptToken && !acceptToken(previous)) return;
    if (!previous) {
      fail(err);
      return;
    }
    retried = true;
    const epoch = connectedEpoch;
    retry?.();
    const old = (socket.auth as { token?: string })?.token;
    let token: string | null = previous;
    let failure = err;
    if (!old || previous === old) {
      try {
        token = await refreshAccessToken();
      } catch (problem) {
        // Socket.IO ignores our promise. Report through fail only if this session is still current.
        token = null;
        // The sign-in is still good, but the server cannot renew it just now.
        if (problem instanceof RenewalUnavailableError) failure = new ServerUnreachableError(err);
      }
    }
    if (closed || connectedEpoch !== epoch) return;
    const stored = readStoredToken();
    if (acceptToken && !acceptToken(stored)) return;
    if (!token || stored !== token) {
      fail(failure);
      return;
    }
    socket.auth = { token };
    socket.connect();
  };
  socket.io.on('reconnect_attempt', attempt);
  socket.on('connect', connected);
  socket.on('connect_error', error);
  return () => {
    closed = true;
    socket.io.off('reconnect_attempt', attempt);
    socket.off?.('connect', connected);
    socket.off?.('connect_error', error);
  };
}
