import type { Socket } from 'socket.io-client';
import { refreshAccessToken } from './api';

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
  retry?: () => void
) {
  let closed = false;
  let retried = false;
  let connectedEpoch = 0;
  const attempt = () => {
    if (closed) return;
    const token = localStorage.getItem('token');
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
    const previous = localStorage.getItem('token');
    if (!previous) {
      fail(err);
      return;
    }
    retried = true;
    const epoch = connectedEpoch;
    retry?.();
    const old = (socket.auth as { token?: string })?.token;
    let token: string | null;
    try {
      token = old && previous !== old ? previous : await refreshAccessToken();
    } catch {
      // The sign-in is still good, but the server cannot renew it just now.
      if (!closed && connectedEpoch === epoch) fail(new ServerUnreachableError(err));
      return;
    }
    if (closed || connectedEpoch !== epoch) return;
    if (!token || localStorage.getItem('token') !== token) {
      fail(err);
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
