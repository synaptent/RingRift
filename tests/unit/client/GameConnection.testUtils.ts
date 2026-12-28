import type { Manager, Socket } from 'socket.io-client';

// Exercise the installed Socket.IO send buffer without opening a transport.
// After wake, connected can stay true until emit checks the ping deadline.
export function createWakingSocket(
  gameId: string,
  writable = true
): {
  socket: Socket;
  packet: jest.SpiedFunction<Manager['_packet']>;
  expired: jest.Mock<boolean, []>;
  pendingJoin: Socket['sendBuffer'][number];
} {
  const { Manager } = jest.requireActual<typeof import('socket.io-client')>('socket.io-client');
  const manager = new Manager({ autoConnect: false });
  const socket = manager.socket('/');
  const packet = jest.spyOn(manager, '_packet').mockImplementation(() => undefined);
  const expired = jest.fn(() => true);
  Object.assign(manager, { engine: { _hasPingExpired: expired, transport: { writable } } });
  socket.emit('join_game', { gameId });
  const pendingJoin = socket.sendBuffer[0];
  if (!pendingJoin) throw new Error('Expected a buffered room join');
  socket.connected = true;
  return { socket, packet, expired, pendingJoin };
}
