/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import { createServer } from 'node:http';
import { once } from 'node:events';
import { io } from 'socket.io-client';
import { WebSocketServer } from '../../src/server/websocket/server';
import { GameSessionManager } from '../../src/server/game/GameSessionManager';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: () => null }));
jest.mock('../../src/server/cache/redis', () => ({ getCacheService: () => null }));
jest.mock('../../src/server/middleware/auth', () => ({
  verifyToken: () => ({ userId: 'user', tokenVersion: 0 }),
  validateUser: async () => ({ id: 'user', username: 'Tester' }),
}));

it('closes an upgraded transport for reconnect, without treating shutdown as a player exit', async () => {
  const http = createServer();
  const host = new WebSocketServer(http);
  const remove = jest.spyOn(host['matchmakingService'], 'removeFromQueue');
  http.listen(0, '127.0.0.1');
  await once(http, 'listening');
  const address = http.address();
  if (!address || typeof address === 'string') throw new Error('loopback address missing');
  const socket = io('http://127.0.0.1:' + address.port, {
    auth: { token: 'fixture' },
    transports: ['websocket'],
    forceNew: true,
    reconnection: false,
    autoConnect: false,
  });
  try {
    await new Promise<void>((resolve, reject) => {
      socket.once('connect', resolve).once('connect_error', reject).connect();
    });
    const serverSocket = host['io'].sockets.sockets.get(socket.id!);
    expect(serverSocket).toBeDefined();
    const disconnected = new Promise<string>((resolve) => socket.once('disconnect', resolve));
    await Promise.all([host.shutdown(), host.shutdown()]);
    expect(await disconnected).toBe('transport close');
    expect(socket.active).toBe(true);
    expect(http.listening).toBe(false);
    expect(remove).not.toHaveBeenCalled();
    expect(host['reconnections']['pendingReconnections'].size).toBe(0);
    expect(host['userSockets'].size).toBe(0);
  } finally {
    socket.close();
    if (http.listening) {
      await host['io'].close();
      await host['matchmakingService'].shutdown();
      host['sessionManager'].stopCleanupInterval();
    }
  }
}, 5000);

it('lets a held game write finish and rejects new work once draining', async () => {
  const manager = new GameSessionManager({} as never, new Map());
  let release!: () => void;
  let acquired!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const held = new Promise<void>((resolve) => {
    acquired = resolve;
  });
  const order: string[] = [];
  const write = manager.withGameLock('game', async () => {
    acquired();
    await gate;
    order.push('stored');
  });
  await held;
  try {
    const drain = manager.shutdown().then(() => {
      order.push('drained');
    });
    await expect(manager.withGameLock('new', async () => 42)).rejects.toThrow(/shutting down/);
    expect(order).toEqual([]);
    release();
    await Promise.all([write, drain]);
    expect(order).toEqual(['stored', 'drained']);
  } finally {
    release();
    manager.stopCleanupInterval();
  }
});
