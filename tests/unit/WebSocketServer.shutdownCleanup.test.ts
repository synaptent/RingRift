/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
import { createServer } from 'node:http';
import { logger } from '../../src/server/utils/logger';
import { WebSocketServer } from '../../src/server/websocket/server';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: () => null }));
jest.mock('../../src/server/cache/redis', () => ({ getCacheService: () => null }));

describe('WebSocketServer.shutdown() closeHost allSettled cleanup', () => {
  it('awaits matchmaking shutdown and io.close and clears maps even when sessionManager.shutdown rejects', async () => {
    const http = createServer();
    const host = new WebSocketServer(http);

    let matchmakingFinished = false;
    let ioClosed = false;

    jest
      .spyOn(host['sessionManager'], 'shutdown')
      .mockRejectedValueOnce(new Error('Could not save 1 active clock(s) at shutdown'));
    jest.spyOn(host['matchmakingService'], 'shutdown').mockImplementationOnce(async () => {
      await new Promise((r) => setTimeout(r, 25));
      matchmakingFinished = true;
    });
    jest.spyOn(host['io'], 'close').mockImplementationOnce(((cb?: (err?: Error) => void) => {
      return new Promise<void>((resolve) => {
        setTimeout(() => {
          ioClosed = true;
          cb?.();
          resolve();
        }, 25);
      });
    }) as never);

    host['userSockets'].set('user-1', 'sock-1');
    host['gameRooms'].set('game-1', new Set(['sock-1']));
    host['reconnections']['playerConnectionStates'].set('game-1:user-1', {
      kind: 'connected',
      gameId: 'game-1',
      userId: 'user-1',
      playerNumber: 1,
      connectedAt: Date.now(),
      lastSeenAt: Date.now(),
    });

    try {
      await expect(host.shutdown()).rejects.toThrow(/Could not save 1 active clock/);
      expect(matchmakingFinished).toBe(true);
      expect(ioClosed).toBe(true);
      expect(host['userSockets'].size).toBe(0);
      expect(host['gameRooms'].size).toBe(0);
      expect(host['reconnections']['playerConnectionStates'].size).toBe(0);
    } finally {
      host['sessionManager'].stopCleanupInterval();
      if (http.listening) http.close();
    }
  });

  it('lets the clocks be saved and reports every failure when closing the sockets fails first', async () => {
    const http = createServer();
    const host = new WebSocketServer(http);
    const clocks = new Error('Could not save 1 active clock(s) at shutdown');
    const sockets = new Error('The server is not running');
    const log = jest.spyOn(logger, 'error');
    let failSaving!: () => void;
    const saving = new Promise<void>((_resolve, reject) => {
      failSaving = () => reject(clocks);
    });
    jest.spyOn(host['sessionManager'], 'shutdown').mockReturnValueOnce(saving);
    jest.spyOn(host['io'], 'close').mockRejectedValueOnce(sockets);
    let settled = false;

    try {
      const closing = host.shutdown().finally(() => {
        settled = true;
      });
      const outcome = expect(closing).rejects.toBe(clocks);
      await new Promise((resolve) => setTimeout(resolve, 25));
      expect(settled).toBe(false);
      failSaving();
      await outcome;
      expect(log).toHaveBeenCalledWith('Part of the shutdown failed', { error: sockets });
    } finally {
      log.mockRestore();
      host['sessionManager'].stopCleanupInterval();
      if (http.listening) http.close();
    }
  });
});
