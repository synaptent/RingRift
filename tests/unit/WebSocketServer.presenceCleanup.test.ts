/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
/**
 * Who is away from a game is kept in memory. These tests pin when the server
 * forgets it: the periodic clean-up, a seat that was given up, and a restart.
 */
import { createServer } from 'node:http';
import { config } from '../../src/server/config';
import { getMetricsService } from '../../src/server/services/MetricsService';
import { logger } from '../../src/server/utils/logger';
import { webSocketConnectionsGauge } from '../../src/server/utils/rulesParityMetrics';
import { type AuthenticatedSocket, WebSocketServer } from '../../src/server/websocket/server';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: () => null }));
jest.mock('../../src/server/cache/redis', () => ({
  getCacheService: () => null,
  getRedisClient: () => null,
}));

const CLEANUP_INTERVAL_MS = 5 * 60 * 1000;
const LOG_LINE = 'Cleaned up stale WebSocket state entries';
const WINDOW_MS = config.server.wsReconnectionTimeoutMs;

describe('WebSocketServer: forgetting who is away', () => {
  let server: WebSocketServer;
  let liveGames: Map<string, { players: { id: string; playerNumber: number; type: string }[] }>;
  let info: jest.SpyInstance;
  const room = { emit: jest.fn() };

  const socketOf = (userId: string, gameId: string) =>
    ({
      id: `socket-${userId}`,
      userId,
      username: userId,
      gameId,
      to: () => room,
    }) as unknown as AuthenticatedSocket;
  const disconnect = (userId: string, gameId: string) =>
    server['handleDisconnect'](socketOf(userId, gameId));
  const connectionsOf = (gameId: string) => server.getGameDiagnosticsForGame(gameId).connections;
  const kindOf = (gameId: string, userId: string) =>
    server.getPlayerConnectionStateSnapshotForTesting(gameId, userId)?.kind;
  const cleanUps = () =>
    info.mock.calls.filter(([line]) => line === LOG_LINE).map(([, facts]) => facts);

  beforeEach(() => {
    jest.useFakeTimers();
    room.emit.mockClear();
    info = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    server = new WebSocketServer(createServer());
    const people = ['ann', 'ben'].map((id, i) => ({ id, playerNumber: i + 1, type: 'human' }));
    liveGames = new Map(['kept', 'gone'].map((id) => [id, { players: people }]));
    const sessionOf = (id: string) => {
      const game = liveGames.get(id);
      return game && { getGameState: () => ({ ...game, gameStatus: 'active', spectators: [] }) };
    };
    const sessions = server['sessionManager'];
    jest.spyOn(sessions, 'getSession').mockImplementation(sessionOf as never);
    jest.spyOn(sessions, 'hasSession').mockImplementation((id) => liveGames.has(id));
    jest
      .spyOn(server['matchmakingService'], 'removeFromQueue')
      .mockResolvedValue(undefined as never);
  });

  afterEach(async () => {
    await server.shutdown().catch(() => undefined);
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('drops players and running windows of games that are no longer open', () => {
    // Their windows would end after the clean-up and then look for the game.
    jest.advanceTimersByTime(CLEANUP_INTERVAL_MS - WINDOW_MS / 2);
    disconnect('ann', 'kept');
    disconnect('ann', 'gone');
    disconnect('ben', 'gone');
    const lock = jest.spyOn(server['sessionManager'], 'withGameLock').mockResolvedValue(undefined);
    liveGames.delete('gone');

    jest.advanceTimersByTime(WINDOW_MS / 2);

    expect(connectionsOf('gone')).toEqual({});
    expect(kindOf('kept', 'ann')).toBe('disconnected_pending_reconnect');
    expect(cleanUps()).toEqual([
      {
        cleanedConnectionStates: 2,
        cleanedPendingReconnections: 2,
        remainingConnectionStates: 1,
        remainingPendingReconnections: 1,
      },
    ]);

    // Only the window of the game that is still open runs out.
    jest.advanceTimersByTime(WINDOW_MS);
    expect(lock.mock.calls.map(([gameId]) => gameId)).toEqual(['kept']);
    expect(kindOf('kept', 'ann')).toBe('disconnected_expired');
  });

  it('says nothing while every game is still open', () => {
    jest.advanceTimersByTime(CLEANUP_INTERVAL_MS - WINDOW_MS / 2);
    disconnect('ann', 'kept');
    jest.advanceTimersByTime(WINDOW_MS / 2);

    expect(kindOf('kept', 'ann')).toBe('disconnected_pending_reconnect');
    expect(cleanUps()).toEqual([]);
  });

  it('forgets a player who gave up the seat, and nobody else', async () => {
    jest
      .spyOn(server['sessionManager'], 'refreshSeatsAfterJoin')
      .mockImplementation((async (_id: string, _empty: boolean, revoke: () => Promise<void>) =>
        revoke()) as never);
    const lock = jest.spyOn(server['sessionManager'], 'withGameLock').mockResolvedValue(undefined);
    disconnect('ann', 'kept');
    disconnect('ben', 'kept');

    await server.refreshSeatsAfterLeave('kept', 'ann', false);

    expect(Object.keys(connectionsOf('kept'))).toEqual(['ben']);
    jest.advanceTimersByTime(WINDOW_MS);
    expect(lock).toHaveBeenCalledTimes(1);
    expect(kindOf('kept', 'ben')).toBe('disconnected_expired');
  });

  it('stops running windows at a restart and starts no new ones', async () => {
    const lock = jest.spyOn(server['sessionManager'], 'withGameLock').mockResolvedValue(undefined);
    const gauge = jest.spyOn(webSocketConnectionsGauge, 'dec');
    const metric = jest.spyOn(getMetricsService(), 'decWebSocketConnections');
    disconnect('ann', 'kept');
    expect(room.emit).toHaveBeenCalledTimes(1);

    const closing = server.shutdown().catch(() => undefined);
    disconnect('ben', 'kept');

    // The closed connection is still counted, but ben is not missing.
    expect(gauge).toHaveBeenCalledTimes(2);
    expect(metric).toHaveBeenCalledTimes(2);
    expect(room.emit).toHaveBeenCalledTimes(1);
    expect(server['matchmakingService'].removeFromQueue).toHaveBeenCalledTimes(1);
    expect(kindOf('kept', 'ben')).toBeUndefined();
    jest.advanceTimersByTime(CLEANUP_INTERVAL_MS + WINDOW_MS);
    expect(lock).not.toHaveBeenCalled();
    expect(cleanUps()).toEqual([]);
    await closing;
    expect(connectionsOf('kept')).toEqual({});
  });
});
