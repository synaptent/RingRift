/**
 * The in-memory chat/matchmaking/diagnostic rate-limit counter maps must drop
 * entries whose window has ended.
 */
jest.mock('../../src/server/cache/redis', () => ({
  getRedisClient: jest.fn(() => null),
}));
jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => null),
}));
jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn() },
}));

import * as wsServer from '../../src/server/websocket/server';

describe('WebSocket in-memory rate-limit counter sweep', () => {
  it('removes expired counters from all three maps and keeps live ones', () => {
    const { chat, matchmaking, diagnostic } = wsServer.__testInMemoryCounters;
    const now = 1_000_000;
    for (let i = 0; i < 50; i++) {
      chat.set(`chat:g:u${i}`, { count: 1, resetAt: now - 1 });
      matchmaking.set(`matchmaking:join:u${i}`, { count: 1, resetAt: now });
      diagnostic.set(`diagnostic:s${i}`, { count: 1, resetAt: now - 5 });
    }
    chat.set('chat:g:live', { count: 1, resetAt: now + 1000 });
    matchmaking.set('matchmaking:join:live', { count: 1, resetAt: now + 1000 });
    diagnostic.set('diagnostic:live', { count: 1, resetAt: now + 1000 });

    wsServer.sweepExpiredInMemoryRateLimitCounters(now);

    expect([...chat.keys()]).toEqual(['chat:g:live']);
    expect([...matchmaking.keys()]).toEqual(['matchmaking:join:live']);
    expect([...diagnostic.keys()]).toEqual(['diagnostic:live']);
    chat.clear();
    matchmaking.clear();
    diagnostic.clear();
  });
});
