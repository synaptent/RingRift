import { getRedisClient } from '../cache/redis';
import { logger } from '../utils/logger';

type Sender = { id: string; userId?: string | undefined };

const CHAT_RATE_LIMIT_WINDOW_SECONDS = 10;
const CHAT_RATE_LIMIT_MAX_MESSAGES = 20;

// Matchmaking rate limit: 5 join attempts per 60 seconds per user
const MATCHMAKING_RATE_LIMIT_WINDOW_SECONDS = 60;
const MATCHMAKING_RATE_LIMIT_MAX_ATTEMPTS = 5;

// Diagnostic ping rate limit: 60 pings per 10 seconds per socket
// Generous for load testing, but prevents abuse
const DIAGNOSTIC_RATE_LIMIT_WINDOW_SECONDS = 10;
const DIAGNOSTIC_RATE_LIMIT_MAX_PINGS = 60;

const MAX_IN_MEMORY_COUNTERS = 10_000;

type InMemoryRateLimitCounter = {
  count: number;
  resetAt: number;
};

const inMemoryChatCounters = new Map<string, InMemoryRateLimitCounter>();
const inMemoryMatchmakingCounters = new Map<string, InMemoryRateLimitCounter>();
const inMemoryDiagnosticCounters = new Map<string, InMemoryRateLimitCounter>();

/** Remove counters whose window has ended from all in-memory rate-limit maps. */
export function sweepExpiredInMemoryRateLimitCounters(now: number = Date.now()): void {
  for (const map of [
    inMemoryChatCounters,
    inMemoryMatchmakingCounters,
    inMemoryDiagnosticCounters,
  ]) {
    for (const [key, counter] of map) {
      if (counter.resetAt <= now) {
        map.delete(key);
      }
    }
  }
}

export const __testInMemoryCounters = {
  chat: inMemoryChatCounters,
  matchmaking: inMemoryMatchmakingCounters,
  diagnostic: inMemoryDiagnosticCounters,
};

// Preserve the original fixed window. Rejections never slide the deadline.
function withinWindow(
  counters: Map<string, InMemoryRateLimitCounter>,
  key: string,
  windowSeconds: number,
  limit: number
): boolean {
  const now = Date.now();
  const entry = counters.get(key);
  if (!entry || entry.resetAt <= now) {
    if (!entry && counters.size >= MAX_IN_MEMORY_COUNTERS) {
      for (const [k, counter] of counters) {
        if (counter.resetAt <= now) {
          counters.delete(k);
        }
      }
      if (counters.size >= MAX_IN_MEMORY_COUNTERS) {
        const oldestKey = counters.keys().next().value;
        if (oldestKey !== undefined) {
          counters.delete(oldestKey);
        }
      }
    }
    counters.set(key, { count: 1, resetAt: now + windowSeconds * 1000 });
    return true;
  }
  if (entry.count >= limit) return false;
  entry.count++;
  return true;
}

async function checkSharedWindow(
  label: 'Chat' | 'Matchmaking',
  counters: Map<string, InMemoryRateLimitCounter>,
  key: string,
  windowSeconds: number,
  limit: number,
  sender: Sender,
  gameId?: string
): Promise<boolean> {
  const context = { userId: sender.userId, key, ...(gameId === undefined ? {} : { gameId }) };
  try {
    const redis = getRedisClient();
    if (redis) {
      try {
        const count = await redis.incr(key);
        if (count === 1) await redis.expire(key, windowSeconds);
        if (count > limit) {
          try {
            if (typeof redis.ttl === 'function' && (await redis.ttl(key)) === -1) {
              await redis.expire(key, windowSeconds);
            }
          } catch {
            // Repairing a missing expiry is best effort. The refusal stands.
          }
          logger.warn(label + ' rate limit exceeded (redis)', { ...context, count });
          return false;
        }
        return true;
      } catch (error) {
        logger.warn(label + ' rate limiter Redis error, falling back to in-memory', {
          ...context,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }
    if (withinWindow(counters, key, windowSeconds, limit)) return true;
    logger.warn(label + ' rate limit exceeded (memory)', { ...context, count: limit + 1 });
    return false;
  } catch (error) {
    logger.warn(
      label === 'Chat'
        ? 'Chat rate limiter failure, allowing chat message'
        : 'Matchmaking rate limiter failure, allowing request',
      {
        ...context,
        error: error instanceof Error ? error.message : String(error),
      }
    );
    return true;
  }
}

export function checkChatRateLimit(socket: Sender, gameId: string) {
  return checkSharedWindow(
    'Chat',
    inMemoryChatCounters,
    `chat:${gameId}:${socket.userId || socket.id}`,
    CHAT_RATE_LIMIT_WINDOW_SECONDS,
    CHAT_RATE_LIMIT_MAX_MESSAGES,
    socket,
    gameId
  );
}

export function checkMatchmakingRateLimit(socket: Sender) {
  return checkSharedWindow(
    'Matchmaking',
    inMemoryMatchmakingCounters,
    `matchmaking:join:${socket.userId || socket.id}`,
    MATCHMAKING_RATE_LIMIT_WINDOW_SECONDS,
    MATCHMAKING_RATE_LIMIT_MAX_ATTEMPTS,
    socket
  );
}

export function checkDiagnosticRateLimit(socket: Sender): boolean {
  if (
    withinWindow(
      inMemoryDiagnosticCounters,
      `diagnostic:${socket.id}`,
      DIAGNOSTIC_RATE_LIMIT_WINDOW_SECONDS,
      DIAGNOSTIC_RATE_LIMIT_MAX_PINGS
    )
  )
    return true;
  logger.warn('Diagnostic ping rate limit exceeded', {
    socketId: socket.id,
    userId: socket.userId,
    count: DIAGNOSTIC_RATE_LIMIT_MAX_PINGS + 1,
  });
  return false;
}
