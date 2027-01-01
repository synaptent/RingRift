import { ZodError } from 'zod';
import { WebSocketPayloadSchemas } from '../../../shared/validation/websocketSchemas';
import { getDatabaseClient } from '../../database/connection';
import type { PersistentMatchmakingService } from '../../services/PersistentMatchmakingService';
import { logger } from '../../utils/logger';
import { checkMatchmakingRateLimit } from '../rateLimits';
import type { AuthenticatedSocket } from '../server';
import { emitError, rejectInvalidPayload } from '../socketErrors';

const DB_QUERY_TIMEOUT_MS = 5000;

/** The player's rating, or the default one (1200) if the database is slow or unavailable. */
async function ratingOf(userId: string): Promise<number> {
  // Get user rating from database with timeout protection.
  // Falls back to default rating (1200) if DB is slow or unavailable.
  const prisma = getDatabaseClient();
  let rating = 1200; // Default rating

  if (prisma) {
    const DB_QUERY_TIMED_OUT = Symbol('db_query_timed_out');
    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
    try {
      const timeoutPromise = new Promise<typeof DB_QUERY_TIMED_OUT>((resolve) => {
        timeoutHandle = setTimeout(() => resolve(DB_QUERY_TIMED_OUT), DB_QUERY_TIMEOUT_MS);
      });
      const queryPromise = prisma.user.findUnique({
        where: { id: userId },
        select: { rating: true },
      });

      const user = await Promise.race([queryPromise, timeoutPromise]);
      if (user === DB_QUERY_TIMED_OUT) {
        logger.warn('Matchmaking DB query timed out, using default rating', {
          userId: userId,
          timeoutMs: DB_QUERY_TIMEOUT_MS,
        });
      } else if (typeof user?.rating === 'number' && Number.isFinite(user.rating)) {
        rating = user.rating;
      }
    } catch (dbError) {
      logger.warn('Matchmaking DB query failed, using default rating', {
        userId: userId,
        error: dbError instanceof Error ? dbError.message : String(dbError),
      });
    } finally {
      if (timeoutHandle !== undefined) {
        clearTimeout(timeoutHandle);
      }
    }
  }
  return rating;
}

/** Entering and leaving the queue for an online game. */
export function registerMatchmakingHandlers(
  socket: AuthenticatedSocket,
  queue: PersistentMatchmakingService
): void {
  // A leave can arrive while the rating query is pending.
  let searchRequest = 0;
  socket.on('matchmaking:join', async (data: unknown) => {
    try {
      const payload = WebSocketPayloadSchemas['matchmaking:join'].parse(data);
      const request = ++searchRequest;

      if (!socket.userId) {
        emitError(
          socket,
          'ACCESS_DENIED',
          'Authentication required to join matchmaking',
          'matchmaking:join'
        );
        return;
      }

      // Rate limit matchmaking join attempts to prevent queue flooding
      const allowed = await checkMatchmakingRateLimit(socket);
      if (!allowed) {
        emitError(
          socket,
          'RATE_LIMITED',
          'Too many matchmaking attempts. Please wait before trying again.',
          'matchmaking:join'
        );
        return;
      }

      const rating = await ratingOf(socket.userId);
      if (request !== searchRequest || socket.connected === false) return;
      await queue.addToQueue(socket.userId, socket.id, payload.preferences, rating);

      logger.info('User joined matchmaking queue', {
        userId: socket.userId,
        preferences: payload.preferences,
      });
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'matchmaking:join', error);
        return;
      }

      logger.error('Failed to join matchmaking queue', {
        userId: socket.userId,
        error: error instanceof Error ? error.message : String(error),
      });
      emitError(socket, 'INTERNAL_ERROR', 'Failed to join matchmaking queue', 'matchmaking:join');
    }
  });

  socket.on('matchmaking:leave', async () => {
    if (socket.userId) {
      searchRequest++;
      try {
        await queue.removeFromQueue(socket.userId, socket.id);
      } catch (error) {
        logger.warn('Queue cancellation failed', { error });
        emitError(
          socket,
          'INTERNAL_ERROR',
          'Queue cancellation could not be confirmed.',
          'matchmaking:leave'
        );
        return;
      }
      logger.info('User left matchmaking queue', { userId: socket.userId });
    }
  });
}
