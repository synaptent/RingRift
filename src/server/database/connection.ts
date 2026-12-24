import { PrismaClient } from '@prisma/client';
import { PrismaPg } from '@prisma/adapter-pg';
import pg from 'pg';
import { logger } from '../utils/logger';
import { config } from '../config';

/**
 * Prisma event types for logging
 */
interface PrismaQueryEvent {
  timestamp: Date;
  query: string;
  params: string;
  duration: number;
  target: string;
}

interface PrismaLogEvent {
  timestamp: Date;
  message: string;
  target: string;
}

let prisma: PrismaClient | null = null;
let pgPool: pg.Pool | null = null;
let connectPromise: Promise<PrismaClient> | null = null;

async function closePoolBestEffort(pool: pg.Pool | null): Promise<void> {
  if (pool && typeof pool.end === 'function') {
    try {
      await pool.end();
    } catch (poolError) {
      logger.warn('Failed to close PostgreSQL pool cleanly:', poolError);
    }
  }
}

export const connectDatabase = async (): Promise<PrismaClient> => {
  if (prisma) {
    return prisma;
  }
  if (connectPromise) {
    return connectPromise;
  }

  connectPromise = (async (): Promise<PrismaClient> => {
    let createdPool: pg.Pool | null = null;
    let createdPrisma: PrismaClient | null = null;
    try {
      // Prisma 7: Use pg driver adapter for direct database connection.
      // The adapter replaces the old url-in-schema pattern.
      const connectionString = process.env.DATABASE_URL;
      if (!connectionString) {
        throw new Error('DATABASE_URL environment variable is required');
      }
      createdPool = new pg.Pool({ connectionString });
      const adapter = new PrismaPg(createdPool);

      createdPrisma = new PrismaClient({
        adapter,
        log: [
          {
            emit: 'event',
            level: 'query',
          },
          {
            emit: 'event',
            level: 'error',
          },
          {
            emit: 'event',
            level: 'info',
          },
          {
            emit: 'event',
            level: 'warn',
          },
        ],
        errorFormat: 'pretty',
        // Prisma files each cached plan under the full query text, and leaves
        // string values such as Game.gameState in it. The default of 1,000 plans
        // kept a whole saved game per move and could use up the server's memory.
        // (A documented option, but missing from the generated types.)
        ...({ queryPlanCacheMaxSize: 0 } as object),
      });

      // Log database queries in development
      // Note: $on events require Prisma log configuration which we set above
      if (config.isDevelopment) {
        // Type-safe event handling using Prisma's built-in event types
        const prismaWithEvents = createdPrisma as PrismaClient & {
          $on: (
            event: 'query' | 'error' | 'info' | 'warn',
            callback: (e: PrismaQueryEvent | PrismaLogEvent) => void
          ) => void;
        };

        prismaWithEvents.$on('query', (e: PrismaQueryEvent | PrismaLogEvent) => {
          const event = e as PrismaQueryEvent;
          logger.debug('Database Query:', {
            query: event.query,
            params: event.params,
            duration: `${event.duration}ms`,
          });
        });

        prismaWithEvents.$on('error', (e: PrismaQueryEvent | PrismaLogEvent) => {
          logger.error('Database Error:', e);
        });

        prismaWithEvents.$on('info', (e: PrismaQueryEvent | PrismaLogEvent) => {
          const event = e as PrismaLogEvent;
          logger.info('Database Info:', event.message);
        });

        prismaWithEvents.$on('warn', (e: PrismaQueryEvent | PrismaLogEvent) => {
          const event = e as PrismaLogEvent;
          logger.warn('Database Warning:', event.message);
        });
      }

      // Test the connection before publishing the singleton
      await createdPrisma.$connect();
      prisma = createdPrisma;
      pgPool = createdPool;
      logger.info('Database connected successfully');

      return prisma;
    } catch (error) {
      logger.error('Failed to connect to database:', error);
      prisma = null;
      pgPool = null;
      await closePoolBestEffort(createdPool);
      throw error;
    } finally {
      connectPromise = null;
    }
  })();

  return connectPromise;
};

export const getDatabaseClient = (): PrismaClient | null => {
  return prisma;
};

export const disconnectDatabase = async (): Promise<void> => {
  const client = prisma;
  const pool = pgPool;
  prisma = null;
  pgPool = null;
  if (client) {
    try {
      await client.$disconnect();
      logger.info('Database disconnected');
    } finally {
      await closePoolBestEffort(pool);
    }
  } else if (pool) {
    await closePoolBestEffort(pool);
  }
};

// Health check function
export const checkDatabaseHealth = async (): Promise<boolean> => {
  try {
    if (!prisma) {
      return false;
    }

    await prisma.$queryRaw`SELECT 1`;
    return true;
  } catch (error) {
    logger.error('Database health check failed:', error);
    return false;
  }
};

/**
 * Prisma transaction client type (excludes interactive transaction methods)
 */
export type TransactionClient = Omit<
  PrismaClient,
  '$connect' | '$disconnect' | '$on' | '$transaction' | '$extends'
>;

// Transaction wrapper
export const withTransaction = async <T>(
  callback: (tx: TransactionClient) => Promise<T>
): Promise<T> => {
  if (!prisma) {
    throw new Error('Database not connected');
  }

  return await prisma.$transaction(async (tx: TransactionClient) => {
    return await callback(tx);
  });
};

/**
 * Default timeout for database queries in milliseconds.
 * Can be overridden per-query.
 */
export const DEFAULT_DB_QUERY_TIMEOUT_MS = 5000;

/**
 * Wraps a database query promise with a timeout.
 * Returns null if the timeout is reached, otherwise returns the query result.
 *
 * @param queryPromise - The database query promise to wrap
 * @param timeoutMs - Timeout in milliseconds (defaults to DEFAULT_DB_QUERY_TIMEOUT_MS)
 * @returns The query result or null if timed out
 *
 * @example
 * const user = await withQueryTimeout(
 *   prisma.user.findUnique({ where: { id } }),
 *   3000
 * );
 * if (user === null) {
 *   // Handle timeout - could be actual null result or timeout
 *   // For nullable queries, consider using withQueryTimeoutStrict instead
 * }
 */
function normalizeQueryTimeoutMs(timeoutMs: number): number {
  return typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0
    ? timeoutMs
    : DEFAULT_DB_QUERY_TIMEOUT_MS;
}

export async function withQueryTimeout<T>(
  queryPromise: Promise<T>,
  timeoutMs: number = DEFAULT_DB_QUERY_TIMEOUT_MS
): Promise<T | null> {
  const effectiveTimeoutMs = normalizeQueryTimeoutMs(timeoutMs);
  // Prevent late query rejections after a timeout from becoming unhandled rejections.
  void queryPromise.catch(() => undefined);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<null>((resolve) => {
    timer = setTimeout(() => resolve(null), effectiveTimeoutMs);
  });
  try {
    return await Promise.race([queryPromise, timeoutPromise]);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Result type for strict timeout wrapper that distinguishes timeout from null results.
 */
export type QueryTimeoutResult<T> =
  | { success: true; data: T }
  | { success: false; reason: 'timeout' };

/**
 * Wraps a database query promise with a timeout, distinguishing between
 * timeout and actual null/undefined results from the query.
 *
 * @param queryPromise - The database query promise to wrap
 * @param timeoutMs - Timeout in milliseconds (defaults to DEFAULT_DB_QUERY_TIMEOUT_MS)
 * @returns QueryTimeoutResult indicating success with data or timeout failure
 *
 * @example
 * const result = await withQueryTimeoutStrict(
 *   prisma.user.findUnique({ where: { id } }),
 *   3000
 * );
 * if (!result.success) {
 *   // Definitely a timeout, not a null query result
 *   throw new Error('Database query timed out');
 * }
 * const user = result.data; // Could be null if user doesn't exist
 */
export async function withQueryTimeoutStrict<T>(
  queryPromise: Promise<T>,
  timeoutMs: number = DEFAULT_DB_QUERY_TIMEOUT_MS
): Promise<QueryTimeoutResult<T>> {
  const effectiveTimeoutMs = normalizeQueryTimeoutMs(timeoutMs);
  // Prevent late query rejections after a timeout from becoming unhandled rejections.
  void queryPromise.catch(() => undefined);
  const TIMEOUT_SENTINEL = Symbol('timeout');
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<typeof TIMEOUT_SENTINEL>((resolve) => {
    timer = setTimeout(() => resolve(TIMEOUT_SENTINEL), effectiveTimeoutMs);
  });

  let result: T | typeof TIMEOUT_SENTINEL;
  try {
    result = await Promise.race([queryPromise, timeoutPromise]);
  } finally {
    clearTimeout(timer);
  }

  if (result === TIMEOUT_SENTINEL) {
    return { success: false, reason: 'timeout' };
  }

  return { success: true, data: result as T };
}

// Graceful shutdown on process exit (not on signals - those are handled by index.ts)
// beforeExit fires when the Node.js event loop has no additional work to schedule
process.on('beforeExit', async () => {
  await disconnectDatabase();
});
