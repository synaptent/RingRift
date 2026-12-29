import type { Prisma, PrismaClient } from '@prisma/client';
import { setTimeout as delay } from 'node:timers/promises';

function rolledBackForConflict(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false;
  if ('code' in error && error.code === 'P2034') return true;
  // Prisma's pg adapter can surface a PostgreSQL 40001 at COMMIT as a
  // raw driver error, with no Prisma error code. Do not match messages.
  if (!('name' in error) || error.name !== 'DriverAdapterError' || !('cause' in error))
    return false;
  const cause = error.cause;
  return (
    typeof cause === 'object' &&
    cause !== null &&
    'kind' in cause &&
    cause.kind === 'TransactionWriteConflict'
  );
}

/** Clashes come in bursts when several games save at once, so allow about
 * 0.6 to 1.3 seconds of growing, randomised waits before giving up. */
const MAX_ATTEMPTS = 8;

/** Every turn stores the whole game. After some 1,400 steps on a large board
 * that is about 10 MB, and one save can take longer than Prisma's default limit
 * of 5 seconds. Without more time, such a game could neither go on nor end. */
const TIMEOUT_MS = 30_000;

/** How long a turn may wait for a free database connection. Prisma's default of
 * 2 seconds is short when many games save at once, and giving up stops the game. */
const MAX_WAIT_MS = 15_000;

async function retryRolledBack<T>(run: () => Promise<T>): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await run();
    } catch (error) {
      if (attempt >= MAX_ATTEMPTS || !rolledBackForConflict(error)) throw error;
      const wait = 10 * 2 ** (attempt - 1);
      await delay(wait / 2 + Math.random() * (wait / 2));
    }
  }
}

/** Only for callbacks whose effects are entirely in tx. Re-read every
 * precondition after a confirmed rollback. Never retry ambiguous failures. */
export async function serializableWrite<T>(
  db: PrismaClient,
  write: (tx: Prisma.TransactionClient) => Promise<T>
): Promise<T> {
  return retryRolledBack(() =>
    db.$transaction(write, { isolationLevel: 'Serializable', timeout: TIMEOUT_MS })
  );
}

/**
 * For writes that read and change one game and its moves, and nothing else that
 * other writes depend on.
 *
 * Serializable is wrong for these: PostgreSQL then tracks reads by index page, so
 * games whose rows merely lie near each other clash. With several games saving at
 * once, a save could lose every attempt, and its game stopped. Locking the game's
 * own row first makes writers of the same game wait for each other and leaves
 * other games alone. At Read Committed, everything `write` reads after that is
 * what the previous writer committed.
 *
 * The rules for the callback are those of serializableWrite: a deadlock is retried.
 */
export async function gameWrite<T>(
  db: PrismaClient,
  gameId: string,
  write: (tx: Prisma.TransactionClient) => Promise<T>
): Promise<T> {
  return retryRolledBack(() =>
    db.$transaction(
      async (tx) => {
        await tx.$queryRaw`SELECT "id" FROM "games" WHERE "id" = ${gameId} FOR UPDATE`;
        return write(tx);
      },
      { isolationLevel: 'ReadCommitted', timeout: TIMEOUT_MS, maxWait: MAX_WAIT_MS }
    )
  );
}
