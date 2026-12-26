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

/** Only for callbacks whose effects are entirely in tx. Re-read every
 * precondition after a confirmed rollback. Never retry ambiguous failures. */
export async function serializableWrite<T>(
  db: PrismaClient,
  write: (tx: Prisma.TransactionClient) => Promise<T>
): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await db.$transaction(write, {
        isolationLevel: 'Serializable',
        timeout: TIMEOUT_MS,
      });
    } catch (error) {
      if (attempt >= MAX_ATTEMPTS || !rolledBackForConflict(error)) throw error;
      const wait = 10 * 2 ** (attempt - 1);
      await delay(wait / 2 + Math.random() * (wait / 2));
    }
  }
}
