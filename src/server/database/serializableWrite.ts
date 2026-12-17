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

/** Only for callbacks whose effects are entirely in tx. Re-read every
 * precondition after a confirmed rollback. Never retry ambiguous failures. */
export async function serializableWrite<T>(
  db: PrismaClient,
  write: (tx: Prisma.TransactionClient) => Promise<T>
): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await db.$transaction(write, { isolationLevel: 'Serializable' });
    } catch (error) {
      if (attempt >= 3 || !rolledBackForConflict(error)) throw error;
      await delay(10 * attempt);
    }
  }
}
