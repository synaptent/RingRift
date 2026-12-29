/**
 * Unit tests for database/serializableWrite.ts
 *
 * Pins the retry policy: up to eight attempts, only on a confirmed
 * serialization conflict (Prisma P2034 or a DriverAdapterError whose cause
 * kind is TransactionWriteConflict). Everything else is rethrown at once.
 * The waits are mocked, and their sizes are checked. What the row lock of
 * gameWrite does in PostgreSQL is tested in tests/e2e/game-saves.e2e.spec.ts.
 */

import type { Prisma, PrismaClient } from '@prisma/client';
import { setTimeout as delay } from 'node:timers/promises';
import { gameWrite, serializableWrite } from '../../../src/server/database/serializableWrite';

jest.mock('node:timers/promises', () => ({ setTimeout: jest.fn(async () => undefined) }));

type WriteFn = (tx: Prisma.TransactionClient) => Promise<string>;

function makeDb() {
  const $transaction = jest.fn();
  return { db: { $transaction } as unknown as PrismaClient, $transaction };
}

function conflict(): Error & { code: string } {
  return Object.assign(new Error('Transaction failed due to a write conflict'), {
    code: 'P2034',
  });
}

function driverError(cause?: unknown): Error {
  const err = new Error('driver adapter failure');
  err.name = 'DriverAdapterError';
  if (cause !== undefined) (err as Error & { cause?: unknown }).cause = cause;
  return err;
}

describe('serializableWrite', () => {
  const write: WriteFn = jest.fn(async () => 'ok');

  beforeEach(() => jest.mocked(delay).mockClear());

  it('returns the value after one call, with Serializable isolation and time for a long game', async () => {
    const { db, $transaction } = makeDb();
    $transaction.mockResolvedValueOnce('value');

    await expect(serializableWrite(db, write)).resolves.toBe('value');

    expect($transaction).toHaveBeenCalledTimes(1);
    expect($transaction).toHaveBeenCalledWith(write, {
      isolationLevel: 'Serializable',
      timeout: 30_000,
    });
  });

  it('retries P2034 twice and returns the value from the third attempt', async () => {
    const { db, $transaction } = makeDb();
    $transaction
      .mockRejectedValueOnce(conflict())
      .mockRejectedValueOnce(conflict())
      .mockResolvedValueOnce('third');

    await expect(serializableWrite(db, write)).resolves.toBe('third');

    expect($transaction).toHaveBeenCalledTimes(3);
  });

  it('gives up after eight P2034 failures and rethrows the last error', async () => {
    const { db, $transaction } = makeDb();
    const errors = Array.from({ length: 8 }, conflict);
    errors.forEach((error) => $transaction.mockRejectedValueOnce(error));
    $transaction.mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(errors[7]);

    expect($transaction).toHaveBeenCalledTimes(8);
    const waits = jest.mocked(delay).mock.calls.map(([ms]) => ms as number);
    expect(waits).toHaveLength(7);
    waits.forEach((ms, i) => {
      expect(ms).toBeGreaterThanOrEqual(5 * 2 ** i);
      expect(ms).toBeLessThanOrEqual(10 * 2 ** i);
    });
  });

  it('retries a DriverAdapterError whose cause kind is TransactionWriteConflict', async () => {
    const { db, $transaction } = makeDb();
    $transaction
      .mockRejectedValueOnce(driverError({ kind: 'TransactionWriteConflict' }))
      .mockResolvedValueOnce('recovered');

    await expect(serializableWrite(db, write)).resolves.toBe('recovered');

    expect($transaction).toHaveBeenCalledTimes(2);
  });

  it('rethrows a DriverAdapterError with a different cause kind at once', async () => {
    const { db, $transaction } = makeDb();
    const err = driverError({ kind: 'UniqueConstraintViolation' });
    $transaction.mockRejectedValueOnce(err).mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(err);

    expect($transaction).toHaveBeenCalledTimes(1);
  });

  it('rethrows a DriverAdapterError with no cause at once', async () => {
    const { db, $transaction } = makeDb();
    const err = driverError();
    $transaction.mockRejectedValueOnce(err).mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(err);

    expect($transaction).toHaveBeenCalledTimes(1);
  });

  it('does not match on the message: "serialization" without a code is rethrown at once', async () => {
    const { db, $transaction } = makeDb();
    const err = new Error('could not serialize access due to serialization failure');
    $transaction.mockRejectedValueOnce(err).mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(err);

    expect($transaction).toHaveBeenCalledTimes(1);
  });

  it('does not retry an error with the right kind but the wrong name', async () => {
    const { db, $transaction } = makeDb();
    const err = Object.assign(new Error('x'), { cause: { kind: 'TransactionWriteConflict' } });
    $transaction.mockRejectedValueOnce(err).mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(err);

    expect($transaction).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['null', null],
    ['a string', 'P2034'],
    ['a plain Error', new Error('boom')],
  ])('rethrows %s at once', async (_label, thrown) => {
    const { db, $transaction } = makeDb();
    $transaction.mockRejectedValueOnce(thrown).mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(thrown);

    expect($transaction).toHaveBeenCalledTimes(1);
  });

  it('passes the same write callback on every attempt', async () => {
    const { db, $transaction } = makeDb();
    $transaction
      .mockRejectedValueOnce(conflict())
      .mockRejectedValueOnce(driverError({ kind: 'TransactionWriteConflict' }))
      .mockResolvedValueOnce('done');

    await serializableWrite(db, write);

    expect($transaction).toHaveBeenCalledTimes(3);
    for (const call of $transaction.mock.calls) {
      expect(call[0]).toBe(write);
      expect(call[1]).toEqual({
        isolationLevel: 'Serializable',
        timeout: 30_000,
      });
    }
  });
});

describe('gameWrite', () => {
  it('locks the game before the callback runs, at Read Committed', async () => {
    const calls: string[] = [];
    const tx = {
      $queryRaw: jest.fn(async (sql: TemplateStringsArray, id: string) => {
        calls.push(`${sql.join('?')} ${id}`);
      }),
    };
    const { db, $transaction } = makeDb();
    $transaction.mockImplementation((run) => run(tx));

    const saved = gameWrite(db, 'g1', async (given) => {
      expect(given).toBe(tx);
      calls.push('write');
      return 'saved';
    });

    await expect(saved).resolves.toBe('saved');
    expect(calls).toEqual(['SELECT "id" FROM "games" WHERE "id" = ? FOR UPDATE g1', 'write']);
    expect($transaction).toHaveBeenCalledTimes(1);
    expect($transaction.mock.calls[0][1]).toEqual({
      isolationLevel: 'ReadCommitted',
      timeout: 30_000,
      maxWait: 15_000,
    });
  });

  it('locks again and re-runs the callback after a deadlock, and rethrows anything else', async () => {
    const tx = { $queryRaw: jest.fn(async () => []) };
    const { db, $transaction } = makeDb();
    $transaction.mockImplementation((run) => run(tx));
    const stale = new Error('Stale turn');
    const write = jest.fn().mockRejectedValueOnce(conflict()).mockRejectedValueOnce(stale);

    await expect(gameWrite(db, 'g1', write)).rejects.toBe(stale);

    expect(write).toHaveBeenCalledTimes(2);
    expect(tx.$queryRaw).toHaveBeenCalledTimes(2);
  });
});
