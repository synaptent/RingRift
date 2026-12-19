/**
 * Unit tests for database/serializableWrite.ts
 *
 * Pins the retry policy: up to three attempts, only on a confirmed
 * serialization conflict (Prisma P2034 or a DriverAdapterError whose cause
 * kind is TransactionWriteConflict). Everything else is rethrown at once.
 * Real timers are used; the backoff delays are only 10 ms and 20 ms.
 */

import type { Prisma, PrismaClient } from '@prisma/client';
import { serializableWrite } from '../../../src/server/database/serializableWrite';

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

  it('returns the value after one call, using Serializable isolation', async () => {
    const { db, $transaction } = makeDb();
    $transaction.mockResolvedValueOnce('value');

    await expect(serializableWrite(db, write)).resolves.toBe('value');

    expect($transaction).toHaveBeenCalledTimes(1);
    expect($transaction).toHaveBeenCalledWith(write, { isolationLevel: 'Serializable' });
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

  it('gives up after three P2034 failures and rethrows the third error', async () => {
    const { db, $transaction } = makeDb();
    const errors = [conflict(), conflict(), conflict()];
    $transaction
      .mockRejectedValueOnce(errors[0])
      .mockRejectedValueOnce(errors[1])
      .mockRejectedValueOnce(errors[2])
      .mockResolvedValue('never reached');

    await expect(serializableWrite(db, write)).rejects.toBe(errors[2]);

    expect($transaction).toHaveBeenCalledTimes(3);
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
      expect(call[1]).toEqual({ isolationLevel: 'Serializable' });
    }
  });
});
