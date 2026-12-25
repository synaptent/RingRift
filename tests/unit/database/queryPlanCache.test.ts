/** @jest-environment-options {"customExportConditions":["node","node-addons"]} */
// The real Prisma client must not keep the text of saved games in memory. It
// files cached query plans under the full query text, which holds the game.
import { PrismaClient } from '@prisma/client';
import { PrismaPg } from '@prisma/adapter-pg';
import {
  connectDatabase,
  disconnectDatabase,
  getDatabaseClient,
} from '../../../src/server/database/connection';

jest.mock('pg', () => ({
  __esModule: true,
  default: { Pool: jest.fn(() => ({ end: jest.fn() })) },
}));
jest.mock('@prisma/adapter-pg', () => ({
  PrismaPg: jest.fn(() => ({
    provider: 'postgres',
    adapterName: 'fake',
    connect: async () => ({
      provider: 'postgres',
      adapterName: 'fake',
      queryRaw: async () => ({ columnNames: [], columnTypes: [], rows: [] }),
      executeRaw: async () => 1,
      dispose: async () => undefined,
    }),
  })),
}));

const SAVED_GAME = 'the-whole-saved-game';

/** Save a game, and count the Map keys that kept its text. */
async function keptCopies(client: PrismaClient): Promise<number> {
  const set = jest.spyOn(Map.prototype, 'set');
  try {
    const { count } = await client.game.updateMany({
      where: { id: 'g' },
      data: { gameState: SAVED_GAME },
    });
    expect(count).toBe(1);
    return set.mock.calls.filter(([key]) => typeof key === 'string' && key.includes(SAVED_GAME))
      .length;
  } finally {
    set.mockRestore();
  }
}

it('keeps no copy of a saved game', async () => {
  const before = process.env.DATABASE_URL;
  process.env.DATABASE_URL = 'postgresql://fake';
  try {
    await connectDatabase();
    const client = getDatabaseClient();
    if (!client) throw new Error('not connected');
    expect(await keptCopies(client)).toBe(0);
  } finally {
    await disconnectDatabase();
    if (before === undefined) delete process.env.DATABASE_URL;
    else process.env.DATABASE_URL = before;
  }
});

// If this fails after a Prisma update, Prisma may no longer keep saved games,
// and connection.ts may not need to turn its plan cache off.
it('would keep one with the default settings', async () => {
  const client = new PrismaClient({ adapter: new PrismaPg({}) });
  try {
    expect(await keptCopies(client)).toBeGreaterThan(0);
  } finally {
    await client.$disconnect();
  }
});
