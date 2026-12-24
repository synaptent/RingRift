import { DataRetentionService } from '../../../src/server/services/DataRetentionService';
import { deletedAccountData } from '../../../src/server/utils/deletedUsers';
import { logger } from '../../../src/server/utils/logger';

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
}));

type Row = Record<string, unknown>;
type Tables = Record<
  | 'user'
  | 'move'
  | 'game'
  | 'chatMessage'
  | 'rematchRequest'
  | 'ratingHistory'
  | 'matchmakingQueue'
  | 'matchmakingMetrics'
  | 'refreshToken',
  Row[]
>;

const DAY = 24 * 60 * 60 * 1000;
const daysAgo = (days: number) => new Date(Date.now() - days * DAY);

/** A small stand-in for the database, with its foreign keys and transactions. */
function database(initial: Partial<Tables>, failOn?: { table: keyof Tables; userId: string }) {
  let tables: Tables = {
    user: [],
    move: [],
    game: [],
    chatMessage: [],
    rematchRequest: [],
    ratingHistory: [],
    matchmakingQueue: [],
    matchmakingMetrics: [],
    refreshToken: [],
    ...initial,
  };
  const matches = (row: Row, where: Row): boolean =>
    Object.entries(where).every(([key, want]) => {
      if (key === 'NOT') return !matches(row, want as Row);
      if (want === null || typeof want !== 'object') return row[key] === want;
      const { not, lt } = want as { not?: null; lt?: Date };
      if (not === null && row[key] === null) return false;
      return lt === undefined || (row[key] as Date) < lt;
    });
  const pick = (name: keyof Tables, where: Row) => tables[name].filter((r) => matches(r, where));
  const table = (name: keyof Tables) => ({
    findMany: async ({ where }: { where: Row }) => pick(name, where).map((r) => ({ id: r.id })),
    findFirst: async ({ where }: { where: Row }) => pick(name, where)[0] ?? null,
    updateMany: async ({ where, data }: { where: Row; data: Row }) => {
      const rows = pick(name, where);
      tables[name] = tables[name].map((r) => (rows.includes(r) ? { ...r, ...data } : r));
      return { count: rows.length };
    },
    deleteMany: async ({ where }: { where: Row }) => {
      if (name === failOn?.table && Object.values(where).includes(failOn.userId))
        throw new Error('connection lost');
      const rows = pick(name, where);
      tables[name] = tables[name].filter((r) => !rows.includes(r));
      return { count: rows.length };
    },
    delete: async ({ where }: { where: { id: string } }) => {
      const blocked =
        tables.move.some((r) => r.playerId === where.id) ||
        tables.chatMessage.some((r) => r.userId === where.id) ||
        tables.rematchRequest.some((r) => r.requesterId === where.id);
      if (blocked) throw new Error('Foreign key constraint violated');
      tables.user = tables.user.filter((r) => r.id !== where.id);
      tables.game = tables.game.map((g) =>
        Object.fromEntries(
          Object.entries(g).map(([k, v]) => [k, k !== 'id' && v === where.id ? null : v])
        )
      );
    },
  });
  const client = Object.fromEntries(
    (Object.keys(tables) as (keyof Tables)[]).map((name) => [name, table(name)])
  );
  const prisma = {
    ...client,
    $transaction: async <T>(work: (tx: typeof client) => Promise<T>) => {
      const before = structuredClone(tables);
      try {
        return await work(client);
      } catch (error) {
        tables = before;
        throw error;
      }
    },
  };
  const service = new DataRetentionService(prisma as never, { deletedUserRetentionDays: 30 });
  return {
    service,
    tables: () => tables,
    user: (id: string) => tables.user.find((u) => u.id === id),
  };
}

const live = (id: string) => ({
  id,
  email: `${id}@test.example`,
  username: id,
  passwordHash: `hash of ${id}`,
  role: 'USER',
  rating: 1430,
  gamesPlayed: 12,
  gamesWon: 7,
  emailVerified: true,
  isActive: true,
  lastLoginAt: daysAgo(100),
  verificationToken: null,
  verificationTokenExpires: null,
  verificationEmailSentAt: daysAgo(200),
  passwordResetToken: null,
  passwordResetExpires: null,
  createdAt: daysAgo(200),
  deletedAt: null as Date | null,
});
const deleted = (id: string, days: number) => {
  const { email, username } = deletedAccountData(id);
  return { ...live(id), email, username, isActive: false, deletedAt: daysAgo(days) };
};
/** One row in every other table for each of these accounts, all in the same game. */
const belongings = (...ids: string[]) => ({
  chatMessage: ids.map((id) => ({ id: `chat-${id}`, gameId: 'g1', userId: id })),
  rematchRequest: ids.map((id) => ({ id: `rematch-${id}`, gameId: 'g1', requesterId: id })),
  ratingHistory: ids.map((id) => ({ id: `rating-${id}`, gameId: 'g1', userId: id })),
  matchmakingQueue: ids.map((id) => ({ id: `queue-${id}`, userId: id })),
  matchmakingMetrics: ids.map((id) => ({ id: `metrics-${id}`, userId: id, rating: 1430 })),
  refreshToken: ids.map((id) => ({ id: `token-${id}`, userId: id })),
});

describe('removing deleted accounts for good', () => {
  beforeEach(() => jest.clearAllMocks());

  it('keeps an empty, anonymous record of an account with moves', async () => {
    const account = deleted('alice-0001', 31);
    const move = { id: 'm1', gameId: 'g1', playerId: 'alice-0001' };
    const game = {
      id: 'g1',
      player1Id: 'alice-0001',
      player2Id: 'bob-0002',
      winnerId: 'alice-0001',
    };
    const db = database({
      user: [account, live('bob-0002')],
      move: [move],
      game: [game],
      ...belongings('alice-0001', 'bob-0002'),
    });

    expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

    expect(db.user('alice-0001')).toEqual({
      id: 'alice-0001',
      email: account.email,
      username: account.username,
      isActive: false,
      createdAt: account.createdAt,
      deletedAt: account.deletedAt,
      passwordHash: '',
      role: 'USER',
      rating: 1200,
      gamesPlayed: 0,
      gamesWon: 0,
      emailVerified: false,
      lastLoginAt: null,
      verificationToken: null,
      verificationTokenExpires: null,
      verificationEmailSentAt: null,
      passwordResetToken: null,
      passwordResetExpires: null,
    });
    expect(db.tables()).toMatchObject({
      move: [move],
      game: [game],
      // Only the other player's own rows are left.
      ...belongings('bob-0002'),
    });
  });

  it('removes an account without moves and leaves the game to the other player', async () => {
    const bob = live('bob-0002');
    const db = database({
      user: [deleted('alice-0001', 31), bob],
      move: [{ id: 'm1', gameId: 'g1', playerId: 'bob-0002' }],
      game: [{ id: 'g1', player1Id: 'alice-0001', player2Id: 'bob-0002', winnerId: 'bob-0002' }],
      ...belongings('alice-0001', 'bob-0002'),
    });

    expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

    expect(db.tables()).toEqual({
      user: [bob],
      move: [{ id: 'm1', gameId: 'g1', playerId: 'bob-0002' }],
      game: [{ id: 'g1', player1Id: null, player2Id: 'bob-0002', winnerId: 'bob-0002' }],
      // Only the other player's own rows are left.
      ...belongings('bob-0002'),
    });
  });

  it('leaves live accounts and recently deleted ones alone', async () => {
    const db = database({
      user: [live('bob-0002'), deleted('carol-0003', 29)],
      ...belongings('carol-0003'),
    });
    const before = structuredClone(db.tables());

    expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

    expect(db.tables()).toEqual(before);
  });

  it('leaves an account alone that stops being deleted while others are handled', async () => {
    const db = database({ user: [deleted('alice-0001', 31)], ...belongings('alice-0001') });
    const run = db.service.hardDeleteExpiredUsers();
    db.tables().user[0].deletedAt = null;

    expect(await run).toBe(0);

    expect(db.user('alice-0001')?.passwordHash).toBe('hash of alice-0001');
    expect(db.tables().chatMessage).toHaveLength(1);
  });

  it('goes on after an account that fails, and tries that one again on the next run', async () => {
    const ids = ['alice-0001', 'bob-0002', 'carol-0003'];
    const failOn = { table: 'refreshToken' as const, userId: 'bob-0002' };
    const db = database(
      { user: ids.map((id) => deleted(id, 31)), ...belongings('bob-0002') },
      failOn
    );
    const bob = structuredClone(db.user('bob-0002'));

    expect(await db.service.hardDeleteExpiredUsers()).toBe(2);

    // Nothing of the failed account is half done.
    expect(db.tables().user).toEqual([bob]);
    expect(db.tables().chatMessage).toHaveLength(1);
    expect(logger.error).toHaveBeenCalledTimes(1);
    expect(logger.error).toHaveBeenCalledWith('Could not remove a deleted account', {
      userId: 'bob-0002',
      error: 'connection lost',
    });

    failOn.userId = '';
    expect(await db.service.hardDeleteExpiredUsers()).toBe(1);
    expect(db.tables().user).toEqual([]);
  });

  it('changes nothing on a second run', async () => {
    const db = database({
      user: [deleted('alice-0001', 31), deleted('bob-0002', 31)],
      move: [{ id: 'm1', gameId: 'g1', playerId: 'alice-0001' }],
    });
    expect(await db.service.hardDeleteExpiredUsers()).toBe(1);
    expect(logger.info).toHaveBeenCalledTimes(1);
    const before = db.tables();

    expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

    // The same objects: not even written again.
    expect(db.tables().user[0]).toBe(before.user[0]);
    expect(logger.info).toHaveBeenCalledTimes(1);
  });
});
