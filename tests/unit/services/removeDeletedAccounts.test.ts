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
      if (key === 'OR') return (want as Row[]).some((one) => matches(row, one));
      if (want === null || typeof want !== 'object') return row[key] === want;
      const { not, lt, in: list } = want as { not?: null; lt?: Date; in?: unknown[] };
      if (list) return list.includes(row[key]);
      if (not === null && row[key] === null) return false;
      return lt === undefined || (row[key] as Date) < lt;
    });
  const pick = (name: keyof Tables, where: Row) => tables[name].filter((r) => matches(r, where));
  const table = (name: keyof Tables) => ({
    findMany: async ({ where }: { where: Row }) => pick(name, where).map((r) => ({ id: r.id })),
    findFirst: async ({ where }: { where: Row }) => pick(name, where)[0] ?? null,
    findUniqueOrThrow: async ({ where }: { where: Row }) => pick(name, where)[0],
    update: async ({ where, data }: { where: Row; data: Row }) => {
      tables[name] = tables[name].map((r) => (r.id === where.id ? { ...r, ...data } : r));
    },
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
  const client = {
    ...Object.fromEntries(
      (Object.keys(tables) as (keyof Tables)[]).map((name) => [name, table(name)])
    ),
    game: {
      ...table('game'),
      findMany: async ({ where }: { where: Row }) =>
        pick('game', where).map((g) => {
          const account = (id: unknown) => tables.user.find((u) => u.id === id) ?? null;
          const [player1, player2] = [account(g.player1Id), account(g.player2Id)];
          const { id, player1Id, player2Id } = g;
          return { id, player1Id, player2Id, player1, player2, player3: null, player4: null };
        }),
      update: async ({ where, data }: { where: Row; data: Row }) => {
        tables.game = tables.game.map((g) => (g.id === where.id ? { ...g, ...data } : g));
      },
    },
    // The one raw query: the finished games of an account.
    $queryRaw: async (_sql: TemplateStringsArray, userId: string) =>
      tables.game.filter(
        (g) =>
          !['waiting', 'active', 'paused'].includes(g.status as string) &&
          [g.player1Id, g.player2Id, g.player3Id, g.player4Id].includes(userId)
      ),
  };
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

  describe('names in saved games', () => {
    const saved = (...players: [id: string, username: string][]) => ({
      board: { size: 8 },
      players: players.map(([id, username], i) => ({ id, username, playerNumber: i + 1 })),
      moveHistory: [],
    });
    const game = (id: string, status: string, state: ReturnType<typeof saved>) => ({
      id,
      status,
      player1Id: 'alice-0001',
      player2Id: 'bob-0002',
      gameState: JSON.stringify(state),
      finalState: state,
      updatedAt: daysAgo(40),
    });
    const accounts = () => [deleted('alice-0001', 31), live('bob-0002')];
    const move = { id: 'm1', gameId: 'g1', playerId: 'alice-0001' };

    it.each([
      ['removed completely', []],
      ['kept for its moves', [move]],
    ])('replaces the name of an account that is %s, and nothing else', async (_, moves) => {
      // Bob now has the name Alice had. In g2 they have swapped seats.
      const g1 = game('g1', 'completed', saved(['alice-0001', 'Alice'], ['bob-0002', 'Alice']));
      const g2 = game('g2', 'finished', saved(['bob-0002', 'Alice'], ['alice-0001', 'Old name']));
      const others = { ...g1, id: 'g3', player1Id: 'carol-0003' };
      const db = database({ user: accounts(), move: moves, game: [g1, g2, others] });

      await db.service.hardDeleteExpiredUsers();

      const after1 = saved(['alice-0001', 'Deleted Player'], ['bob-0002', 'Alice']);
      const after2 = saved(['bob-0002', 'Alice'], ['alice-0001', 'Deleted Player']);
      const player1Id = moves.length ? 'alice-0001' : null;
      expect(db.tables().game).toEqual([
        { ...g1, player1Id, gameState: JSON.stringify(after1), finalState: after1 },
        { ...g2, player1Id, gameState: JSON.stringify(after2), finalState: after2 },
        others,
      ]);
    });

    it('leaves a game under way alone and finishes the job after it has ended', async () => {
      const state = saved(['alice-0001', 'Alice'], ['bob-0002', 'Bob']);
      const db = database({ user: accounts(), game: [game('g1', 'active', state)] });
      const before = structuredClone(db.tables().game);

      expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

      // The account is empty, but keeps its seat.
      expect(db.tables().game).toEqual(before);
      expect(db.user('alice-0001')).toMatchObject({ passwordHash: '!', rating: 1200 });

      db.tables().game[0].status = 'completed';
      expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

      expect(db.user('alice-0001')).toBeUndefined();
      expect(JSON.stringify(db.tables().game)).not.toContain('Alice');
      expect(db.tables().game[0].player1Id).toBeNull();
    });

    it.each(['active', 'paused'])(
      'closes a %s game that nobody else plays in, and replaces the name there',
      async (status) => {
        const state = saved(['alice-0001', 'Alice'], ['ai-g1-2', 'AI (Level 3)']);
        const g1 = { ...game('g1', status, state), player2Id: null, finalState: null };
        // Bob deleted his account as well, but only yesterday.
        const g2 = game('g2', status, saved(['alice-0001', 'Alice'], ['bob-0002', 'Bob']));
        const db = database({
          user: [deleted('alice-0001', 31), deleted('bob-0002', 1)],
          game: [g1, g2],
        });

        expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

        const closed = { status: 'abandoned', endedAt: expect.any(Date), player1Id: null };
        const after = saved(['alice-0001', 'Deleted Player'], ['bob-0002', 'Bob']);
        expect(db.tables().game).toEqual([
          { ...g1, ...closed, gameState: g1.gameState.replace('Alice', 'Deleted Player') },
          { ...g2, ...closed, gameState: JSON.stringify(after), finalState: after },
        ]);
      }
    );

    it('gives up the seats in waiting games', async () => {
      const empty = { gameState: '{}', finalState: null };
      const alone = { ...game('g1', 'waiting', saved()), ...empty, player2Id: null };
      const shared = { ...game('g2', 'waiting', saved()), ...empty };
      const db = database({
        user: [deleted('alice-0001', 31), live('bob-0002')],
        game: [alone, shared],
      });

      expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

      expect(db.tables().game).toEqual([
        expect.objectContaining({ id: 'g1', status: 'abandoned', player1Id: null }),
        // Bob is the host now.
        expect.objectContaining({
          id: 'g2',
          status: 'waiting',
          player1Id: 'bob-0002',
          player2Id: null,
        }),
      ]);
    });

    it('puts the names back if the account cannot be removed', async () => {
      const state = saved(['alice-0001', 'Alice'], ['bob-0002', 'Bob']);
      const db = database(
        { user: accounts(), game: [game('g1', 'completed', state)] },
        { table: 'refreshToken', userId: 'alice-0001' }
      );
      const before = structuredClone(db.tables());

      expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

      expect(db.tables()).toEqual(before);
    });

    it('clears everything else when a game cannot be read, and tries that game again', async () => {
      const state = saved(['alice-0001', 'Alice'], ['bob-0002', 'Bob']);
      const g1 = {
        ...game('g1', 'completed', state),
        gameState: '{"players":[{"username":"Alice"',
      };
      const g2 = game('g2', 'completed', state);
      const db = database({
        user: accounts(),
        game: [g1, g2],
        chatMessage: [{ id: 'c1', userId: 'alice-0001' }],
        ratingHistory: [{ id: 'r1', userId: 'alice-0001' }],
      });

      expect(await db.service.hardDeleteExpiredUsers()).toBe(0);

      expect(db.user('alice-0001')).toMatchObject({ passwordHash: '!', rating: 1200 });
      expect(db.tables()).toMatchObject({ chatMessage: [], ratingHistory: [] });
      // The readable half of the first game, and the second game, are done.
      const after = saved(['alice-0001', 'Deleted Player'], ['bob-0002', 'Bob']);
      expect(db.tables().game).toEqual([
        { ...g1, finalState: after },
        { ...g2, gameState: JSON.stringify(after), finalState: after },
      ]);
      const errors = jest.mocked(logger.error).mock.calls;
      expect(errors).toEqual([[expect.any(String), { gameId: 'g1' }]]);

      db.tables().game[0].gameState = JSON.stringify(state);
      expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

      expect(db.user('alice-0001')).toBeUndefined();
      expect(JSON.stringify(db.tables().game)).not.toContain('Alice');
    });

    it.each([[{}], ['{}'], [null], [{ players: [null] }]])(
      'accepts a game without saved names: %j',
      async (state) => {
        const g1 = { ...game('g1', 'abandoned', saved()), gameState: state, finalState: null };
        const db = database({ user: accounts(), game: [g1] });

        expect(await db.service.hardDeleteExpiredUsers()).toBe(1);

        expect(db.tables().game).toEqual([{ ...g1, player1Id: null }]);
      }
    );
  });
});
