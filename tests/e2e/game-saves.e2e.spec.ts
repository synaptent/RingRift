import { randomUUID } from 'node:crypto';
import { expect, test } from '@playwright/test';
import type { PrismaClient } from '@prisma/client';
import {
  connectDatabase,
  disconnectDatabase,
  getDatabaseClient,
} from '../../src/server/database/connection';
import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import type { Move, Player } from '../../src/shared/types/game';

/**
 * How saved turns behave in a real PostgreSQL, which mocks cannot show.
 * No page is opened: this suite is where the tests have a database.
 */
test.describe('Saving turns', () => {
  const tag = randomUUID().slice(0, 8);
  const games: string[] = [];
  const users: string[] = [];
  let db: PrismaClient;

  test.beforeAll(async () => {
    await connectDatabase();
    db = getDatabaseClient() as PrismaClient;
  });

  test.afterAll(async () => {
    await db.game.deleteMany({ where: { id: { in: games } } }); // Their moves go with them.
    await db.user.deleteMany({ where: { id: { in: users } } });
    await disconnectDatabase();
  });

  async function newGame() {
    const name = `saves-${tag}-${users.length}-${randomUUID().slice(0, 4)}`;
    const { id: playerId } = await db.user.create({
      data: { email: `${name}@example.test`, username: name, passwordHash: 'none' },
    });
    users.push(playerId);
    const { id } = await db.game.create({
      data: {
        boardType: 'square8',
        maxPlayers: 2,
        isRated: false,
        timeControl: {},
        status: 'active',
        player1Id: playerId,
      },
    });
    games.push(id);
    const seats = [playerId, 'bot'].map((seat, i) => ({
      id: seat,
      username: seat,
      playerNumber: i + 1,
      type: i ? 'ai' : 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    })) as Player[];
    const clock = { type: 'rapid', initialTime: 600, increment: 0 } as const;
    let state = createInitialGameState(id, 'square8', seats, clock, false);

    /** The next turn of this game. `x` tells two versions of the same turn apart. */
    const turn = (x = 0) => {
      const moveNumber = state.moveHistory.length + 1;
      const move = {
        id: `m${moveNumber}`,
        type: 'place_ring',
        player: 1,
        to: { x, y: 0 },
        moveNumber,
        timestamp: new Date(0),
        thinkTime: 0,
      } as Move;
      const after = { ...state, moveHistory: [...state.moveHistory, move] };
      const rows = [{ gameId: id, playerId, moveNumber, move }];
      return {
        save: () => GamePersistenceService.commitTurn(id, rows, after, {}, []),
        done: () => {
          state = after;
        },
      };
    };
    const moves = () => db.move.findMany({ where: { gameId: id }, orderBy: { moveNumber: 'asc' } });
    return { turn, moves };
  }

  test('different games never make each other save again', async () => {
    const TURNS = 8;
    const all = await Promise.all(Array.from({ length: 12 }, newGame));
    const transaction = db.$transaction;
    let tries = 0;
    db.$transaction = ((...args: unknown[]) => {
      tries += 1;
      return Reflect.apply(transaction, db, args);
    }) as typeof db.$transaction;
    try {
      await Promise.all(
        all.map(async ({ turn }) => {
          for (let i = 0; i < TURNS; i += 1) {
            const next = turn();
            await next.save();
            next.done();
          }
        })
      );
    } finally {
      db.$transaction = transaction;
    }
    expect(tries).toBe(all.length * TURNS);
    for (const { moves } of all) {
      expect((await moves()).map((m) => m.moveNumber)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    }
  });

  test('two saves of the same turn store it once', async () => {
    const { turn, moves } = await newGame();
    const { save } = turn();
    await Promise.all([save(), save(), save()]);
    expect(await moves()).toHaveLength(1);
  });

  test('of two different versions of a turn, only one is stored', async () => {
    const { turn, moves } = await newGame();
    const results = await Promise.allSettled([turn(1).save(), turn(2).save()]);
    const refused = results.filter((r) => r.status === 'rejected');
    expect(refused).toHaveLength(1);
    expect(String(refused[0].reason)).toContain('Conflicting turn retry');
    const stored = await moves();
    expect(stored).toHaveLength(1);
    const winner = results.findIndex((r) => r.status === 'fulfilled') + 1;
    expect(stored[0].position).toMatchObject({ to: { x: winner, y: 0 } });
  });
});
