/**
 * NODE_ENV=test node --import tsx scripts/verify-rating-recovery.ts
 * Only for disposable, migrated local databases named ringrift_test_*.
 * Creates synthetic games and users, with no external services or logins.
 */
import type { Prisma } from '@prisma/client';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { GamePersistenceService as games } from '../src/server/services/GamePersistenceService';
import { RatingService as ratings } from '../src/server/services/RatingService';
import type { GameResult } from '../src/shared/types/game';

async function main() {
  const url = new URL(process.env.DATABASE_URL ?? '');
  assert(
    process.env.NODE_ENV === 'test' &&
      url.hostname === '127.0.0.1' &&
      /^\/ringrift_test_[a-z0-9_]+$/.test(url.pathname) &&
      !url.search
  );
  const db = await connectDatabase();
  const apply = ratings.processGameResult;
  try {
    const suffix = randomUUID().slice(0, 8);
    const users = await Promise.all(
      ['p', 'q', 'r', 's'].map((prefix) =>
        db.user.create({
          data: {
            username: prefix + suffix,
            email: prefix + suffix + '@example.invalid',
            passwordHash: 'test-only-disabled',
          },
        })
      )
    );
    const [p, q, r, s] = users.map((u) => u.id);
    const seats = [p, q];
    const settings = {
      boardType: 'hex8',
      maxPlayers: 2,
      status: 'active',
      player1Id: p,
      player2Id: q,
      isRated: true,
      timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    } as const;
    const create = async (data: Partial<Prisma.GameUncheckedCreateInput> = {}) =>
      (await db.game.create({ data: { ...settings, ...data } })).id;
    const result: GameResult = {
      winner: 1,
      reason: 'resignation',
      finalScore: { territorySpaces: {}, ringsRemaining: {}, ringsEliminated: {} },
    };
    const history = (gameId: string) => db.ratingHistory.findMany({ where: { gameId } });
    const players = () =>
      db.user.findMany({
        where: { id: { in: seats } },
        orderBy: { id: 'asc' },
        select: { id: true, rating: true, gamesPlayed: true, gamesWon: true },
      });
    const report: Record<string, unknown> = { case: 'ratingRecovery' };

    // Simulate losing the worker just after the terminal row was committed.
    const lost = await create();
    ratings.processGameResult = async () => {
      throw new Error('injected worker interruption');
    };
    await games.finishGame(lost, p, undefined, result);
    ratings.processGameResult = apply;
    assert.equal((await db.game.findUniqueOrThrow({ where: { id: lost } })).status, 'completed');
    assert.equal((await history(lost)).length, 0);
    await games.finishGame(lost, p, undefined, result);
    report.recovered = (await history(lost)).length;
    // Repeated receipts must not reapply the same result.
    const once = await create();
    await games.finishGame(once, p, undefined, result);
    await Promise.all([1, 2].map(() => ratings.processGameResult(once, p, seats)));
    report.afterDuplicates = (await history(once)).length;

    const bad = await create();
    await games.finishGame(bad, null, undefined, {
      reason: 'timeout',
      finalScore: result.finalScore,
    });
    report.missingWinner = (await history(bad)).length;
    const ai = await create({
      maxPlayers: 3,
      gameState: { aiOpponents: { count: 1, difficulty: [2] } },
    });
    await games.finishGame(ai, p, undefined, result);
    report.mixedAI = (await history(ai)).length;
    const abandoned = await create();
    await games.finishGame(abandoned, null, undefined, {
      reason: 'abandonment',
      finalScore: result.finalScore,
    });
    report.allGone = (await history(abandoned)).length;
    const draw = await create();
    await games.finishGame(draw, null, undefined, {
      reason: 'draw',
      finalScore: result.finalScore,
    });
    report.draw = (await history(draw)).length;
    const ordinary = await create({ isRated: false });
    await games.finishGame(ordinary, p, undefined, result);
    report.unrated = (await history(ordinary)).length;
    const before = await players();
    const outsider = await create();
    await ratings.processGameResult(outsider, r, seats);
    report.unknownWinner = (await history(outsider)).length;
    process.stdout.write(JSON.stringify(report) + '\n');
    assert.deepEqual(report, {
      case: 'ratingRecovery',
      recovered: 2,
      afterDuplicates: 2,
      missingWinner: 0,
      mixedAI: 0,
      allGone: 0,
      draw: 2,
      unrated: 0,
      unknownWinner: 0,
    });
    assert.deepEqual(await players(), before);
    // Lose the first worker before it opens its transaction, then race
    // restart recovery against a duplicate client receipt and a second worker.
    const pending = await create();
    ratings.processGameResult = async () => {
      throw new Error('injected restart');
    };
    await games.finishGame(pending, p, undefined, result);
    ratings.processGameResult = apply;
    const countJobs = () => db.gameRatingJob.count({ where: { gameId: pending } });
    assert.equal(await countJobs(), 1);
    assert.deepEqual(await ratings.processGameResult(pending, q, seats), []);
    assert.deepEqual(await ratings.processGameResult(pending, p, [p, r]), []);
    assert.equal(await countJobs(), 1);
    // Only use the recovery sweep on an isolated queue owned by this script.
    assert.equal(await db.gameRatingJob.count(), 1);
    await Promise.all([
      ratings.retryPendingRatings(),
      ratings.retryPendingRatings(),
      games.finishGame(pending, p, undefined, result),
    ]);
    assert.equal(await countJobs(), 0);
    assert.equal((await history(pending)).length, 2);
    const after = await players();
    for (const [i, row] of after.entries()) {
      assert.equal(row.gamesPlayed, before[i].gamesPlayed + 1);
      assert.equal(row.gamesWon, before[i].gamesWon + Number(row.id === p));
    }
    // Concurrent games for one pair must read a consistent preceding rating.
    const contests = await Promise.all([create(), create()]);
    await Promise.all(contests.map((id) => games.finishGame(id, p, undefined, result)));
    const logs = await Promise.all(contests.map(history));
    const now = await players();
    for (const [i, row] of now.entries()) {
      const changes = logs.flat().filter((change) => change.userId === row.id);
      assert.equal(changes.length, 2);
      const first = changes.find((change) => change.oldRating === after[i].rating);
      const last = changes.find((change) => change.newRating === row.rating);
      assert(first && last && first.gameId !== last.gameId && first.newRating === last.oldRating);
      assert.equal(row.gamesPlayed, after[i].gamesPlayed + 2);
    }
    process.stdout.write(
      JSON.stringify({
        case: 'concurrency',
        restartRacers: 3,
        awardsPerSeat: 1,
        simultaneousGames: 2,
        historyContinuous: true,
      }) + '\n'
    );
    const multi = await create({ boardType: 'square8', maxPlayers: 4, player3Id: r, player4Id: s });
    await games.finishGame(multi, s, undefined, { ...result, winner: 4 });
    assert.equal((await history(multi)).length, 4);
  } finally {
    ratings.processGameResult = apply;
    await disconnectDatabase();
  }
}
main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
