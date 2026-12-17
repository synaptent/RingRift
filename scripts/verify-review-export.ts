/**
 * NODE_ENV=test node --import tsx scripts/verify-review-export.ts
 * Synthetic rows in a disposable migrated database. No game data is sent
 * anywhere. Never run a retention command as part of this check.
 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { gameRecordRepository as repo } from '../src/server/services/GameRecordRepository';

async function main() {
  const url = new URL(process.env.DATABASE_URL ?? '');
  assert(
    process.env.NODE_ENV === 'test' &&
      url.hostname === '127.0.0.1' &&
      /^\/ringrift_test_[a-z0-9_]+$/.test(url.pathname) &&
      !url.search
  );
  const db = await connectDatabase();
  try {
    const tag = randomUUID();
    const fromDate = new Date();
    const owner = async (k: string) =>
      db.user.create({
        data: {
          username: k + tag.slice(0, 9),
          email: k + tag + '@example.invalid',
          passwordHash: 'test-disabled',
        },
      });
    const a = await owner('A'),
      b = await owner('B'),
      c = await owner('C');
    const create = (
      n: number,
      human: number,
      source: string,
      winner: number | null,
      allowSpectators = true
    ) =>
      db.game.create({
        data: {
          status: 'completed',
          boardType: n === 2 ? 'hex8' : 'square8',
          maxPlayers: n,
          allowSpectators,
          isRated: false,
          timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
          player1Id: a.id,
          player2Id: human > 1 ? b.id : null,
          player3Id: human > 2 ? c.id : null,
          winnerId: winner === 1 ? a.id : null,
          finalState: winner ? { winner } : {},
          gameState: {},
          outcome: winner === null ? 'draw' : 'resignation',
          recordMetadata: {
            source,
            recordVersion: '1.0.0',
            createdAt: fromDate.toISOString(),
            tags: [tag, 'review'],
            eligibleForTraining: false,
          },
          startedAt: fromDate,
          endedAt: new Date(),
        },
      });
    await create(2, 2, 'online_game', 1);
    await create(3, 3, 'online_game', 1);
    await create(2, 1, 'human_vs_ai', 2, false);
    await create(3, 3, 'human_vs_ai', 1);
    await create(4, 2, 'manual_import', 1);
    const bot = await create(2, 1, 'human_vs_ai', 2);
    const human = await create(3, 2, 'human_vs_ai', 1);
    const draw = await create(4, 3, 'human_vs_ai', null);
    const filter = { playerId: a.id, tags: [tag, 'review'] };
    const stats = await repo.getHumanVsAiStats(fromDate);
    const output = [];
    for await (const line of repo.exportHumanVsAiGamesAsJsonl(filter))
      output.push(JSON.parse(line));
    const counts = {
      total: await repo.countGameRecords(filter),
      imports: await repo.countGameRecords({ ...filter, source: 'manual_import' }),
      unmatched: await repo.countGameRecords({ ...filter, tags: [tag, 'absent'] }),
      review: await repo.countHumanVsAiGames(filter),
      other: await repo.countHumanVsAiGames({ ...filter, playerId: c.id }),
      exported: output.length,
      humanWins: stats.humanWins,
      aiWins: stats.aiWins,
      draws: stats.draws,
    };
    process.stdout.write(JSON.stringify({ case: 'review', ...counts }) + '\n');
    assert.deepEqual(counts, {
      total: 8,
      imports: 1,
      unmatched: 0,
      review: 3,
      other: 1,
      exported: 3,
      humanWins: 1,
      aiWins: 1,
      draws: 1,
    });
    assert.equal(stats.totalGames, 3);
    assert.deepEqual(output.map((r) => r.id).sort(), [bot.id, human.id, draw.id].sort());
    assert(output.every((r) => r.metadata.eligibleForTraining === false));
    assert(!JSON.stringify(output).includes(a.username));
    assert(
      output.every((r) =>
        r.players.every((p: { ratingBefore?: number }) => p.ratingBefore === undefined)
      )
    );
    const list = await repo.listGameRecords(filter);
    assert.equal(list.find((x) => x.id === bot.id)?.winner, 2);
    assert.equal(list.find((x) => x.id === human.id)?.winner, 1);
    assert.equal(list.find((x) => x.id === draw.id)?.winner, null);
  } finally {
    await disconnectDatabase();
  }
}
main()
  .then(() => process.exit(0))
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
