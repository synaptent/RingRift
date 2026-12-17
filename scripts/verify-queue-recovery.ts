/**
 * NODE_ENV=test node --import tsx scripts/verify-queue-recovery.ts
 * Disposable migrated test DB only. Drives real tickets with synthetic sockets.
 */
import { randomUUID } from 'node:crypto';
import assert from 'node:assert/strict';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { PersistentMatchmakingService } from '../src/server/services/PersistentMatchmakingService';
import type { WebSocketServer } from '../src/server/websocket/server';

async function main() {
  const url = new URL(process.env.DATABASE_URL ?? '');
  assert(
    process.env.NODE_ENV === 'test' &&
      url.hostname === '127.0.0.1' &&
      /^\/ringrift_test_[a-z0-9_]+$/.test(url.pathname) &&
      !url.search
  );
  const db = await connectDatabase();
  const suffix = randomUUID().slice(0, 8);
  const [a, b] = await Promise.all(
    ['a', 'b'].map(async (prefix) => {
      const user = await db.user.create({
        data: {
          username: prefix + suffix,
          email: prefix + suffix + '@example.invalid',
          passwordHash: 'test-only',
        },
      });
      return user.id;
    })
  );
  const active = new Map([
    ['left', a],
    ['right', b],
    ['other-tab', a],
  ]);
  const events: Array<{
    event: string;
    id: string;
    target: string | undefined;
    gameId: string | undefined;
  }> = [];
  const sockets = {
    getConnectedUsers: () => [...active.values()],
    getSocketIdForUser: (id: string) => (id === a ? 'other-tab' : 'right'),
    hasLiveSocket: (id: string, socket: string) => active.get(socket) === id,
    sendToUser: (id: string, event: string, data: { gameId?: string }, target?: string) =>
      events.push({ id, event, target, gameId: data.gameId }),
  };
  const q = new PersistentMatchmakingService(sockets as unknown as WebSocketServer);
  const join = (id: string, tab: string, min = 600) =>
    q.addToQueue(
      id,
      tab,
      {
        boardType: 'hex8',
        ratingRange: { min: 1000, max: 1400 },
        timeControl: { min, max: 900 },
      },
      1200
    );
  const users = { in: [a, b] };
  const rows = (status: 'searching' | 'matched' | 'cancelled') =>
    db.matchmakingQueue.findMany({ where: { userId: users, status } });
  const countGames = () => db.game.count({ where: { player1Id: users, player2Id: users } });
  try {
    const first = await join(a, 'left');
    assert(first);
    const metric = await db.matchmakingMetrics.findFirstOrThrow({ where: { ticketId: first } });
    assert.equal(metric.outcome, null, 'A search is not yet a match');
    await q.removeFromQueue(a, 'other-tab', 'cancelled_disconnect');
    assert.equal(q.getQueueStats().queueSize, 1, 'Wrong socket cancelled search');
    await q.removeFromQueue(a, 'left');
    await join(a, 'left');
    await q.removeFromQueue(a, 'left', 'cancelled_disconnect');
    assert.equal((await rows('cancelled')).length, 2);
    for (let i = 1; i <= 2; i++) {
      await join(a, 'left');
      await join(b, 'right', 300);
      assert.equal(await countGames(), i, 'Unexpected number of games');
      assert.equal((await rows('matched')).length, i * 2);
      assert.equal((await rows('searching')).length, 0);
      assert.equal(q.getQueueStats().queueSize, 0);
    }
    const found = events.filter((e) => e.event === 'match-found');
    assert.equal(found.length, 4);
    assert(
      events.every((e) => e.target === (e.id === a ? 'left' : 'right')),
      'Wrong destination tab'
    );
    const ids = new Set(found.map((e) => e.gameId));
    assert.equal(ids.size, 2);
    for (const id of ids) {
      assert(id);
      const game = await db.game.findUniqueOrThrow({ where: { id } });
      assert.equal((game.timeControl as { initialTime: number }).initialTime, 600);
      const pair = (await rows('matched')).filter((row) => row.gameId === id);
      assert.equal(pair.length, 2);
      assert.equal(pair[0].matchedWithId, pair[1].id);
      assert.equal(pair[1].matchedWithId, pair[0].id);
    }
    // Simulate another worker claiming a ticket before this host pairs it.
    const stale = await join(a, 'left');
    assert(stale);
    await db.matchmakingQueue.update({ where: { ticketId: stale }, data: { status: 'cancelled' } });
    await join(b, 'right', 300);
    assert.equal(await countGames(), 2);
    assert.equal((await rows('searching')).length, 1);
    assert.equal(q.getQueueStats().queueSize, 1);
    await q.removeFromQueue(b, 'right');
    const queueSize = (await rows('searching')).length;
    assert.equal(queueSize, 0);
    process.stdout.write(
      JSON.stringify({
        case: 'queue',
        cancellationsBeforePairing: 2,
        pairedGames: ids.size,
        matchNotices: found.length,
        initialSeconds: 600,
        wrongSocketCancellations: 0,
        staleMatches: 0,
        queueSize,
      }) + '\n'
    );
  } finally {
    await q.shutdown();
    await disconnectDatabase();
  }
}
main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
