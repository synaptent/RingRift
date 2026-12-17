/**
 * Reproduce two hosted sessions racing over the same game. Use only a migrated
 * throwaway PostgreSQL instance. NODE_ENV=test disables automatic turn timers,
 * so the two shutdown balances below are injected, in milliseconds.
 * Run with node --import tsx scripts/verify-clock-recovery.ts.
 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { Server } from 'socket.io';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { GameSession } from '../src/server/game/GameSession';
import { GamePersistenceService } from '../src/server/services/GamePersistenceService';
import type { PythonRulesClient } from '../src/server/services/PythonRulesClient';

async function main() {
  const url = new URL(process.env.DATABASE_URL ?? '');
  assert(
    process.env.NODE_ENV === 'test' &&
      url.hostname === '127.0.0.1' &&
      url.pathname.startsWith('/ringrift_test_') &&
      !url.search
  );
  const db = await connectDatabase();
  const sessions: GameSession[] = [];
  const io = new Server();
  try {
    const player = async () => {
      const suffix = randomUUID().slice(0, 10);
      return db.user.create({
        data: {
          username: 'clock' + suffix,
          email: suffix + '@example.invalid',
          passwordHash: 'test-only-disabled',
        },
      });
    };
    const a = await player();
    const b = await player();
    for (const boardType of ['hex8', 'square8'] as const) {
      const game = await db.game.create({
        data: {
          boardType,
          maxPlayers: 2,
          isRated: false,
          player1Id: a.id,
          player2Id: b.id,
          status: 'active',
          timeControl: { type: 'rapid', initialTime: 300, increment: 0 },
          rngSeed: 14,
          gameState: { rulesOptions: { swapRuleEnabled: true } },
        },
      });
      const open = async () => {
        const session = new GameSession(game.id, io, {} as PythonRulesClient, new Map());
        sessions.push(session);
        await session.initialize();
        return session;
      };
      const read = async () => {
        const row = await db.game.findUniqueOrThrow({ where: { id: game.id } });
        return { ...row, snapshot: JSON.parse(String(row.gameState)) };
      };
      const play = async (s: GameSession) => {
        const placement = s
          .getValidMoves(1)
          .find((m) => m.type === 'place_ring' && m.placementCount === 1);
        assert(placement);
        await s.handlePlayerMoveById(
          { userId: a.id } as Parameters<GameSession['handlePlayerMoveById']>[0],
          placement.id
        );
      };
      const staleMove = await open();
      const staleFinish = await open();
      const original = staleMove.getGameState();
      const clock = (timeRemaining: number, checkpoint = 0) => ({
        playerId: a.id,
        playerNumber: 1,
        checkpoint,
        timeRemaining,
      });
      const writes = await Promise.allSettled(
        [290000, 280000].map((ms) =>
          GamePersistenceService.saveRestartClock(game.id, original, clock(ms))
        )
      );
      assert.equal(writes.filter((w) => w.status === 'fulfilled').length, 1);
      const balance = (await read()).snapshot._restartClock;
      assert([290000, 280000].includes(balance.timeRemaining));
      await GamePersistenceService.saveRestartClock(game.id, original, balance);
      const first = await open();
      assert.equal(first.getGameState().players[0].timeRemaining, balance.timeRemaining);
      await GamePersistenceService.saveRestartClock(
        game.id,
        first.getGameState(),
        clock(272000),
        balance
      );
      await assert.rejects(() => play(staleMove));
      await assert.rejects(() => staleFinish.handlePlayerResignationByUserId(a.id));
      await assert.rejects(() => play(first));
      const held = await read();
      assert.equal(held.status, 'active');
      assert.equal(held.snapshot._restartClock.timeRemaining, 272000);
      assert.equal(await db.move.count({ where: { gameId: game.id } }), 0);
      const resumed = await open();
      assert.deepEqual(
        resumed.getGameState().players.map((p) => p.timeRemaining),
        [272000, 300000]
      );
      await play(resumed);
      const stepped = await read();
      assert.equal(stepped.snapshot._restartClock, undefined);
      assert.equal(stepped.snapshot._checkpoint, 1);
      assert.equal(stepped.snapshot.players[0].timeRemaining, 272000);
      assert.equal(stepped.snapshot.rulesOptions.swapRuleEnabled, true);
      await assert.rejects(
        () => GamePersistenceService.saveRestartClock(game.id, original, clock(266000)),
        /stale/i
      );
      await GamePersistenceService.saveRestartClock(
        game.id,
        resumed.getGameState(),
        clock(263000, 1)
      );
      const final = await open();
      assert.equal(final.getGameState().players[0].timeRemaining, 263000);
      const result = await final.handlePlayerResignationByUserId(a.id);
      assert.equal(result?.winner, 2);
      const done = await read();
      assert.equal(done.status, 'completed');
      assert.equal(done.snapshot._restartClock, undefined);
      assert.equal(await db.move.count({ where: { gameId: game.id } }), 1);
      assert.equal(await db.ratingHistory.count({ where: { gameId: game.id } }), 0);
      const replay = await open();
      assert.deepEqual(
        replay.getGameState().players.map((p) => p.timeRemaining),
        [263000, 300000]
      );
      process.stdout.write(
        JSON.stringify({
          boardType,
          acceptedCompetingWrites: 1,
          staleWritesRejected: 4,
          moves: 1,
          finalMs: 263000,
        }) + '\n'
      );
    }
  } finally {
    for (const s of sessions) s.terminate();
    await disconnectDatabase();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
