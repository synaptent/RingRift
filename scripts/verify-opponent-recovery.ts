/**
 * Run via node --import tsx scripts/verify-opponent-recovery.ts on an isolated,
 * migrated loopback DB. Creates disposable users/games. Never contacts the AI service.
 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { Server } from 'socket.io';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { GameSession } from '../src/server/game/GameSession';
import { globalAIEngine } from '../src/server/game/ai/AIEngine';
import { gameRecordRepository } from '../src/server/services/GameRecordRepository';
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
  const io = new Server();
  const original = globalAIEngine.getAIMoveWithTelemetry;
  let session: GameSession | undefined;
  let serviceCalls = 0;
  globalAIEngine.getAIMoveWithTelemetry = async function (seat, state, ...rest) {
    if (this.getAIConfig(seat, state.id)?.mode === 'local_heuristic') {
      return original.call(this, seat, state, ...rest);
    }
    serviceCalls++;
    throw Object.assign(new Error('Injected service failure'), {
      aiErrorType: 'service_unavailable',
    });
  };
  try {
    const suffix = randomUUID().slice(0, 8);
    const host = await db.user.create({
      data: {
        username: 'host' + suffix,
        email: suffix + '@example.invalid',
        passwordHash: 'test-only-disabled',
      },
    });
    for (const boardType of ['hex8', 'square8'] as const) {
      const game = await db.game.create({
        data: {
          boardType,
          maxPlayers: 2,
          isRated: false,
          player1Id: host.id,
          status: 'active',
          timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
          rngSeed: 11,
          gameState: { aiOpponents: { count: 1, difficulty: [8] } },
        },
      });
      const open = async () => {
        session?.terminate();
        session = new GameSession(game.id, io, {} as PythonRulesClient, new Map());
        await session.initialize();
        return session;
      };
      const read = async () => {
        const row = await db.game.findUniqueOrThrow({ where: { id: game.id } });
        return JSON.parse(String(row.gameState));
      };
      const before = serviceCalls;
      const first = await open();
      for (let n = 0; n < 8 && first.getGameState().currentPlayer === 1; n++) {
        const move = first.getValidMoves(1)[0];
        await first.handlePlayerMoveById(
          { userId: host.id } as Parameters<GameSession['handlePlayerMoveById']>[0],
          move.id
        );
      }
      const checkpoint = first.getGameState().moveHistory.length;
      const initial = first.getAIFallbackMeta();
      assert(initial?.offerId);
      assert.deepEqual((await read())._pendingAI.offer, initial);
      const second = await open();
      assert.deepEqual(second.getAIFallbackMeta(), initial);
      await second.maybePerformAITurn();
      assert.equal(serviceCalls, before + 1);
      assert.equal(await second.respondToAIFallback('spectator', initial.offerId, 'local'), false);
      assert.equal(await second.respondToAIFallback(host.id, initial.offerId, 'retry'), true);
      const pending = (await read())._pendingAI;
      assert(pending.offer.offerId && pending.offer.offerId !== initial.offerId);
      assert.equal(serviceCalls, before + 2);
      assert.equal(await second.respondToAIFallback(host.id, initial.offerId, 'local'), false);
      assert.equal(second.getGameState().moveHistory.length, checkpoint);
      // Simulate delivery to two server instances. A crash immediately after
      // recording consent leaves no new move for the replacement host to replay.
      const outcomes = await Promise.allSettled(
        [0, 1].map(() => GamePersistenceService.saveOpponentDecision(game.id, pending, 'local'))
      );
      assert.equal(outcomes.filter((t) => t.status === 'fulfilled').length, 1);
      const third = await open();
      assert.equal(third.getAIFallbackMeta(), null);
      assert.equal(third.getGameState().moveHistory.length, checkpoint);
      assert.equal(third.getGameState().players[1].aiProfile?.mode, 'local_heuristic');
      await third.maybePerformAITurn();
      assert(!third.needsReload);
      const after = third.getGameState();
      assert.equal(after.currentPlayer, 1);
      assert(after.moveHistory.length > checkpoint);
      assert.equal(serviceCalls, before + 2);
      const saved = await read();
      assert.equal(saved._opponentChanges.length, 1);
      assert.equal(saved._opponentChanges[0].afterMove, checkpoint);
      assert.equal(saved._pendingAI, undefined);
      assert.equal(saved._checkpoint, after.moveHistory.length);
      assert.equal(await db.move.count({ where: { gameId: game.id } }), after.moveHistory.length);
      const fourth = await open();
      assert.equal(fourth.getGameState().players[1].aiProfile?.mode, 'local_heuristic');
      assert.equal(fourth.getGameState().moveHistory.length, after.moveHistory.length);
      const result = await fourth.handlePlayerResignationByUserId(host.id);
      assert.equal(result?.reason, 'resignation');
      const finalClocks = fourth.getGameState().players.map((p) => p.timeRemaining);
      const completed = await open();
      assert.deepEqual(completed.getFinalResult(), result);
      assert.deepEqual(
        completed.getGameState().players.map((p) => p.timeRemaining),
        finalClocks
      );
      assert.equal(completed.getGameState().moveHistory.length, after.moveHistory.length);
      assert.equal(completed.getGameState().gameStatus, 'completed');
      assert.equal(completed.getAIFallbackMeta(), null);
      assert.equal(serviceCalls, before + 2);
      const record = await gameRecordRepository.getGameRecord(game.id);
      assert(record);
      assert.equal(record.winner, 2);
      assert.equal(record.players[1].aiMode, 'local_heuristic');
      assert.equal(record.players[1].requestedDifficulty, 8);
      assert.equal(record.players[1].localAfterMove, checkpoint);
      assert.equal(record.metadata.eligibleForTraining, false);
      assert.equal(record.metadata.aiDifficulty, undefined);
      assert(record.metadata.tags.includes('local_opponent'));
      assert.equal(await db.ratingHistory.count({ where: { gameId: game.id } }), 0);
      if (process.argv.includes('--print-records'))
        process.stdout.write('RECORD ' + JSON.stringify(record) + '\n');
      process.stdout.write(
        JSON.stringify({
          boardType,
          checkpoint,
          after: after.moveHistory.length,
          acceptedResponses: 1,
          serviceCalls: serviceCalls - before,
        }) + '\n'
      );
    }
  } finally {
    session?.terminate();
    globalAIEngine.getAIMoveWithTelemetry = original;
    await disconnectDatabase();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
