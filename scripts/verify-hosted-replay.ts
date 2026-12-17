/**
 * NODE_ENV=test node --import tsx scripts/verify-hosted-replay.ts
 * Two synthetic human seats, one deterministic game per board. Only for a
 * migrated disposable loopback ringrift_test_* DB. No AI service, login,
 * production game or network match. Test mode disables move clocks.
 * --expire-choices exercises real decision deadlines instead of replies.
 */
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { Server } from 'socket.io';
import { connectDatabase, disconnectDatabase } from '../src/server/database/connection';
import { GameSaveError } from '../src/server/game/GameSaveError';
import { GameSession } from '../src/server/game/GameSession';
import { GameSessionManager } from '../src/server/game/GameSessionManager';
import { gameRecordRepository } from '../src/server/services/GameRecordRepository';
import { reconstructStateAtMoveWithOptions } from '../src/shared/engine/replayHelpers';
import { fingerprintGameState } from '../src/shared/engine/core';
import type { GameState } from '../src/shared/types/game';

function position(state: GameState) {
  return {
    fingerprint: fingerprintGameState(state),
    rings: [...state.board.stacks]
      .map(([key, stack]) => [key, stack.rings] as const)
      .sort(([a], [b]) => a.localeCompare(b)),
    seats: state.players.map((p) => [p.playerNumber, p.username]),
    winner: state.winner ?? null,
  };
}

async function main() {
  const url = new URL(process.env.DATABASE_URL ?? '');
  assert(
    process.env.NODE_ENV === 'test' &&
      url.hostname === '127.0.0.1' &&
      /^\/ringrift_test_[a-z0-9_]+$/.test(url.pathname) &&
      !url.search
  );
  const db = await connectDatabase();
  const io = new Server();
  const manager = new GameSessionManager(io, new Map());
  let session: GameSession | undefined;
  try {
    const suffix = randomUUID().slice(0, 8);
    const [a, b] = await Promise.all(
      ['A', 'B'].map((k) =>
        db.user.create({
          data: {
            username: k + suffix,
            email: k + suffix + '@example.invalid',
            passwordHash: 'test-disabled',
          },
        })
      )
    );
    for (const boardType of ['hex8', 'square8'] as const) {
      const game = await db.game.create({
        data: {
          boardType,
          player1Id: a.id,
          player2Id: b.id,
          isRated: true,
          maxPlayers: 2,
          allowSpectators: false,
          status: 'waiting',
          timeControl: { type: 'rapid', initialTime: 600, increment: 5 },
          rngSeed: 712,
          gameState: { rulesOptions: { swapRuleEnabled: true } },
        },
      });
      let choices = 0;
      const open = async () => {
        session?.terminate();
        manager.removeSession(game.id);
        session = await manager.withGameLock(game.id, () => manager.getOrCreateSession(game.id));
        if (!process.argv.includes('--expire-choices')) {
          const handler = session.getInteractionHandler();
          const announce = handler.onBeforeChoice;
          handler.onBeforeChoice = async (choice) => {
            await announce?.(choice);
            // Answer the real pending prompt after its registration microtask.
            setImmediate(() => {
              const segment = 'segments' in choice ? choice.segments?.at(-1)?.optionId : undefined;
              assert(
                handler.handleChoiceResponse({
                  choiceId: choice.id,
                  playerNumber: choice.playerNumber,
                  choiceType: choice.type,
                  selectedOption: segment ?? choice.options.at(-1),
                }),
                'Host refused the offered decision'
              );
              choices++;
            });
          };
        }
        return session;
      };
      let host = await open();
      // Simulate a second host losing its lease and retaining the opening.
      // Its later resignation must not overwrite the first committed move.
      const secondManager = new GameSessionManager(io, new Map());
      const stale = await secondManager.getOrCreateSession(game.id);
      secondManager.stopCleanupInterval();
      const verified = new Map<number, ReturnType<typeof position>>();
      const reopened: number[] = [];
      let seed = 712;
      let swapped = false;
      let chain = false;
      for (let k = 0; k < 600; k++) {
        const state = host.getGameState();
        const n = state.moveHistory.length;
        verified.set(n, position(state));
        if (state.gameStatus !== 'active') break;
        const actor = state.players.find((p) => p.playerNumber === state.currentPlayer);
        assert(actor);
        const list = host.getValidMoves(state.currentPlayer);
        assert(list.length, 'No actions at ' + n);
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        const choice = list.find((m) => m.type === 'swap_sides') ?? list[seed % list.length];
        await manager.withGameLock(game.id, () =>
          host.handlePlayerMoveById(
            { userId: actor.id } as Parameters<GameSession['handlePlayerMoveById']>[0],
            choice.id
          )
        );
        const after = host.getGameState();
        assert(after.moveHistory.length > n, 'Move made no progress');
        if (n === 0) {
          try {
            await assert.rejects(stale.handlePlayerResignationByUserId(a.id), GameSaveError);
            const durable = await db.game.findUniqueOrThrow({ where: { id: game.id } });
            assert.equal(durable.status, 'active');
            assert.equal(await db.ratingHistory.count({ where: { gameId: game.id } }), 0);
          } finally {
            stale.terminate();
            secondManager.removeSession(game.id);
          }
        }
        if (choice.type === 'swap_sides') swapped = true;
        if (
          n === 0 ||
          choice.type === 'swap_sides' ||
          (!chain && after.currentPhase === 'chain_capture') ||
          k === 38
        ) {
          if (after.currentPhase === 'chain_capture') chain = true;
          reopened.push(after.moveHistory.length);
          host = await open();
          assert.deepEqual(position(host.getGameState()), position(after));
        }
      }
      const end = host.getGameState();
      const result = host.getFinalResult();
      assert.equal(end.gameStatus, 'completed');
      assert(result);
      assert(swapped, 'The game must include an actual swap.');
      const record = await gameRecordRepository.getGameRecord(game.id);
      assert(record);
      assert.equal(record.totalMoves, end.moveHistory.length);
      assert.equal(record.winner, result.winner);
      assert.equal(record.outcome, result.reason);
      assert.deepEqual(record.finalScore, result.finalScore);
      assert.equal(record.metadata.eligibleForTraining, false);
      const loaded = await open();
      assert.deepEqual(loaded.getFinalResult(), result);
      assert.deepEqual(position(loaded.getGameState()), position(end));
      assert.equal(await db.gameRatingJob.count({ where: { gameId: game.id } }), 0);
      assert.equal(await db.ratingHistory.count({ where: { gameId: game.id } }), 2);
      let checks = 0;
      const final = reconstructStateAtMoveWithOptions(record, record.totalMoves, {
        onBeforeMove: (state, i) => {
          if (verified.has(i)) {
            assert.deepEqual(position(state), verified.get(i), 'Hosted checkpoint ' + i);
            checks++;
          }
        },
      });
      assert.deepEqual(position(final), position(end));
      assert.equal(checks + 1, verified.size);
      process.stdout.write(
        JSON.stringify({
          boardType,
          moves: record.totalMoves,
          verified: verified.size,
          choices,
          reopened,
          swapped,
          reason: result.reason,
          winner: result.winner,
          ratings: 2,
        }) + '\n'
      );
    }
  } finally {
    session?.terminate();
    manager.stopCleanupInterval();
    await disconnectDatabase();
  }
}
main()
  .then(() => process.exit(0))
  .catch((error) => {
    console.error(error);
    process.exit(1);
  });
