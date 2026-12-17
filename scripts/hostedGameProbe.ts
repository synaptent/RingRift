/**
 * Used by verify-hosted-outage.ts --full-games. The caller starts a private
 * compiled host with its own credentials and a counting loopback AI proxy.
 * Exercise ordinary play, one host restart, and review. This is not a match
 * for ranking opponents. The human seat is a deliberately simple script.
 */
import assert from 'node:assert/strict';
import { randomBytes } from 'node:crypto';
import { Client } from 'pg';
import { io, type Socket } from 'socket.io-client';
import type { ClientToServerEvents, ServerToClientEvents } from '../src/shared/types/websocket';
import type { GameDetailsResponse, GameHistoryResponse } from '../src/client/services/api';
import { adaptHistoryToGameRecord } from '../src/client/services/ReplayService';
import { reconstructStateAtMove } from '../src/shared/engine/replayHelpers';
import { hashGameStateSHA256 } from '../src/shared/engine/core';

type PrivateHost = { origin: string; stop: () => Promise<void>; start: () => Promise<void> };
type Checkpoint = { actions: number; legal: string[]; phase: string; humanMs: number };
type Outcome = { winner: number; reason: string };
type Account = { accessToken: string; user: { id: string } };

function play(
  origin: string,
  account: Account,
  gameId: string,
  level: number,
  resume?: Checkpoint
) {
  const socket: Socket<ServerToClientEvents, ClientToServerEvents> = io(origin, {
    transports: ['websocket'],
    auth: { token: account.accessToken },
    reconnection: false,
    autoConnect: false,
  });
  return new Promise<Checkpoint | Outcome>((resolve, reject) => {
    let last = -1,
      first = true;
    let timer: ReturnType<typeof setTimeout>;
    function fail(e: unknown) {
      clearTimeout(timer);
      reject(e);
    }
    function reset() {
      clearTimeout(timer);
      timer = setTimeout(() => fail(Error('No progress for 70 seconds')), 70000);
    }
    function complete(result: Checkpoint | Outcome) {
      clearTimeout(timer);
      resolve(result);
    }
    socket.on('connect', () => socket.emit('join_game', { gameId }));
    socket.on('connect_error', fail);
    socket.on('disconnect', () => fail(Error('Lost game socket')));
    socket.on('game_error', () => fail(Error('Game host refused a request')));
    socket.on('player_choice_required', (choice) => {
      const selectedOption =
        ('segments' in choice ? choice.segments?.at(-1)?.optionId : undefined) ??
        choice.options.at(-1);
      if (selectedOption == null) return fail(Error('Empty host decision'));
      socket.emit('player_choice_response', {
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption,
      });
    });
    socket.on('game_state', ({ data }) => {
      try {
        const { gameState: state, validMoves } = data;
        const actions = state.moveHistory.length;
        const ai = state.players.find((p) => p.type === 'ai');
        const human = state.players.find((p) => p.id === account.user.id);
        assert(human && ai);
        assert.equal(ai.timeRemaining, 600000);
        assert.equal(ai.aiDifficulty, level);
        assert.equal(ai.aiProfile?.mode, 'service');
        assert(!data.meta?.aiFallback, 'Unexpected downgrade request');
        assert(actions < 600, 'Probe action cap reached');
        if (actions !== last) reset();
        if (state.gameStatus !== 'active') return;
        const legal = validMoves.map((m) => m.id).sort();
        const point = { actions, legal, phase: state.currentPhase, humanMs: human.timeRemaining };
        if (first && resume) {
          assert.equal(actions, resume.actions);
          assert.equal(point.phase, resume.phase);
          assert.equal(human.playerNumber, state.currentPlayer);
          assert.deepEqual(legal, resume.legal);
          assert(point.humanMs <= resume.humanMs, 'Human gained time on restart');
        }
        first = false;
        if (human.playerNumber !== state.currentPlayer || !legal.length || actions === last) return;
        if (!resume && actions >= 20) return complete(point);
        last = actions;
        const opts = validMoves.filter(
          (m) => m.type !== 'swap_sides' && m.type !== 'skip_placement'
        );
        const chosen =
          opts.find((m) => m.type === 'overtaking_capture') ??
          opts[(actions * 127 + 41) % opts.length] ??
          validMoves[0];
        assert(chosen?.id);
        socket.emit('player_move_by_id', { gameId, moveId: chosen.id });
      } catch (e) {
        fail(e);
      }
    });
    socket.on('game_over', ({ data }) => {
      const { winner, reason } = data.gameResult;
      if (
        !winner ||
        !['ring_elimination', 'territory_control', 'last_player_standing'].includes(reason)
      )
        return fail(Error('Unexpected terminal result: ' + reason));
      complete({ winner, reason });
    });
    reset();
    socket.connect();
  }).finally(() => socket.close());
}

export async function verifyHostedPlay(
  app: PrivateHost,
  svc: {
    DATABASE_URL: string;
    completed: () => number;
    choiceCalls: () => number;
    failedCalls: () => number;
    observeMoves: (check: (reply: Record<string, unknown>) => void) => void;
  },
  board: 'hex8' | 'square8',
  level: 2 | 3 | 7
) {
  const url = new URL(svc.DATABASE_URL);
  assert.equal(process.env.NODE_ENV, 'test');
  assert(
    url.hostname === '127.0.0.1' &&
      /^\/ringrift_test_\w+$/.test(url.pathname) &&
      !url.search &&
      !url.hash
  );
  assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(app.origin));
  const start = svc.completed(),
    choices = svc.choiceCalls(),
    failures = svc.failedCalls();
  const engine = level === 7 ? 'mcts' : 'heuristic';
  const timings: number[] = [];
  svc.observeMoves((reply) => {
    // These three specific selections all use a non-neural evaluator.
    assert.equal(reply.difficulty, level);
    assert.equal(reply.ai_type, engine);
    assert.equal(reply.use_neural_net, false);
    assert(reply.move && !reply.fallback_reason && !reply.fallback_used && !reply.model_id);
    const ms = reply.thinking_time_ms;
    assert(typeof ms === 'number' && Number.isSafeInteger(ms) && ms >= 0);
    timings.push(ms);
  });
  async function api<T>(path: string, account?: Account, data?: unknown): Promise<T> {
    const response = await fetch(app.origin + '/api/' + path, {
      method: data ? 'POST' : 'GET',
      redirect: 'error',
      signal: AbortSignal.timeout(15000),
      headers: {
        'content-type': 'application/json',
        ...(account ? { authorization: 'Bearer ' + account.accessToken } : {}),
      },
      ...(data ? { body: JSON.stringify(data) } : {}),
    });
    assert(response.ok, 'Unexpected HTTP ' + response.status + ' on ' + path.split('/')[0]);
    const json: unknown = await response.json();
    assert(json && typeof json === 'object' && 'data' in json, 'Missing response body');
    return json.data as T;
  }
  const slug = randomBytes(6).toString('hex'),
    password = 'Rr1!' + randomBytes(10).toString('hex');
  const account = await api<Account>('auth/register', undefined, {
    username: 'probe' + slug,
    email: slug + '@example.invalid',
    password,
    confirmPassword: password,
  });
  const { game } = await api<{ game: { id: string; status: string; isRated: boolean } }>(
    'games',
    account,
    {
      boardType: board,
      maxPlayers: 2,
      isRated: false,
      isPrivate: true,
      seed: 31214,
      timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      aiOpponents: { count: 1, difficulty: [level], mode: 'service' },
    }
  );
  assert.equal(game.isRated, false);
  assert.equal(game.status, 'active');
  const point = await play(app.origin, account, game.id, level);
  assert('actions' in point, 'Game ended before restart');
  await app.stop();
  await app.start();
  const result = await play(app.origin, account, game.id, level, point);
  assert('winner' in result);
  assert(svc.completed() > start, 'No AI moves observed');
  assert.equal(svc.failedCalls(), failures, 'Failed or mismatched service response');
  assert.equal(timings.length, svc.completed() - start, 'Incomplete response audit');
  const path = 'games/' + game.id;
  type Details = Omit<GameDetailsResponse, 'players'> & {
    player1: GameDetailsResponse['players'][number];
  };
  const details = (await api<{ game: Details }>(path, account)).game;
  const history = await api<GameHistoryResponse>(path + '/history', account);
  const { record } = adaptHistoryToGameRecord(history, {
    ...details,
    players: [{ ...details.player1, playerNumber: 1 }],
  });
  assert.equal(record.boardType, board);
  assert.equal(record.players[1]?.aiDifficulty, level);
  assert.equal(record.players[1]?.aiMode, 'service');
  assert.equal(record.moves.length, history.totalMoves);
  assert.equal(record.winner, result.winner);
  assert.equal(record.outcome, result.reason);
  const db = new Client({ connectionString: svc.DATABASE_URL });
  await db.connect();
  try {
    const saved = await db.query(
      'SELECT "gameState", "isRated", outcome, status FROM games WHERE id=$1',
      [game.id]
    );
    assert.equal(saved.rowCount, 1);
    const row = saved.rows[0];
    assert.equal(row.status, 'completed');
    assert.equal(row.isRated, false);
    assert.equal(row.outcome, result.reason);
    const snap = typeof row.gameState === 'string' ? JSON.parse(row.gameState) : row.gameState;
    const end = record.moves.length;
    assert.equal(snap._checkpoint, end);
    assert.equal(snap.winner, result.winner);
    assert.equal(snap.players[1].timeRemaining, 600000);
    const seen = new Map<number, string>();
    for (const at of [0, point.actions, end - 1, end, point.actions, 0, end]) {
      const state = reconstructStateAtMove(record, at);
      const hash = hashGameStateSHA256(state);
      if (seen.has(at)) assert.equal(hash, seen.get(at));
      seen.set(at, hash);
      assert.equal(state.gameStatus, at === end ? 'completed' : 'active');
      if (at === end) {
        assert.equal(state.winner, result.winner);
        assert.equal(hash, snap._stateHash);
      }
    }
    process.stdout.write(
      JSON.stringify({
        board,
        level,
        restarted: point.actions,
        legal: point.legal.length,
        actions: end,
        ...result,
        engine,
        serviceMoves: timings.length,
        thinkMs: timings.reduce((sum, n) => sum + n, 0),
        maxDecisionMs: Math.max(...timings),
        serviceChoices: svc.choiceCalls() - choices,
        aiMs: 600000,
        hash: seen.get(end),
      }) + '\n'
    );
  } finally {
    await db.end();
  }
}
