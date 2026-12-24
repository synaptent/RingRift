/**
 * The AI service refuses a move request while an earlier search for the same
 * seat is still finishing (for example while a network loads), or while it has
 * too many others. That used to count as an outage and reach the player as "not
 * answering". The game server asks again within the time a move is allowed.
 */
import { AxiosError, AxiosHeaders, type InternalAxiosRequestConfig } from 'axios';
import express from 'express';
import request from 'supertest';
import { sandboxHelperRoutes } from '../../../src/server/routes/game';
import { AIServiceClient, initAIServiceClient } from '../../../src/server/services/AIServiceClient';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { CanonicalReplayEngine } from '../../../src/shared/replay/CanonicalReplayEngine';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';
import { aiMoveTimeoutMs, expectedAIThinkMs } from '../../../src/shared/utils/aiTimeouts';

type Reply = { status: number; data: unknown; headers?: Record<string, string>; takes?: number };

const busy = (detail = 'ai_turn_in_progress', retryAfter: string | undefined = '1'): Reply => ({
  status: 503,
  data: { detail },
  ...(retryAfter && { headers: { 'retry-after': retryAfter } }),
});
const move: Reply = {
  status: 200,
  data: { move: { type: 'skip_placement', player: 1 }, difficulty: 5, ai_type: 'heuristic' },
};
const state = new CanonicalReplayEngine({
  gameId: 'busy-service',
  boardType: 'square8',
  numPlayers: 2,
  strictReplay: true,
}).getState();

/** A client whose service gives these replies in turn, then the last one for ever. */
function service(...replies: Reply[]) {
  const client = initAIServiceClient('http://ai.test');
  const start = performance.now();
  const requests: { at: number; body: string; timeout: number }[] = [];
  (client as any).client.defaults.adapter = async (sent: InternalAxiosRequestConfig) => {
    const reply = replies[Math.min(requests.length, replies.length - 1)];
    const { status, data, headers, takes } = reply;
    requests.push({
      at: Math.round(performance.now() - start),
      body: sent.data,
      timeout: sent.timeout ?? 0,
    });
    if (takes) await new Promise((done) => setTimeout(done, takes));
    const response = {
      status,
      data,
      statusText: '',
      headers: new AxiosHeaders(headers),
      config: sent,
    };
    if (status === 200) return response;
    throw new AxiosError('Request failed', undefined, sent, null, response);
  };
  return { client, requests };
}

const outcome = (promise: Promise<unknown>) => {
  const result: { value?: any; error?: any } = {};
  void promise.then(
    (value) => (result.value = value),
    (error) => (result.error = error)
  );
  return result;
};

describe('a busy AI service', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    AIServiceClient.resetMoveTrafficSnapshotForTest();
  });
  afterEach(() => {
    expect(AIServiceClient.getInFlightRequestsForTest()).toBe(0);
    expect(jest.getTimerCount()).toBe(0);
    jest.useRealTimers();
  });

  it.each(['ai_turn_in_progress', 'ai_capacity_exhausted'])(
    'is asked again until it takes the request (%s)',
    async (detail) => {
      const { client, requests } = service(busy(detail), busy(detail), busy(detail), move);
      const result = outcome(client.getAIMove(state, 1, 5));
      await jest.advanceTimersByTimeAsync(3000);
      expect(result.value).toEqual(move.data);
      expect(requests.map(({ at }) => at)).toEqual([0, 1000, 2000, 3000]);
      expect(new Set(requests.map(({ body }) => body)).size).toBe(1);
      // One move for the game, and no sign of an outage.
      expect(client.getCircuitBreakerStatus()).toMatchObject({ isOpen: false, failureCount: 0 });
      expect(AIServiceClient.getMoveTrafficSnapshotForTest()).toMatchObject({
        totalRequests: 1,
        successfulResponses: 1,
        erroredResponses: 0,
      });
      await jest.advanceTimersByTimeAsync(60_000);
      expect(requests).toHaveLength(4);
    }
  );

  it.each([
    ['0.25', 250],
    ['600', 2000],
    ['soon', 1000],
    ['', 1000],
  ])('waits as long as it asks for, but never long (Retry-After: %j)', async (header, wait) => {
    const { client, requests } = service(busy(undefined, header), move);
    outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(5000);
    expect(requests.map(({ at }) => at)).toEqual([0, wait]);
  });

  it.each([1, 5, 6, 7, 8, 9, 10])('gives up within the time allowed at level %i', async (level) => {
    const { client, requests } = service(busy());
    const allowed = aiMoveTimeoutMs(level, 30_000);
    const result = outcome(client.getAIMove(state, 1, level));
    await jest.advanceTimersByTimeAsync(allowed);
    expect(result.error).toMatchObject({
      code: 'AI_SERVICE_OVERLOADED',
      statusCode: 503,
      aiErrorType: 'overloaded',
    });
    const last = requests[requests.length - 1];
    expect(requests.length).toBeGreaterThan(10);
    // The last attempt still had time for a normal search, and no attempt could run over.
    expect(allowed - last.at).toBeGreaterThanOrEqual(expectedAIThinkMs(level));
    for (const { at, timeout } of requests.slice(1))
      expect(at + timeout).toBeLessThanOrEqual(allowed);
  });

  it('does not switch off the AI for other games', async () => {
    const { client } = service(busy());
    for (let game = 0; game < 6; game++) {
      const result = outcome(client.getAIMove(state, 1, 5));
      await jest.advanceTimersByTimeAsync(30_000);
      expect(result.error).toMatchObject({ code: 'AI_SERVICE_OVERLOADED' });
    }
    expect(client.getCircuitBreakerStatus()).toMatchObject({ isOpen: false, failureCount: 0 });
  });

  it.each<[string, Reply, string]>([
    [
      'a refused network file',
      { status: 503, data: { detail: 'quarantined_checkpoint' } },
      'AI_SERVICE_UNAVAILABLE',
    ],
    [
      'an illegal move',
      { status: 503, data: { detail: 'invalid_ai_move' } },
      'AI_SERVICE_UNAVAILABLE',
    ],
    [
      'a proxy without the service',
      { ...busy(), data: 'Service Unavailable' },
      'AI_SERVICE_UNAVAILABLE',
    ],
    ['a crash', { ...busy(), status: 500 }, 'AI_SERVICE_ERROR'],
    ['a timeout', { status: 504, data: { detail: 'timeout' } }, 'AI_SERVICE_TIMEOUT'],
  ])('still reports %s at once', async (_name, reply, code) => {
    const { client, requests } = service(reply, move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(0);
    expect(result.error).toMatchObject({ code });
    expect(requests).toHaveLength(1);
    expect(client.getCircuitBreakerStatus().failureCount).toBe(1);
  });

  it('reports a failure that follows a busy reply', async () => {
    const { client, requests } = service(busy(), { ...busy(), status: 500 }, move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(5000);
    expect(result.error).toMatchObject({ code: 'AI_SERVICE_ERROR' });
    expect(requests).toHaveLength(2);
    expect(client.getCircuitBreakerStatus().failureCount).toBe(1);
  });

  it.each(['turn', 'game'])('stops asking when the %s is over', async (what) => {
    const { client, requests } = service(busy(), move);
    const turn = new AbortController();
    const game = createCancellationSource();
    const reason = new Error('over');
    const result = outcome(
      client.getAIMove(state, 1, 5, undefined, undefined, {
        signal: turn.signal,
        token: game.token,
      })
    );
    await jest.advanceTimersByTimeAsync(500);
    if (what === 'turn') turn.abort(reason);
    else game.cancel(reason);
    await jest.advanceTimersByTimeAsync(what === 'turn' ? 0 : 500);
    expect(result.error).toBeDefined();
    await jest.advanceTimersByTimeAsync(10_000);
    expect(requests).toHaveLength(1);
    expect(client.getCircuitBreakerStatus().failureCount).toBe(0);
  });
});

describe('a search that ran out of time', () => {
  const incomplete = (takes = 5000): Reply => ({
    status: 200,
    data: { ...(move.data as object), fallback_reason: 'search_incomplete' },
    takes,
  });
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  it('is repeated once', async () => {
    const { client, requests } = service(incomplete(), move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(5000);
    expect(result.value).toEqual(move.data);
    expect(requests.map(({ at, timeout }) => [at, timeout])).toEqual([
      [0, 30_000],
      [5000, 25_000],
    ]);
  });

  it('shows as a failure the second time, also with busy replies in between', async () => {
    const { client, requests } = service(incomplete(), busy(), incomplete(), move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(30_000);
    expect(result.value.fallback_reason).toBe('search_incomplete');
    expect(requests).toHaveLength(3);
  });

  it('is not repeated without time for another search', async () => {
    const { client, requests } = service(incomplete(26_000), move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(30_000);
    expect(result.value.fallback_reason).toBe('search_incomplete');
    expect(requests).toHaveLength(1);
  });

  it('is not repeated when the turn is over', async () => {
    const { client, requests } = service(incomplete(), move);
    const turn = new AbortController();
    const result = outcome(
      client.getAIMove(state, 1, 5, undefined, undefined, { signal: turn.signal })
    );
    await jest.advanceTimersByTimeAsync(1000);
    turn.abort(new Error('over'));
    await jest.advanceTimersByTimeAsync(30_000);
    expect(result.error).toMatchObject({ message: 'over' });
    expect(requests).toHaveLength(1);
  });

  it('is the only stand-in move that is repeated', async () => {
    const other = { ...incomplete(0), data: { fallback_reason: 'nnue_model_missing' } };
    const { client, requests } = service(other, move);
    const result = outcome(client.getAIMove(state, 1, 5));
    await jest.advanceTimersByTimeAsync(5000);
    expect(result.value).toEqual(other.data);
    expect(requests).toHaveLength(1);
  });
});

describe('the sandbox with a busy AI service', () => {
  const app = express();
  app.use(express.json());
  app.use('/api/games', sandboxHelperRoutes);
  const ask = () =>
    request(app)
      .post('/api/games/sandbox/ai/move')
      .send({ state: serializeGameState(state), playerNumber: 1, difficulty: 5 });

  it('gets its move once the service is free', async () => {
    const { requests } = service(busy(undefined, '0.05'), busy(undefined, '0.05'), move);
    const reply = await ask();
    expect(reply.status).toBe(200);
    expect(reply.body.move).toEqual((move.data as { move: object }).move);
    expect(requests).toHaveLength(3);
  });

  it('still hears of a real failure', async () => {
    const { requests } = service({ status: 503, data: { detail: 'invalid_ai_move' } }, move);
    expect((await ask()).status).toBe(503);
    expect(requests).toHaveLength(1);
  });
});
