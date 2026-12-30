import * as http from 'node:http';
import { once } from 'node:events';
import express from 'express';
import request from 'supertest';

import { errorHandler } from '../../src/server/middleware/errorHandler';
import { sandboxHelperRoutes } from '../../src/server/routes/game';
import { getAIServiceClient } from '../../src/server/services/AIServiceClient';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import type { GameState, Move, Player, TimeControl } from '../../src/shared/types/game';

jest.mock('../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(),
}));

function createTestApp() {
  const app = express();
  app.use(express.json());
  app.use('/api/games', sandboxHelperRoutes);
  app.use(errorHandler as any);
  return app;
}

function createMinimalActiveState(
  boardType: GameState['boardType'],
  numPlayers: number
): GameState {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
  const players: Player[] = Array.from({ length: numPlayers }, (_, idx) => ({
    id: `p${idx + 1}`,
    username: `P${idx + 1}`,
    type: 'ai',
    playerNumber: idx + 1,
    isReady: true,
    timeRemaining: 0,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));

  const state = createInitialGameState(
    'sandbox-ai-contract-test',
    boardType,
    players,
    timeControl,
    false,
    123
  );

  return { ...state, gameStatus: 'active' };
}

describe('POST /api/games/sandbox/ai/move (contract)', () => {
  it('refuses to evaluate the 10x10 board with a message, without asking the AI service', async () => {
    const evaluatePositionMulti = jest.fn();
    (getAIServiceClient as jest.Mock).mockReturnValue({ evaluatePositionMulti });
    const answer = await request(createTestApp())
      .post('/api/games/sandbox/evaluate')
      .send({ state: serializeGameState(createMinimalActiveState('square10', 2)) });
    expect(answer.status).toBe(400);
    expect(JSON.stringify(answer.body)).toContain('does not know this board');
    expect(evaluatePositionMulti).not.toHaveBeenCalled();
  });

  it('refuses the 10x10 board with a message, without asking the AI service', async () => {
    const getAIMove = jest.fn();
    (getAIServiceClient as jest.Mock).mockReturnValue({ getAIMove });
    const answer = await request(createTestApp())
      .post('/api/games/sandbox/ai/move')
      .send({ state: serializeGameState(createMinimalActiveState('square10', 2)), difficulty: 4 });
    expect(answer.status).toBe(400);
    expect(JSON.stringify(answer.body)).toContain('does not play this board');
    expect(getAIMove).not.toHaveBeenCalled();
  });

  it('threads difficulty + playerNumber into AI service and returns metadata fields', async () => {
    const app = createTestApp();
    const state = createMinimalActiveState('square8', 2);
    const serialized = serializeGameState(state);

    const mockGetAIMove = jest.fn(
      async (_state: GameState, playerNumber: number, difficulty: number) => {
        const move: Move = {
          id: 'test-skip',
          timestamp: new Date(0),
          thinkTime: 12,
          type: 'skip_placement',
          player: playerNumber,
          to: { x: 0, y: 0 },
          moveNumber: 1,
        };

        return {
          move,
          evaluation: null,
          thinking_time_ms: 12,
          ai_type: 'mcts',
          difficulty,
          heuristic_profile_id: 'heuristic_sq8_2p_v1',
          use_neural_net: true,
          nn_model_id: 'ringrift_best_sq8_2p',
          model_sha256: 'c'.repeat(64),
          nn_checkpoint: 'ckpt_123',
          nn_model_path: 'models/canonical_square8_2p.pth',
          nn_model_version: 'v2.0.0',
          nnue_checkpoint: null,
        };
      }
    );

    (getAIServiceClient as unknown as jest.Mock).mockReturnValue({
      getAIMove: mockGetAIMove,
    });

    const res = await request(app)
      .post('/api/games/sandbox/ai/move')
      .send({
        state: serialized,
        difficulty: 21, // should clamp to 20
        playerNumber: 2,
      })
      .expect(200);

    expect(mockGetAIMove).toHaveBeenCalledTimes(1);
    expect(mockGetAIMove.mock.calls[0][1]).toBe(2);
    expect(mockGetAIMove.mock.calls[0][2]).toBe(20);

    expect(res.body).toMatchObject({
      move: expect.objectContaining({ type: 'skip_placement', player: 2 }),
      evaluation: null,
      thinkingTimeMs: 12,
      aiType: 'mcts',
      difficulty: 20,
      heuristicProfileId: 'heuristic_sq8_2p_v1',
      useNeuralNet: true,
      nnModelId: 'ringrift_best_sq8_2p',
      nnCheckpoint: 'ckpt_123',
      nnueCheckpoint: null,
      modelVersion: 'v2.0.0',
      modelSha256: 'c'.repeat(64),
      modelPath: 'models/canonical_square8_2p.pth',
      aiTier: 20,
      latencyMs: expect.any(Number),
      fallbackUsed: false,
    });
  });
  it('rejects an oversized serialized state with 413 PAYLOAD_TOO_LARGE before calling the AI', async () => {
    // Own app with a larger body-parser limit, so the route's own size check is what refuses it.
    const app = express();
    app.use(express.json({ limit: '1mb' }));
    app.use('/api/games', sandboxHelperRoutes);
    app.use(errorHandler as any);
    const serialized = serializeGameState(createMinimalActiveState('square8', 2));
    const oversized = { ...serialized, padding: 'x'.repeat(110 * 1024) };
    const mockGetAIMove = jest.fn();
    (getAIServiceClient as unknown as jest.Mock).mockReturnValue({ getAIMove: mockGetAIMove });

    const res = await request(app)
      .post('/api/games/sandbox/ai/move')
      .send({ state: oversized, difficulty: 5 })
      .expect(413);

    expect(JSON.stringify(res.body)).toContain('PAYLOAD_TOO_LARGE');
    expect(mockGetAIMove).not.toHaveBeenCalled();
  });

  it.each([99, 1.5, 0, 3])(
    'rejects playerNumber %s with 400 before calling the AI',
    async (playerNumber) => {
      const app = createTestApp();
      const serialized = serializeGameState(createMinimalActiveState('square8', 2));
      const mockGetAIMove = jest.fn();
      (getAIServiceClient as unknown as jest.Mock).mockReturnValue({ getAIMove: mockGetAIMove });

      await request(app)
        .post('/api/games/sandbox/ai/move')
        .send({ state: serialized, difficulty: 5, playerNumber })
        .expect(400);

      expect(mockGetAIMove).not.toHaveBeenCalled();
    }
  );

  it('reports a service-side engine downgrade and names no model', async () => {
    const app = createTestApp();
    const serialized = serializeGameState(createMinimalActiveState('hex8', 2));

    (getAIServiceClient as unknown as jest.Mock).mockReturnValue({
      getAIMove: jest.fn(async (_s: GameState, playerNumber: number, difficulty: number) => ({
        move: { type: 'skip_placement', player: playerNumber, to: { x: 0, y: 0 }, moveNumber: 1 },
        evaluation: 0,
        thinking_time_ms: 5,
        ai_type: 'gumbel_mcts',
        difficulty,
        use_neural_net: false,
        nn_model_id: 'canonical_hex8_2p',
        fallback_reason: 'requested_neural_net_unavailable',
      })),
    });

    const res = await request(app)
      .post('/api/games/sandbox/ai/move')
      .send({ state: serialized, difficulty: 8, playerNumber: 2 })
      .expect(200);

    expect(res.body).toMatchObject({
      useNeuralNet: false,
      nnModelId: null,
      modelSha256: null,
      modelPath: null,
      fallbackUsed: true,
      fallbackReason: 'requested_neural_net_unavailable',
    });
  });

  it('cancels the pending AI selection when the sandbox client disconnects', async () => {
    const app = createTestApp();
    const server = http.createServer(app);
    let release: () => void = () => {};
    let started: (signal: AbortSignal | undefined) => void = () => {};
    const inFlight = new Promise<AbortSignal | undefined>((resolve) => {
      started = resolve;
    });
    const selection = new Promise<void>((resolve) => {
      release = resolve;
    });
    (getAIServiceClient as unknown as jest.Mock).mockReturnValue({
      getAIMove: async (...args: unknown[]) => {
        const options = args[5] as { signal?: AbortSignal } | undefined;
        started(options?.signal);
        await selection;
        throw new Error('client is gone');
      },
    });
    const responseClosed = new Promise<void>((resolve) => {
      server.once('request', (_incoming, response) => response.once('close', resolve));
    });
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('Missing test server port');
    const req = http.request({
      hostname: '127.0.0.1',
      port: address.port,
      method: 'POST',
      path: '/api/games/sandbox/ai/move',
      headers: { 'content-type': 'application/json' },
      agent: false,
    });
    req.on('error', () => {}); // Expected socket hang-up after destroy.
    try {
      req.end(
        JSON.stringify({
          state: serializeGameState(createMinimalActiveState('hex8', 2)),
          difficulty: 10,
        })
      );
      const signal = await inFlight;
      expect(signal?.aborted).toBe(false);
      req.destroy();
      await responseClosed;
      expect(signal?.aborted).toBe(true);
    } finally {
      release();
      req.destroy();
      if (server.listening) server.close();
    }
  });
});
