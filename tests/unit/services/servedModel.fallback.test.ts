import express from 'express';
import request from 'supertest';
import { servedModel } from '../../../src/server/services/servedModel';
import {
  getAIServiceClient,
  type MoveResponse,
} from '../../../src/server/services/AIServiceClient';
import { sandboxHelperRoutes } from '../../../src/server/routes/game';
import { errorHandler } from '../../../src/server/middleware/errorHandler';
import { AIEngine } from '../../../src/server/game/ai/AIEngine';
import { tryRequestSandboxAIMove } from '../../../src/client/sandbox/sandboxServiceMove';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import type { GameState, Move, Player, TimeControl } from '../../../src/shared/types/game';

jest.mock('../../../src/server/services/AIServiceClient', () => ({
  ...jest.requireActual('../../../src/server/services/AIServiceClient'),
  getAIServiceClient: jest.fn(),
}));

let mockValidMoves: Move[] = [];

jest.mock('../../../src/shared/engine/orchestration/turnOrchestrator', () => ({
  ...jest.requireActual('../../../src/shared/engine/orchestration/turnOrchestrator'),
  getValidMoves: () => mockValidMoves,
}));

jest.mock('../../../src/server/game/RuleEngine', () => ({
  RuleEngine: jest.fn().mockImplementation(() => ({
    getValidMoves: () => mockValidMoves,
  })),
}));

jest.mock('../../../src/server/game/BoardManager', () => ({
  BoardManager: jest.fn().mockImplementation(() => ({})),
}));

function makeReply(overrides: Partial<MoveResponse> = {}): MoveResponse {
  return {
    move: {
      id: 'm1',
      type: 'skip_placement',
      player: 2,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 10,
      moveNumber: 1,
    },
    evaluation: 0,
    thinking_time_ms: 10,
    ai_type: 'mcts',
    difficulty: 7,
    use_neural_net: true,
    model_id: 'canonical_square8_2p',
    nn_model_id: 'ringrift_best_sq8_2p',
    nn_checkpoint: 'ckpt_123',
    nnue_checkpoint: 'nnue_123',
    nn_model_version: 'v2.0.0',
    model_sha256: 'a'.repeat(64),
    nn_model_path: 'models/canonical_square8_2p.pth',
    ...overrides,
  };
}

function makeState(): GameState {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
  const players: Player[] = [1, 2].map((playerNumber) => ({
    id: `p${playerNumber}`,
    username: `P${playerNumber}`,
    type: 'ai',
    playerNumber,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 10,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  const state = createInitialGameState('rr44-v2-test', 'square8', players, timeControl, false, 7);
  return { ...state, gameStatus: 'active' };
}

describe('servedModel fallback_reason normalization (v2)', () => {
  const savedFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = savedFetch;
  });

  it('treats missing or null fallback_reason (with fallback_used not true) as non-degraded', () => {
    for (const reply of [
      makeReply({ fallback_reason: undefined, fallback_used: undefined }),
      makeReply({ fallback_reason: null, fallback_used: false }),
      makeReply({ fallback_reason: null, fallback_used: undefined }),
    ]) {
      const identity = servedModel(reply);
      expect(identity.fallbackReason).toBeNull();
      expect(identity.useNeuralNet).toBe(true);
      expect(identity.modelId).toBe('canonical_square8_2p');
      expect(identity.modelVersion).toBe('v2.0.0');
      expect(identity.modelSha256).toBe('a'.repeat(64));
      expect(identity.modelPath).toBe('models/canonical_square8_2p.pth');
    }
  });

  it('treats empty, blank, or non-string fallback_reason as degraded even without fallback_used, hiding the checkpoint', () => {
    for (const badReason of ['', '   \t  ', 123 as unknown as string, {} as unknown as string]) {
      const identity = servedModel(
        makeReply({
          fallback_reason: badReason,
          fallback_used: undefined,
        })
      );
      expect(identity.fallbackReason).toBe('service_degraded');
      expect(identity.useNeuralNet).toBe(false);
      expect(identity.modelId).toBeNull();
      expect(identity.nnModelId).toBeNull();
      expect(identity.nnCheckpoint).toBeNull();
      expect(identity.nnueCheckpoint).toBeNull();
      expect(identity.modelVersion).toBeNull();
      expect(identity.modelSha256).toBeNull();
      expect(identity.modelPath).toBeNull();
    }
  });

  it('trims non-empty fallback_reason and normalizes fallback_used=true with null reason', () => {
    const trimmed = servedModel(makeReply({ fallback_reason: '  neural_timeout  ' }));
    expect(trimmed.fallbackReason).toBe('neural_timeout');
    expect(trimmed.useNeuralNet).toBe(false);
    expect(trimmed.modelId).toBeNull();

    const flagOnly = servedModel(makeReply({ fallback_reason: null, fallback_used: true }));
    expect(flagOnly.fallbackReason).toBe('service_degraded');
    expect(flagOnly.useNeuralNet).toBe(false);
    expect(flagOnly.modelId).toBeNull();
  });

  it('propagates degraded status and hides checkpoint through sandbox route -> sandboxServiceMove', async () => {
    const app = express();
    app.use(express.json());
    app.use('/api/games', sandboxHelperRoutes);
    app.use(errorHandler as any);

    const state = makeState();
    const serialized = serializeGameState(state);

    for (const badReason of ['', '   ']) {
      (getAIServiceClient as unknown as jest.Mock).mockReturnValue({
        getAIMove: jest.fn().mockResolvedValue(
          makeReply({
            fallback_reason: badReason,
            fallback_used: undefined,
          })
        ),
      });

      const res = await request(app)
        .post('/api/games/sandbox/ai/move')
        .send({ state: serialized, difficulty: 7, playerNumber: 2 })
        .expect(200);

      expect(res.body.fallbackReason).toBe('service_degraded');
      expect(res.body.fallbackUsed).toBe(true);
      expect(res.body.useNeuralNet).toBe(false);
      expect(res.body.modelId).toBeNull();
      expect(res.body.nnCheckpoint).toBeNull();

      globalThis.fetch = jest.fn().mockResolvedValue({
        ok: true,
        json: async () => res.body,
      }) as unknown as typeof fetch;

      const parsed = await tryRequestSandboxAIMove({
        state: serialized,
        difficulty: 7,
        playerNumber: 2,
      });

      expect(parsed).not.toBeNull();
      expect(parsed!.fallbackReason).toBe('service_degraded');
      expect(parsed!.useNeuralNet).toBe(false);
      expect(parsed!.modelId).toBeNull();
      expect(parsed!.nnCheckpoint).toBeNull();
    }
  });

  it('propagates degraded telemetry and hides checkpoint through AIEngine', async () => {
    const state = makeState();
    const move1: Move = {
      id: 'm1',
      type: 'skip_placement',
      player: 2,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 10,
      moveNumber: 1,
    };
    const move2: Move = {
      ...move1,
      id: 'm2',
      to: { x: 1, y: 0 },
    };
    mockValidMoves = [move1, move2];

    for (const badReason of ['', '   ']) {
      (getAIServiceClient as unknown as jest.Mock).mockReturnValue({
        getAIMove: jest.fn().mockResolvedValue(
          makeReply({
            move: move1,
            fallback_reason: badReason,
            fallback_used: undefined,
          })
        ),
      });

      const engine = new AIEngine();
      engine.createAIFromProfile(2, { difficulty: 7, mode: 'service', aiType: 'mcts' });

      const result = await engine.getAIMoveWithTelemetry(2, state);
      expect(result.telemetry.fallbackUsed).toBe(true);
      expect(result.telemetry.fallbackReason).toBe('service_degraded');
      expect(result.telemetry.modelVersion).toBeNull();
      expect(result.telemetry.modelPath).toBeNull();
      expect(result.telemetry.modelSha256).toBeNull();
    }
  });
});
