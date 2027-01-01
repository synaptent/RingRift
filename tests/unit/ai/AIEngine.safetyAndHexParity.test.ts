import { AIEngine, AIType } from '../../../src/server/game/ai/AIEngine';
import { getAIServiceClient } from '../../../src/server/services/AIServiceClient';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';
import { addStack, createTestGameState } from '../../utils/fixtures';
import type { Move } from '../../../src/shared/types/game';

jest.mock('../../../src/server/services/AIServiceClient', () => ({
  getAIServiceClient: jest.fn(),
  AIType: {
    RANDOM: 'random',
    HEURISTIC: 'heuristic',
    MINIMAX: 'minimax',
    MCTS: 'mcts',
    DESCENT: 'descent',
    POLICY_ONLY: 'policy_only',
    GUMBEL_MCTS: 'gumbel_mcts',
    IG_GMO: 'ig_gmo',
  },
}));

describe('AIEngine safety, isolation, and hex coordinate parity regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('createAIFromProfile rejects NaN and non-integer difficulties', () => {
    const engine = new AIEngine();
    expect(() => engine.createAI(1, Number.NaN)).toThrow(/difficulty/i);
    expect(() => engine.createAI(1, 5.5)).toThrow(/difficulty/i);
    expect(() => engine.createAI(1, Number.POSITIVE_INFINITY)).toThrow(/difficulty/i);
  });

  it('getAIConfig returns a defensive clone so external mutation does not corrupt internal config', () => {
    const engine = new AIEngine();
    engine.createAI(1, 6, AIType.DESCENT, 'game-iso');
    const cfg = engine.getAIConfig(1, 'game-iso');
    expect(cfg).toBeDefined();
    if (cfg) {
      cfg.difficulty = 99;
      cfg.mode = 'local_heuristic';
    }
    const fresh = engine.getAIConfig(1, 'game-iso');
    expect(fresh?.difficulty).toBe(6);
    expect(fresh?.mode).toBe('service');
  });

  it('removeAI cleans up both aiConfigs and diagnostics so stale counters do not leak', async () => {
    const engine = new AIEngine();
    engine.createAIFromProfile(1, { difficulty: 5, mode: 'local_heuristic' }, 'game-rm');
    const state = createTestGameState({ id: 'game-rm', boardType: 'square8', currentPlayer: 1 });
    await engine.getAIMoveWithTelemetry(1, state);
    expect(engine.getDiagnostics(1, 'game-rm')?.localFallbackCount).toBe(1);

    expect(engine.removeAI(1, 'game-rm')).toBe(true);
    expect(engine.getDiagnostics(1, 'game-rm')).toBeUndefined();

    engine.createAIFromProfile(1, { difficulty: 5, mode: 'local_heuristic' }, 'game-rm');
    expect(engine.getDiagnostics(1, 'game-rm')).toBeUndefined();
  });

  it('Level-3 random fallback clamps out-of-range/NaN RNG values so move is never undefined', async () => {
    const engine = new AIEngine();
    engine.createAIFromProfile(1, { difficulty: 2, mode: 'local_heuristic' }, 'game-rng');
    const state = createTestGameState({ id: 'game-rng', boardType: 'square8', currentPlayer: 1 });

    // Force Level-2 heuristic selection to throw so Level-3 random fallback runs
    jest
      .spyOn(
        engine as unknown as { selectLocalHeuristicMove: () => Move | null },
        'selectLocalHeuristicMove'
      )
      .mockImplementation(() => {
        throw new Error('forced heuristic failure');
      });

    const r1 = await engine.getAIMoveWithTelemetry(1, state, () => 1.0);
    expect(r1.move).not.toBeNull();
    expect(r1.move).toBeDefined();

    const r2 = await engine.getAIMoveWithTelemetry(1, state, () => Number.NaN);
    expect(r2.move).not.toBeNull();
    expect(r2.move).toBeDefined();
  });

  it('normalizeServiceMove resolves 2D hex coordinates against 3D hex board.stacks keys', () => {
    const engine = new AIEngine();
    const state = createTestGameState({ boardType: 'hex8', currentPlayer: 1 });
    // Stack stored under canonical 3D hex key "1,-1,0"
    addStack(state.board, { x: 1, y: -1, z: 0 }, 1);

    const normalize = (
      engine as unknown as {
        normalizeServiceMove: (m: Move, s: typeof state, p: number) => Move | null;
      }
    ).normalizeServiceMove.bind(engine);

    // Service returns 2D hex { x: 1, y: -1 } with placementCount=2 (illegal on occupied stack!)
    const bad = normalize(
      {
        id: 'm-bad',
        type: 'place_ring',
        player: 1,
        to: { x: 1, y: -1 },
        placementCount: 2,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      },
      state,
      1
    );
    expect(bad).toBeNull();

    // Service returns 2D hex { x: 1, y: -1 } with placementCount=1 -> must set placedOnStack: true
    const ok = normalize(
      {
        id: 'm-ok',
        type: 'place_ring',
        player: 1,
        to: { x: 1, y: -1 },
        placementCount: 1,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      },
      state,
      1
    );
    expect(ok).not.toBeNull();
    expect(ok?.placedOnStack).toBe(true);
  });

  it('getLocalFallbackMove matches 2D mustMoveFromStackKey against 3D hex movement moves', () => {
    const engine = new AIEngine();
    const state = createTestGameState({
      boardType: 'hex8',
      currentPhase: 'movement',
      currentPlayer: 1,
    });
    addStack(state.board, { x: 0, y: 0, z: 0 }, 1);
    // 2D key without z, while hex board moves carry { x: 0, y: 0, z: 0 }
    state.mustMoveFromStackKey = '0,0';

    const move = engine.getLocalFallbackMove(1, state);
    expect(move).not.toBeNull();
    expect(move?.from).toEqual({ x: 0, y: 0, z: 0 });
  });

  it('getAIMoveWithTelemetry aborts cleanly when CancellationToken is canceled before or during service call', async () => {
    const engine = new AIEngine();
    engine.createAI(1, 5, AIType.DESCENT, 'game-cancel');
    const state = createTestGameState({
      id: 'game-cancel',
      boardType: 'square8',
      currentPlayer: 1,
    });
    const source = createCancellationSource();
    source.cancel('session_cleanup');

    const getAIMoveMock = jest.fn();
    (getAIServiceClient as jest.Mock).mockReturnValue({ getAIMove: getAIMoveMock });

    await expect(
      engine.getAIMoveWithTelemetry(1, state, undefined, { token: source.token })
    ).rejects.toThrow();
    expect(getAIMoveMock).not.toHaveBeenCalled();
  });

  it('choice RPC helpers fail fast when options array is empty without hitting AI service', async () => {
    const engine = new AIEngine();
    engine.createAI(1, 5, AIType.DESCENT, 'game-empty-opt');
    const getLineRewardChoice = jest.fn();
    const getRingEliminationChoice = jest.fn();
    const getRegionOrderChoice = jest.fn();
    const getLineOrderChoice = jest.fn();
    const getCaptureDirectionChoice = jest.fn();
    (getAIServiceClient as jest.Mock).mockReturnValue({
      getLineRewardChoice,
      getRingEliminationChoice,
      getRegionOrderChoice,
      getLineOrderChoice,
      getCaptureDirectionChoice,
    });

    await expect(
      engine.getLineRewardChoice(1, null, [], undefined, 'game-empty-opt')
    ).rejects.toThrow(/empty/i);
    await expect(
      engine.getRingEliminationChoice(1, null, [], undefined, 'game-empty-opt')
    ).rejects.toThrow(/empty/i);
    await expect(
      engine.getRegionOrderChoice(1, null, [], undefined, 'game-empty-opt')
    ).rejects.toThrow(/empty/i);
    await expect(
      engine.getLineOrderChoice(1, null, [], undefined, 'game-empty-opt')
    ).rejects.toThrow(/empty/i);
    await expect(
      engine.getCaptureDirectionChoice(1, null, [], undefined, 'game-empty-opt')
    ).rejects.toThrow(/empty/i);
    expect(getLineRewardChoice).not.toHaveBeenCalled();
    expect(getRingEliminationChoice).not.toHaveBeenCalled();
  });
});
