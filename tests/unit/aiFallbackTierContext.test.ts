/**
 * Test for #86: getLocalFallbackMove labels ai_type and difficulty.
 *
 * Before the fix, every service_degraded fallback emitted
 *   ai_fallback_moves_total{reason="service_degraded", ai_type="unknown", difficulty="unknown"}
 * so per-tier drill-down on D5 alerts was blinded.
 *
 * The fix: look up AIConfig from aiConfigs by playerNumber and emit the
 * real tier labels. Falls back to 'unknown' only when no config exists
 * (unconfigured seat).
 */

import { AIEngine, AIType } from '../../src/server/game/ai/AIEngine';
import { aiFallbackMovesCounter } from '../../src/server/utils/rulesParityMetrics';
import { createTestGameState } from '../utils/fixtures';

function makeMinimalGameState() {
  return createTestGameState({ id: 'test-game', currentPlayer: 1, rngSeed: 1 });
}

async function readLabelSample(
  metric: typeof aiFallbackMovesCounter,
  labels: Record<string, string>
): Promise<number> {
  const collected = await metric.get();
  const match = collected.values.find((v) => {
    const sample: Partial<Record<string, string | number>> = v.labels;
    for (const [k, want] of Object.entries(labels)) {
      if (sample[k] !== want) return false;
    }
    return true;
  });
  return match ? match.value : 0;
}

describe('getLocalFallbackMove tier context (#86)', () => {
  it('uses configured ai_type + difficulty when the player has an AI config', async () => {
    const engine = new AIEngine();
    // D8 tier maps to MCTS per AI_DIFFICULTY_PRESETS (see AIEngine.ts).
    engine.createAI(1, 8);

    const before = await readLabelSample(aiFallbackMovesCounter, {
      reason: 'service_degraded',
      ai_type: String(AIType.MCTS),
      difficulty: '8',
    });

    const state = makeMinimalGameState();
    const move = engine.getLocalFallbackMove(1, state);
    expect(move).toMatchObject({ type: 'place_ring', player: 1 });

    const after = await readLabelSample(aiFallbackMovesCounter, {
      reason: 'service_degraded',
      ai_type: String(AIType.MCTS),
      difficulty: '8',
    });

    expect(after).toBeGreaterThan(before);
  });

  it('emits the "unknown" labels when the player has no AI config', async () => {
    const engine = new AIEngine();
    // Intentionally do NOT call createAI — the player has no config.

    const before = await readLabelSample(aiFallbackMovesCounter, {
      reason: 'service_degraded',
      ai_type: 'unknown',
      difficulty: 'unknown',
    });

    const state = makeMinimalGameState();
    engine.getLocalFallbackMove(1, state);

    const after = await readLabelSample(aiFallbackMovesCounter, {
      reason: 'service_degraded',
      ai_type: 'unknown',
      difficulty: 'unknown',
    });

    expect(after).toBeGreaterThan(before);
  });
});
