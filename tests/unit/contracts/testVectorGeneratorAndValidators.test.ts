import {
  createContractTestVector,
  importVectorBundle,
  validateAgainstAssertions,
} from '../../../src/shared/engine/contracts/testVectorGenerator';
import {
  ZodVictoryReasonSchema,
  validateSerializedGameState,
} from '../../../src/shared/engine/contracts/validators';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import { hashGameStateSHA256 } from '../../../src/shared/engine/core';
import type { Move, Player, TimeControl } from '../../../src/shared/types/game';

function makePlayers(count: number): Player[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `p${i + 1}`,
    username: `Player ${i + 1}`,
    type: 'human' as const,
    playerNumber: i + 1,
    isReady: true,
    timeRemaining: 600_000,
    ringsInHand: 18 - i,
    eliminatedRings: i,
    territorySpaces: i * 2,
  }));
}

describe('testVectorGenerator & contract validators regressions', () => {
  const tc: TimeControl = { initialTime: 600, increment: 0, type: 'rapid' };

  it('captures all 4 seats by playerNumber (even when reordered) and respects includeHash/tags copy', () => {
    const before = createInitialGameState('vec-4p', 'square8', makePlayers(4), tc, false);
    // Reverse player array order and assign distinct per-seat counters to test seat-number lookup
    const after = {
      ...before,
      players: [...before.players]
        .map((p) => ({
          ...p,
          ringsInHand: 18 - (p.playerNumber - 1),
          eliminatedRings: p.playerNumber - 1,
          territorySpaces: (p.playerNumber - 1) * 2,
        }))
        .reverse(),
    };
    const move: Move = {
      id: 'm1',
      type: 'place_ring',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    const tags = ['4p', 'swap'];
    const vector = createContractTestVector(before, move, after, {
      tags,
      includeHash: true,
      includeAllPlayers: true,
    });
    tags.push('mutated');

    expect(vector.tags).toEqual(['4p', 'swap']);
    expect(vector.expectedOutput.assertions.player1RingsInHand).toBe(18);
    expect(vector.expectedOutput.assertions.player1EliminatedRings).toBe(0);
    expect(vector.expectedOutput.assertions.player1TerritorySpaces).toBe(0);
    expect(vector.expectedOutput.assertions.player3RingsInHand).toBe(16);
    expect(vector.expectedOutput.assertions.player3EliminatedRings).toBe(2);
    expect(vector.expectedOutput.assertions.player3TerritorySpaces).toBe(4);
    expect(vector.expectedOutput.assertions.player4RingsInHand).toBe(15);
    expect(vector.expectedOutput.assertions.player4EliminatedRings).toBe(3);
    expect(vector.expectedOutput.assertions.player4TerritorySpaces).toBe(6);
    expect(vector.expectedOutput.assertions.stateHash).toBe(hashGameStateSHA256(after));
    // Default mode still resolves seats 1 & 2 by playerNumber even on reversed arrays
    const defaultVec = createContractTestVector(before, move, after);
    expect(defaultVec.expectedOutput.assertions.player1RingsInHand).toBe(18);
    expect(defaultVec.expectedOutput.assertions.player2RingsInHand).toBe(17);
    expect(defaultVec.expectedOutput.assertions.player3RingsInHand).toBeUndefined();
    expect(
      validateAgainstAssertions(after, {
        player3TerritorySpaces: 4,
        player4TerritorySpaces: 6,
      }).valid
    ).toBe(true);
    expect(validateAgainstAssertions(after, { player4TerritorySpaces: 99 }).valid).toBe(false);
  });

  it('validateAgainstAssertions enforces stateHash when specified', () => {
    const state = createInitialGameState('vec-hash', 'square8', makePlayers(2), tc, false);
    const expectedHash = hashGameStateSHA256(state);

    expect(validateAgainstAssertions(state, { stateHash: expectedHash }).valid).toBe(true);

    const mismatch = validateAgainstAssertions(state, { stateHash: '0'.repeat(64) });
    expect(mismatch.valid).toBe(false);
    expect(mismatch.failures[0]).toContain('stateHash:');
  });

  it('importVectorBundle safely handles null and malformed non-array bundles', () => {
    expect(importVectorBundle('null')).toEqual([]);
    expect(importVectorBundle('{"vectors": "not-an-array"}')).toEqual([]);
    expect(importVectorBundle('{}')).toEqual([]);
  });

  it('validateSerializedGameState preserves explicit-v2 turnProtocol and r185-v1 departureProtocol', () => {
    const state = createInitialGameState('vec-proto', 'square8', makePlayers(3), tc, false, 42, {
      turnProtocol: 'explicit-v2',
      departureProtocol: 'r185-v1',
      swapRuleEnabled: false,
    });
    const serialized = serializeGameState(state);
    const parsed = validateSerializedGameState(serialized);

    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.rulesOptions?.turnProtocol).toBe('explicit-v2');
      expect(parsed.data.rulesOptions?.departureProtocol).toBe('r185-v1');
    }
  });

  it('accepts the orchestrator timeout without widening to other terminal labels', () => {
    expect(ZodVictoryReasonSchema.safeParse('timeout').success).toBe(true);
    for (const reason of ['draw', 'abandonment', 'game_completed']) {
      expect(ZodVictoryReasonSchema.safeParse(reason).success).toBe(false);
    }
  });
});
