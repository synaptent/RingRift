import { hashGameState } from '../../../src/shared/engine/core';
import {
  deserializeGameState,
  serializeGameState,
  type SerializedGameState,
} from '../../../src/shared/engine/contracts/serialization';
import {
  parseProcessTurnRequest,
  parseProcessTurnResponse,
  parseSerializedGameState,
  validateSerializedGameState,
} from '../../../src/shared/engine/contracts/validators';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { Player, RulesOptions } from '../../../src/shared/types/game';

function start(board: 'square8' | 'hex8', options: Parameters<typeof rulesForNewGame>[2] = {}) {
  const players = [1, 2].map(
    (n) => ({ id: `p${n}`, username: `Player ${n}`, type: 'human' }) as Player
  );
  const rules: RulesOptions = {
    ...rulesForNewGame(board, 2, options),
    turnProtocol: 'explicit-v2',
  };
  const state = createInitialGameState(
    'test',
    board,
    players,
    { initialTime: 600, increment: 0, type: 'rapid' },
    false,
    1,
    rules
  );
  state.gameStatus = 'active';
  return state;
}

function place(state: ReturnType<typeof start>) {
  // A mixed stack offers both ends. A stack of one colour only offers the top.
  const mixed = state.rulesOptions?.leaveRing === 'either';
  if (mixed) {
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    state.players[1].ringsInHand--;
  }
  const move = getValidMoves(state).find(
    (m) => m.placementCount === (mixed ? 1 : 2) && m.to.x === 0 && m.to.y === 0
  );
  if (!move) throw new Error('Expected placement at the origin');
  return processTurn(state, move).nextState;
}

describe('explicit turn evidence at the contract boundary', () => {
  it.each([
    ['square8', {}, undefined],
    ['hex8', {}, undefined],
    ['square8', { edges: 'sides' }, undefined],
    ['square8', { edges: 'corners' }, undefined],
    ['square8', { leaveRing: true }, 'top'],
    ['square8', { leaveRing: true }, 'bottom'],
  ] as const)('resumes a pending turn on %s %j %s', (board, options, leaves) => {
    const state = place(start(board, options));
    const saved = serializeGameState(state);
    expect(saved.turnEvidence).toHaveLength(1);
    const parsed = parseSerializedGameState(saved);
    expect(parsed).toHaveProperty('turnEvidence', saved.turnEvidence);
    expect(parsed.turnEvidence?.[0]).not.toBe(saved.turnEvidence?.[0]);
    expect(parsed.players[0]).not.toHaveProperty('username');
    const restored = deserializeGameState(parsed as SerializedGameState);
    expect(hashGameState(restored)).toBe(hashGameState(state));
    const move = getValidMoves(state).find(
      (m) =>
        m.type === 'move_stack' &&
        (state.board.edges ? m.direction?.x === -1 && m.to.x === 6 : m.leaves === leaves)
    );
    if (!move) throw new Error('Expected a legal movement');
    const request = parseProcessTurnRequest({ state: saved, move });
    expect(request.state).toHaveProperty('turnEvidence', saved.turnEvidence);
    const next = processTurn(restored, request.move as typeof move).nextState;
    expect(hashGameState(next)).toBe(hashGameState(processTurn(state, move).nextState));
    const response = parseProcessTurnResponse({
      nextState: serializeGameState(next),
      status: 'complete',
      metadata: { processedMove: move, phasesTraversed: [] },
    });
    expect(response.nextState).toHaveProperty('turnEvidence', next.turnEvidence);
  });

  const pending = serializeGameState(place(start('square8')));
  it.each([
    ['absent', { turnEvidence: undefined }],
    ['null while pending', { turnEvidence: null }],
    ['empty', { turnEvidence: [] }],
    ['incomplete', { turnEvidence: [[1, 3, 3, 1, -1]] }],
    ['wrong player', { turnEvidence: [[2, 3, 3, 1, -1, -1]] }],
    ['fractional mask', { turnEvidence: [[1, 3, 1.5, 1, -1, -1]] }],
    [
      'disconnected',
      {
        turnEvidence: [
          [2, 3, 3, 1, 3, 1],
          [1, 3, 3, 0, -1, -1],
        ],
      },
    ],
    ['unversioned', { rulesOptions: {} }],
    [
      'conflicting departure protocol',
      { rulesOptions: { ...pending.rulesOptions, departureProtocol: 'play-on-v1' } },
    ],
  ])('rejects %s evidence like the deserializer', (_, change) => {
    const invalid = { ...pending, ...change } as SerializedGameState;
    expect(() => deserializeGameState(invalid)).toThrow(/turn evidence/);
    expect(validateSerializedGameState(invalid).success).toBe(false);
  });

  it('retains completed rows even when no action is pending', () => {
    const snapshot = {
      ...pending,
      currentPhase: 'ring_placement',
      currentPlayer: 2,
      turnEvidence: [[1, 3, 3, 1, 3, 3]],
    };
    for (const state of [
      snapshot,
      { ...snapshot, currentPhase: 'game_over', gameStatus: 'completed' },
    ]) {
      const parsed = validateSerializedGameState(state);
      expect(parsed).toMatchObject({
        success: true,
        data: { turnEvidence: snapshot.turnEvidence },
      });
    }
  });

  it('keeps initial and classic snapshots without observations readable', () => {
    const initial = serializeGameState(start('square8'));
    expect(validateSerializedGameState(initial).success).toBe(true);
    expect(
      parseSerializedGameState({ ...initial, turnEvidence: null }).turnEvidence
    ).toBeUndefined();
    expect(parseSerializedGameState({ ...initial, rulesOptions: {} })).not.toHaveProperty(
      'turnEvidence'
    );
  });
});
