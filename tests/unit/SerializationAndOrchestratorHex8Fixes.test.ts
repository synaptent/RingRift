import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { toVictoryState } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Player } from '../../src/shared/types/game';

function makeHex8State(): GameState {
  const players: Player[] = [
    {
      id: 'p1',
      username: 'P1',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'P2',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
  return createInitialGameState('hex8-orch-test', 'hex8', players, {
    initialTime: 600,
    increment: 0,
    type: 'rapid',
  });
}

describe('serialization and turnOrchestrator hex8 fixes', () => {
  it('deserializeGameState preserves explicit rngSeed while serializeGameState preserves fixed-vector omission', () => {
    const state = makeHex8State();
    state.rngSeed = 424242;

    const serialized = serializeGameState(state);
    // Fixed contract vectors intentionally omit rngSeed; sandbox saves attach it explicitly.
    expect(serialized.rngSeed).toBeUndefined();

    const restored = deserializeGameState({ ...serialized, rngSeed: 424242 });
    expect(restored.rngSeed).toBe(424242);
  });

  it('serializeGameState and deserializeGameState isolate nested position and rulesOptions objects', () => {
    const state = makeHex8State();
    state.board.stacks.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });
    state.board.markers.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      player: 1,
      type: 'regular',
    });
    state.rulesOptions = { swapRuleEnabled: true };
    state.chainCapturePosition = { x: 0, y: 0, z: 0 };

    const serialized = serializeGameState(state);
    serialized.board.stacks['0,0,0'].position.x = 99;
    serialized.board.markers['1,0,-1'].position.x = 88;
    if (serialized.rulesOptions) {
      serialized.rulesOptions.swapRuleEnabled = false;
    }

    expect(state.board.stacks.get('0,0,0')?.position.x).toBe(0);
    expect(state.board.markers.get('1,0,-1')?.position.x).toBe(1);
    expect(state.rulesOptions.swapRuleEnabled).toBe(true);

    const restored = deserializeGameState(serialized);
    if (serialized.chainCapturePosition) {
      serialized.chainCapturePosition.x = 77;
    }
    expect(restored.chainCapturePosition?.x).toBe(0);
  });

  it('turnOrchestrator does not misclassify a contiguous hex8 territory victory as a mini-region victory', () => {
    const state = makeHex8State();
    // Place one stack on board so noStacksLeft === false (primary territory victory)
    state.board.stacks.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });
    // Build a single contiguous 31-cell territory block on hex8 (threshold=31)
    // using all hex8 cells with x >= 0 (except (0,0,0) which has a stack) plus a few connected neighbors.
    const radius = 4;
    const contiguous: string[] = [];
    for (let x = -radius; x <= radius; x++) {
      for (let y = -radius; y <= radius; y++) {
        const z = -x - y;
        if (Math.abs(z) > radius) continue;
        if (x === 0 && y === 0 && z === 0) continue;
        if (contiguous.length < 32 && x >= 0) {
          contiguous.push(`${x},${y},${z}`);
        }
      }
    }
    // Add connected x=-1 cells to exceed 31 cells in one connected component
    for (const extra of ['-1,0,1', '-1,1,0', '-1,2,-1', '-1,3,-2', '-1,4,-3']) {
      if (contiguous.length < 32) contiguous.push(extra);
    }
    for (const k of contiguous) {
      state.board.collapsedSpaces.set(k, 1);
    }
    state.players[0].territorySpaces = contiguous.length;

    const victoryState = toVictoryState(state);
    const explanation = victoryState.gameEndExplanation;
    expect(explanation).toBeDefined();
    expect(explanation?.outcomeType).toBe('territory_control');
    // Before fix, parsePositionKey dropped z on hex8 so all 32 contiguous cells became
    // 32 disconnected size-1 islands and set primaryConceptId = 'territory_mini_regions'!
    expect(explanation?.primaryConceptId).not.toBe('territory_mini_regions');
  });
});
