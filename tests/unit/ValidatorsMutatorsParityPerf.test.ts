/**
 * RED->GREEN correctness and parity tests for shared TS engine validators & mutators:
 * 1. MovementValidator.ts: 2D hex z-inference in direction check (from/to missing z)
 * 2. LineValidator.ts: 2D/3D hex marker key lookup + non-overlength MINIMUM_COLLAPSE INVALID_SELECTION
 * 3. CaptureValidator.ts: missing from/to/captureTarget defensive guard (no TypeError crash)
 * 4. TerritoryValidator.ts: 2D/3D hex stack key lookup in validateEliminateStack
 * 5. LineMutator.ts: already-collapsed/duplicate double-counting + hex 2D/3D ghost marker/stack cleanup
 * 6. TerritoryMutator.ts: already-collapsed/duplicate double-counting in mutateProcessTerritory
 * 7. TerritoryMutator.ts: mutateEliminateStack recovery uses action.playerId (not opponent topRingOwner)
 *    and guards undefined totalRingsEliminated against NaN
 * 8. MovementMutator.ts: guards undefined totalRingsEliminated against NaN on marker-landing elimination
 * 9. PlacementMutator.ts & TurnMutator.ts: hex 2D/3D marker exclusivity & numPlayers===0 NaN guard
 */

import { validatePlacementOnBoard } from '../../src/shared/engine/validators/PlacementValidator';
import { validateCapture } from '../../src/shared/engine/validators/CaptureValidator';
import {
  validateChooseLineReward,
  validateProcessLine,
} from '../../src/shared/engine/validators/LineValidator';
import { validateMovement } from '../../src/shared/engine/validators/MovementValidator';
import { validateEliminateStack } from '../../src/shared/engine/validators/TerritoryValidator';
import {
  mutateChooseLineReward,
  mutateProcessLine,
} from '../../src/shared/engine/mutators/LineMutator';
import { mutateMovement } from '../../src/shared/engine/mutators/MovementMutator';
import { applyPlacementOnBoard } from '../../src/shared/engine/mutators/PlacementMutator';
import {
  mutateEliminateStack,
  mutateProcessTerritory,
} from '../../src/shared/engine/mutators/TerritoryMutator';
import { mutateTurnChange } from '../../src/shared/engine/mutators/TurnMutator';
import type { GameState, OvertakingCaptureAction } from '../../src/shared/engine/types';
import type { BoardState } from '../../src/shared/types/game';

function makeState(
  boardType: 'square8' | 'hex8' | 'hexagonal' = 'square8',
  numPlayers = 2,
  currentPhase: GameState['currentPhase'] = 'movement'
): GameState {
  const board: BoardState = {
    type: boardType,
    size: boardType === 'hex8' ? 9 : boardType === 'hexagonal' ? 25 : 8,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: { 1: 0, 2: 0 },
  };
  const players = Array.from({ length: numPlayers }, (_, idx) => ({
    id: `p${idx + 1}`,
    username: `Player ${idx + 1}`,
    type: 'human' as const,
    playerNumber: idx + 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 10,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));

  return {
    id: 'test-vm',
    boardType,
    board,
    players,
    currentPhase,
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: numPlayers,
    totalRingsInPlay: numPlayers * 10,
    totalRingsEliminated: 0,
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
  } as unknown as GameState;
}

describe('Validators correctness & hex 2D/3D parity', () => {
  it('MovementValidator infers z = -x - y for 2D hex positions in direction check', () => {
    const state = makeState('hex8', 2, 'movement');
    // Stack stored under 2D key "1,0" (implied z=-1), moving east to "3,0" (implied z=-3)
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });

    const res = validateMovement(state, {
      type: 'MOVE_STACK',
      playerId: 1,
      from: { x: 1, y: 0 },
      to: { x: 3, y: 0 },
    });
    expect(res.valid).toBe(true);

    // Must NOT jump over a 3D-keyed intermediate collapsed space or blocking stack
    state.board.collapsedSpaces.set('2,0,-2', 2);
    const blocked = validateMovement(state, {
      type: 'MOVE_STACK',
      playerId: 1,
      from: { x: 1, y: 0 },
      to: { x: 3, y: 0 },
    });
    expect(blocked.valid).toBe(false);
    expect(blocked).toMatchObject({ valid: false, code: 'PATH_BLOCKED' });
  });

  it('LineValidator resolves 2D/3D hex marker keys and rejects MINIMUM_COLLAPSE on non-overlength lines', () => {
    const state = makeState('hex8', 2, 'line_processing');
    // Markers stored under 2D "x,y" keys while formedLine carries 3D {x,y,z} positions
    const hexLine = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ];
    for (const p of hexLine) {
      state.board.markers.set(`${p.x},${p.y}`, { player: 1, position: p, type: 'regular' });
    }
    state.board.formedLines = [
      { player: 1, length: 4, direction: { x: 1, y: 0, z: -1 }, positions: hexLine },
    ];

    expect(
      validateProcessLine(state, { type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 }).valid
    ).toBe(true);
    expect(
      validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        selection: 'COLLAPSE_ALL',
      }).valid
    ).toBe(true);

    // Non-overlength line (< requiredLength=4) must return INVALID_SELECTION for MINIMUM_COLLAPSE
    const stateShort = makeState('square8', 2, 'line_processing');
    const shortLine = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 0 },
    ];
    for (const p of shortLine) {
      stateShort.board.markers.set(`${p.x},${p.y}`, { player: 1, position: p, type: 'regular' });
    }
    stateShort.board.formedLines = [
      { player: 1, length: 3, direction: { x: 1, y: 0 }, positions: shortLine },
    ];
    const shortRes = validateChooseLineReward(stateShort, {
      type: 'CHOOSE_LINE_REWARD',
      playerId: 1,
      lineIndex: 0,
      selection: 'MINIMUM_COLLAPSE',
    });
    expect(shortRes.valid).toBe(false);
    expect(shortRes).toMatchObject({ valid: false, code: 'INVALID_SELECTION' });
  });

  it('CaptureValidator cleanly returns INVALID_POSITION instead of throwing when positions are missing', () => {
    const state = makeState('square8', 2, 'movement');
    const badAction = {
      type: 'OVERTAKING_CAPTURE',
      playerId: 1,
      from: { x: 0, y: 0 },
      captureTarget: { x: 1, y: 0 },
    } as unknown as OvertakingCaptureAction;

    const res = validateCapture(state, badAction);
    expect(res.valid).toBe(false);
    expect(res).toMatchObject({ valid: false, code: 'INVALID_POSITION' });
  });

  it('TerritoryValidator resolves alternate 2D/3D hex stack keys in validateEliminateStack', () => {
    const state = makeState('hex8', 2, 'territory_processing');
    state.board.stacks.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });

    const res = validateEliminateStack(state, {
      type: 'ELIMINATE_STACK',
      playerId: 1,
      stackPosition: { x: 1, y: 0 }, // 2D hex key for 3D-stored stack
    });
    expect(res.valid).toBe(true);
  });
});

describe('Mutators correctness, NaN safety & hex 2D/3D parity', () => {
  it('LineMutator avoids double-counting already-collapsed spaces and deletes 2D hex ghost markers', () => {
    const state = makeState('hex8', 2, 'line_processing');
    const hexLine = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ];
    // Pre-collapse (0,0,0) and store remaining markers under 2D "x,y" keys
    state.board.collapsedSpaces.set('0,0,0', 1);
    state.players[0].territorySpaces = 1;
    state.board.markers.set('1,0', { player: 1, position: { x: 1, y: 0, z: -1 }, type: 'regular' });
    state.board.markers.set('2,0', { player: 1, position: { x: 2, y: 0, z: -2 }, type: 'regular' });
    state.board.markers.set('3,0', { player: 1, position: { x: 3, y: 0, z: -3 }, type: 'regular' });
    state.board.formedLines = [
      { player: 1, length: 4, direction: { x: 1, y: 0, z: -1 }, positions: hexLine },
    ];

    const next = mutateProcessLine(state, { type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 });
    expect(next.board.markers.has('1,0')).toBe(false);
    expect(next.board.markers.has('2,0')).toBe(false);
    expect(next.board.markers.has('3,0')).toBe(false);
    expect(next.players[0].territorySpaces).toBe(4); // 1 existing + 3 newly collapsed (not 5!)

    // Duplicate positions in MINIMUM_COLLAPSE must not double-count territorySpaces either
    const stateDup = makeState('square8', 2);
    stateDup.board.formedLines = [
      {
        player: 1,
        length: 5,
        direction: { x: 1, y: 0 },
        positions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
          { x: 4, y: 0 },
        ],
      },
    ];
    const nextDup = mutateChooseLineReward(stateDup, {
      type: 'CHOOSE_LINE_REWARD',
      playerId: 1,
      lineIndex: 0,
      selection: 'MINIMUM_COLLAPSE',
      collapsedPositions: [
        { x: 0, y: 0 },
        { x: 0, y: 0 },
        { x: 1, y: 0 },
      ],
    });
    expect(nextDup.players[0].territorySpaces).toBe(2);
  });

  it('TerritoryMutator.mutateProcessTerritory avoids double-counting already-collapsed spaces', () => {
    const state = makeState('square8', 2, 'territory_processing');
    state.board.collapsedSpaces.set('0,0', 1);
    state.players[0].territorySpaces = 1;
    state.board.territories.set('reg-1', {
      spaces: [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
      ],
      controllingPlayer: 1,
      isDisconnected: true,
    });

    const next = mutateProcessTerritory(state, {
      type: 'PROCESS_TERRITORY',
      playerId: 1,
      regionId: 'reg-1',
    });
    // Only (1,0) was newly collapsed -> 1 existing + 1 new = 2 (not 3!)
    expect(next.players[0].territorySpaces).toBe(2);
  });

  it('TerritoryMutator.mutateEliminateStack uses action.playerId for recovery extraction and avoids NaN totalRingsEliminated', () => {
    const state = makeState('square8', 2, 'territory_processing');
    // Simulate optional/missing totalRingsEliminated on engine state
    delete (state as unknown as Record<string, unknown>)['totalRingsEliminated'];
    // Opponent (player 2) controls stack [2, 1] containing player 1's buried ring
    state.board.stacks.set('2,2', {
      position: { x: 2, y: 2 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const next = mutateEliminateStack(state, {
      type: 'ELIMINATE_STACK',
      playerId: 1,
      stackPosition: { x: 2, y: 2 },
      eliminationContext: 'recovery',
    });

    // Player 1's buried ring must be extracted, leaving [2] controlled by player 2
    expect(next.board.stacks.get('2,2')?.rings).toEqual([2]);
    expect(next.players[0].eliminatedRings).toBe(1);
    expect(next.players[1].eliminatedRings).toBe(0);
    expect((next as unknown as { totalRingsEliminated: number }).totalRingsEliminated).toBe(1);
  });

  it('MovementMutator avoids NaN totalRingsEliminated when totalRingsEliminated is initially undefined', () => {
    const state = makeState('square8', 2);
    delete (state as unknown as Record<string, unknown>)['totalRingsEliminated'];
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    state.board.markers.set('2,0', { player: 2, position: { x: 2, y: 0 }, type: 'regular' });

    const next = mutateMovement(state, {
      type: 'MOVE_STACK',
      playerId: 1,
      from: { x: 0, y: 0 },
      to: { x: 2, y: 0 },
    });
    expect((next as unknown as { totalRingsEliminated: number }).totalRingsEliminated).toBe(1);
  });

  it('PlacementMutator enforces 2D/3D hex marker exclusivity and TurnMutator avoids NaN on 0 players', () => {
    const hexState = makeState('hex8', 2);
    // Marker stored under 2D key "1,0" while placement happens at 3D { x: 1, y: 0, z: -1 }
    hexState.board.markers.set('1,0', {
      player: 2,
      position: { x: 1, y: 0, z: -1 },
      type: 'regular',
    });
    const updatedBoard = applyPlacementOnBoard(hexState.board, { x: 1, y: 0, z: -1 }, 1, 1);
    expect(updatedBoard.markers.has('1,0')).toBe(false);
    expect(updatedBoard.stacks.has('1,0,-1')).toBe(true);

    // TurnMutator with 0 players must not produce currentPlayer=NaN
    const emptyPlayersState = makeState('square8', 0);
    const nextTurn = mutateTurnChange(emptyPlayersState);
    expect(Number.isNaN(nextTurn.currentPlayer)).toBe(false);
  });
});

describe('Validated hex actions use the same cell during mutation', () => {
  it.each(['hex8', 'hexagonal'] as const)(
    'rejects placement on a collapsed cube cell from axial input on %s',
    (type) => {
      const state = makeState(type, 2, 'ring_placement');
      state.board.collapsedSpaces.set('1,0,-1', 2);
      expect(
        validatePlacementOnBoard(state.board, { x: 1, y: 0 }, 1, {
          boardType: type,
          player: 1,
          ringsInHand: 10,
          ringsPerPlayerCap: 18,
        })
      ).toMatchObject({ valid: false, code: 'COLLAPSED_SPACE' });
    }
  );
  it.each(['hex8', 'hexagonal'] as const)(
    'handles mixed keys throughout movement on %s',
    (type) => {
      const state = makeState(type, 2, 'movement');
      state.board.stacks.set('1,0,-1', {
        position: { x: 1, y: 0, z: -1 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });
      state.board.markers.set('3,0,-3', {
        player: 2,
        position: { x: 3, y: 0, z: -3 },
        type: 'regular',
      });
      const move = {
        type: 'MOVE_STACK' as const,
        playerId: 1,
        from: { x: 1, y: 0 },
        to: { x: 3, y: 0 },
      };
      expect(validateMovement(state, move).valid).toBe(true);
      const next = mutateMovement(state, move);
      expect(next.board.stacks.size).toBe(1);
      expect([...next.board.stacks.values()][0].rings).toEqual([1]);
      expect(next.board.markers.has('3,0,-3')).toBe(false);
      expect(state.board.stacks.get('1,0,-1')?.rings).toEqual([1, 1]);
      expect(state.board.markers.size).toBe(1);
    }
  );

  it('applies a validated elimination to a 2D stack from a 3D request', () => {
    const state = makeState('hex8', 2, 'territory_processing');
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [1, 2],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 1,
    });
    const action = {
      type: 'ELIMINATE_STACK' as const,
      playerId: 1,
      stackPosition: { x: 1, y: 0, z: -1 },
    };
    expect(validateEliminateStack(state, action).valid).toBe(true);
    const next = mutateEliminateStack(state, action);
    expect(next.board.stacks.get('1,0')?.rings).toEqual([2]);
    expect(state.board.stacks.get('1,0')?.rings).toEqual([1, 2]);
  });

  it('collapses a mixed-key region only once and removes its 2D border marker', () => {
    const state = makeState('hex8', 2);
    state.board.collapsedSpaces.set('1,0', 2);
    state.board.markers.set('0,1', { player: 1, position: { x: 0, y: 1 }, type: 'regular' });
    state.board.territories.set('a', {
      spaces: [
        { x: 1, y: 0, z: -1 },
        { x: 0, y: 0 },
        { x: 0, y: 0, z: 0 },
      ],
      controllingPlayer: 1,
      isDisconnected: true,
    });
    const next = mutateProcessTerritory(state, {
      type: 'PROCESS_TERRITORY',
      playerId: 1,
      regionId: 'a',
    });
    expect(next.board.collapsedSpaces.size).toBe(3);
    expect(next.board.collapsedSpaces.get('1,0')).toBe(2);
    expect(next.players[0].territorySpaces).toBe(2);
    expect(next.board.markers.size).toBe(0);
    expect(state.board.markers.size).toBe(1);
  });

  it('extends an existing stack without creating a second key for it', () => {
    const state = makeState('hex8', 2);
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const next = applyPlacementOnBoard(state.board, { x: 1, y: 0, z: -1 }, 1, 1);
    expect(next.stacks.size).toBe(1);
    expect(next.stacks.get('1,0')?.rings).toEqual([1, 2]);
  });
});
