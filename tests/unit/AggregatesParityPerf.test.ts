/**
 * RED->GREEN correctness and parity tests for shared TS engine aggregates:
 * - EliminationAggregate (buriedRingIndex direct indexing & negative/top-ring rejection)
 * - MovementAggregate (markerEffectsApplied when flipping opponent markers)
 * - CaptureAggregate (2D hex z-inference in enumerateCaptureMoves; missing move.to guard)
 * - LineAggregate (hex z===0 falsy bug in isValidBoardPosition; sub-threshold line
 *   validation/mutation in 2p games; already-collapsed double-counting & hex 2D/3D ghost
 *   markers in collapseLinePositions/executeLineCollapse; 2D hex lookup in findLinesContainingPosition)
 */

import { eliminateFromStack } from '../../src/shared/engine/aggregates/EliminationAggregate';
import { applySimpleMovement } from '../../src/shared/engine/aggregates/MovementAggregate';
import {
  applyCapture,
  enumerateCaptureMoves,
} from '../../src/shared/engine/aggregates/CaptureAggregate';
import {
  applyChooseLineRewardDecision,
  applyLineCollapse,
  applyProcessLineDecision,
  findAllLines,
  findLineInDirection,
  findLinesContainingPosition,
  mutateChooseLineReward,
  mutateProcessLine,
  validateChooseLineReward,
  validateProcessLine,
} from '../../src/shared/engine/aggregates/LineAggregate';
import type { BoardState, GameState, Move, Position, RingStack } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

function makeBoard(type: 'square8' | 'hex8' = 'square8'): BoardState {
  return {
    type,
    size: type === 'hex8' ? 9 : 8,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: { 1: 0, 2: 0 },
  };
}

function makeGameState(type: 'square8' | 'hex8' = 'square8', numPlayers = 2): GameState {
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
    id: 'test-game',
    boardType: type,
    board: makeBoard(type),
    players,
    currentPhase: 'line_processing',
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
  };
}

describe('EliminationAggregate buriedRingIndex correctness', () => {
  it('accepts direct buriedRingIndex into stack.rings and rejects top-ring (0) or negative indices', () => {
    const board = makeBoard('square8');
    // Index 0 = top ring (p2), index 1 = buried p1, indices 2 & 3 = p2
    const stack: RingStack = {
      position: { x: 2, y: 2 },
      rings: [2, 1, 2, 2],
      stackHeight: 4,
      capHeight: 1,
      controllingPlayer: 2,
    };
    board.stacks.set('2,2', stack);

    // Direct buriedRingIndex=1 points to p1's buried ring -> must succeed and remove index 1
    const ok = eliminateFromStack({
      context: 'recovery',
      player: 1,
      stackPosition: { x: 2, y: 2 },
      board,
      buriedRingIndex: 1,
    });
    expect(ok.success).toBe(true);
    expect(ok.ringsEliminated).toBe(1);
    expect(ok.updatedStack?.rings).toEqual([2, 2, 2]);

    // Index 0 is the TOP ring (even when stack has another buried ring of player 1 at index 3) -> must fail!
    const board2 = makeBoard('square8');
    board2.stacks.set('2,2', {
      position: { x: 2, y: 2 },
      rings: [2, 1, 2, 1],
      stackHeight: 4,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const topAttempt = eliminateFromStack({
      context: 'recovery',
      player: 1,
      stackPosition: { x: 2, y: 2 },
      board: board2,
      buriedRingIndex: 0,
    });
    expect(topAttempt.success).toBe(false);

    // Negative index must fail!
    const negAttempt = eliminateFromStack({
      context: 'recovery',
      player: 1,
      stackPosition: { x: 2, y: 2 },
      board: board2,
      buriedRingIndex: -1,
    });
    expect(negAttempt.success).toBe(false);
  });
});

describe('MovementAggregate markerEffectsApplied on opponent marker flip', () => {
  it('reports markerEffectsApplied=true when passing over and flipping an opponent marker', () => {
    const state = makeGameState('square8', 2);
    state.currentPhase = 'movement';
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    // Opponent marker along path at (1,0); landing at (2,0) is empty
    state.board.markers.set('1,0', {
      player: 2,
      position: { x: 1, y: 0 },
      type: 'regular',
    });

    const outcome = applySimpleMovement(state, {
      from: { x: 0, y: 0 },
      to: { x: 2, y: 0 },
      player: 1,
    });
    expect(outcome.nextState.board.markers.get('1,0')?.player).toBe(1);
    expect(outcome.markerEffectsApplied).toBe(true);
  });
});

describe('CaptureAggregate hex 2D z-inference and missing move.to guard', () => {
  it('infers z = -x - y for 2D hex origin in enumerateCaptureMoves', () => {
    const board = makeBoard('hex8');
    // Attacker at (1, 0, -1), target at (2, 0, -2), empty landing at (3, 0, -3)
    board.stacks.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    board.stacks.set('2,0,-2', {
      position: { x: 2, y: 0, z: -2 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const adapters = {
      isValidPosition: (pos: Position) => {
        const z = pos.z ?? -pos.x - pos.y;
        return (
          Math.abs(pos.x) <= 4 &&
          Math.abs(pos.y) <= 4 &&
          Math.abs(z) <= 4 &&
          pos.x + pos.y + z === 0
        );
      },
      isCollapsedSpace: (pos: Position) => board.collapsedSpaces.has(positionToString(pos)),
      getStackAt: (pos: Position) => {
        const z = pos.z ?? -pos.x - pos.y;
        const s = board.stacks.get(`${pos.x},${pos.y},${z}`);
        return s
          ? {
              controllingPlayer: s.controllingPlayer,
              capHeight: s.capHeight,
              stackHeight: s.stackHeight,
            }
          : undefined;
      },
      getMarkerOwner: (pos: Position) => board.markers.get(positionToString(pos))?.player,
    };

    // Pass 2D hex origin { x: 1, y: 0 } (z omitted)
    const captures = enumerateCaptureMoves('hex8', { x: 1, y: 0 }, 1, adapters, 1);
    expect(captures.length).toBeGreaterThan(0);
    expect(captures[0].captureTarget).toEqual({ x: 2, y: 0, z: -2 });
    expect(captures[0].to).toEqual({ x: 3, y: 0, z: -3 });
  });

  it('cleanly rejects applyCapture when move.to is missing', () => {
    const state = makeGameState('square8', 2);
    const badMove = {
      id: 'cap-no-to',
      type: 'overtaking_capture',
      player: 1,
      from: { x: 0, y: 0 },
      captureTarget: { x: 1, y: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const res = applyCapture(state, badMove);
    expect(res.success).toBe(false);
    if (!res.success) {
      expect(res.reason).toContain('Move.to');
    }
  });
});

describe('LineAggregate correctness and hex parity', () => {
  it('rejects off-plane hex position with explicit z=0 when x+y+0 !== 0', () => {
    const board = makeBoard('hex8');
    // Put a marker under 2D key '2,1' and step from an off-plane start (1,1,0).
    // With `position.z || -q - r`, { x: 2, y: 1, z: 0 } was treated as valid (s=-3)
    // and matched the 2D key '2,1' even though x+y+z = 3 !== 0!
    board.markers.set('2,1', { player: 1, position: { x: 2, y: 1, z: -3 }, type: 'regular' });
    const line = findLineInDirection({ x: 1, y: 1, z: 0 }, { x: 1, y: 0, z: 0 }, 1, board);
    expect(line).toHaveLength(1);
  });

  it('rejects an indexed short line for either collapse option and for processing', () => {
    const state = makeGameState('square8', 2); // requiredLength = 4 for 2p square8
    state.currentPhase = 'line_processing';
    state.board.formedLines = [
      {
        player: 1,
        length: 3,
        direction: { x: 1, y: 0 },
        positions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
        ],
      },
    ];

    for (const position of state.board.formedLines[0].positions) {
      state.board.markers.set(positionToString(position), { player: 1, position, type: 'regular' });
    }
    const collapse = applyLineCollapse(state, {
      player: 1,
      line: state.board.formedLines[0],
      lineIndex: 0,
      selection: 'COLLAPSE_ALL',
    });
    expect(collapse.success).toBe(false);
    expect(state.board.collapsedSpaces.size).toBe(0);

    const res = validateChooseLineReward(state, {
      type: 'CHOOSE_LINE_REWARD',
      playerId: 1,
      lineIndex: 0,
      selection: 'MINIMUM_COLLAPSE',
    });
    expect(res.valid).toBe(false);
    expect(res.code).toBe('INVALID_SELECTION');
    expect(
      validateProcessLine(state, { type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 }).valid
    ).toBe(false);
    // Keep mutateProcessLine imported/exercised on a valid 4-marker line
    const state4 = makeGameState('square8', 2);
    state4.board.formedLines = [
      {
        player: 1,
        length: 4,
        direction: { x: 1, y: 0 },
        positions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
        ],
      },
    ];
    expect(
      validateProcessLine(state4, { type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 }).valid
    ).toBe(true);
    expect(
      mutateProcessLine(state4, { type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 }).board
        .collapsedSpaces.size
    ).toBe(4);
  });

  it('does not double-count already-collapsed spaces in collapseLinePositions or executeLineCollapse, and clears 2D hex ghost markers', () => {
    // 1. applyProcessLineDecision / collapseLinePositions with 1 already-collapsed cell
    const state1 = makeGameState('square8', 2);
    const linePositions = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 0 },
      { x: 3, y: 0 },
    ];
    state1.board.collapsedSpaces.set('0,0', 1);
    state1.players[0].territorySpaces = 1;
    for (const p of linePositions.slice(1)) {
      state1.board.markers.set(positionToString(p), { player: 1, position: p, type: 'regular' });
    }
    const lineInfo = {
      player: 1,
      length: 4,
      direction: { x: 1, y: 0 },
      positions: linePositions,
    };
    const move: Move = {
      id: 'pl-1',
      type: 'process_line',
      player: 1,
      to: { x: 0, y: 0 },
      formedLines: [lineInfo],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    const out1 = applyProcessLineDecision(state1, move);
    // Only 3 newly collapsed spaces -> territorySpaces should be 1 + 3 = 4 (not 5!)
    expect(out1.nextState.players[0].territorySpaces).toBe(4);

    // 2. mutateChooseLineReward / executeLineCollapse on hex8 with 2D "x,y" ghost markers + already-collapsed cell
    const stateHex = makeGameState('hex8', 2);
    const hexLine = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ];
    // Store markers under 2D "x,y" keys and pre-collapse (0,0,0)
    stateHex.board.collapsedSpaces.set('0,0,0', 1);
    stateHex.players[0].territorySpaces = 1;
    stateHex.board.markers.set('1,0', {
      player: 1,
      position: { x: 1, y: 0, z: -1 },
      type: 'regular',
    });
    stateHex.board.markers.set('2,0', {
      player: 1,
      position: { x: 2, y: 0, z: -2 },
      type: 'regular',
    });
    stateHex.board.markers.set('3,0', {
      player: 1,
      position: { x: 3, y: 0, z: -3 },
      type: 'regular',
    });
    stateHex.board.formedLines = [
      { player: 1, length: 4, direction: { x: 1, y: 0, z: -1 }, positions: hexLine },
    ];

    const outHex = mutateChooseLineReward(stateHex, {
      type: 'CHOOSE_LINE_REWARD',
      playerId: 1,
      lineIndex: 0,
      selection: 'COLLAPSE_ALL',
    });
    expect(outHex.board.markers.has('1,0')).toBe(false);
    expect(outHex.board.markers.has('2,0')).toBe(false);
    expect(outHex.board.markers.has('3,0')).toBe(false);
    expect(outHex.players[0].territorySpaces).toBe(4);
  });

  it('finds hex lines when findLinesContainingPosition is given a 2D {x, y} position', () => {
    const state = makeGameState('hex8', 2);
    for (const [x, y, z] of [
      [0, 0, 0],
      [1, 0, -1],
      [2, 0, -2],
      [3, 0, -3],
    ]) {
      state.board.markers.set(`${x},${y},${z}`, {
        player: 1,
        position: { x, y, z },
        type: 'regular',
      });
    }

    const lines3D = findLinesContainingPosition(state, { x: 1, y: 0, z: -1 });
    const lines2D = findLinesContainingPosition(state, { x: 1, y: 0 });
    expect(lines3D).toHaveLength(1);
    expect(lines2D).toHaveLength(1);
    expect(findAllLines(state.board)).toHaveLength(1);

    // Also verify applyChooseLineRewardDecision preserves exact behavior
    const res = applyChooseLineRewardDecision(state, {
      id: 'clo-1',
      type: 'choose_line_option',
      player: 1,
      to: { x: 0, y: 0, z: 0 },
      formedLines: lines3D,
      collapsedMarkers: lines3D[0].positions,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    });
    expect(res.nextState.players[0].territorySpaces).toBe(4);
  });
});
