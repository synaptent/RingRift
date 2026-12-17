/*
 * Extended orchestrator-focused contract vector generator.
 *
 * Generates additional v2 contract vectors for long-tail scenarios defined in
 * CONTRACT_VECTORS_DESIGN.md / PYTHON_PARITY_REQUIREMENTS.md, using the
 * canonical shared orchestrator (processTurn).
 *
 * P18.5-2 scope:
 * - Family A: Chain capture (deep linear sequences) on square8, square19, hex.
 *   Output bundle:
 *     - tests/fixtures/contract-vectors/v2/chain_capture_long_tail.vectors.json
 *
 * - Family B: Forced elimination (monotone chains, ANM, territory-elimination).
 *   Output bundle:
 *     - tests/fixtures/contract-vectors/v2/forced_elimination.vectors.json
 *
 * - Family C: Territory and line endgame (overlong line + territory, swings).
 *   Output bundle:
 *     - tests/fixtures/contract-vectors/v2/territory_line_endgame.vectors.json
 *
 * - Family D: Hex edge cases (edge/corner geometries, 3p scenarios).
 *   Output bundle:
 *     - tests/fixtures/contract-vectors/v2/hex_edge_cases.vectors.json
 */

import { runGenerator, type BundleUpdates } from './contractVectorBundles';

import type {
  BoardType,
  TimeControl,
  Player,
  GameState,
  Position,
  Move,
} from '../src/shared/types/game';
import { BOARD_CONFIGS, positionToString } from '../src/shared/types/game';

import { buildTerritoryBundles } from './generate-territory-contract-vectors';
import { createInitialGameState } from '../src/shared/engine/initialState';
import { getValidMoves, processTurn } from '../src/shared/engine/orchestration/turnOrchestrator';
import {
  createContractTestVector,
  type ContractTestVector,
} from '../src/shared/engine/contracts/testVectorGenerator';

const TIME_CONTROL: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

const BASE_PLAYERS: Player[] = [
  {
    id: 'p1',
    username: 'Player 1',
    type: 'human',
    playerNumber: 1,
    isReady: true,
    timeRemaining: TIME_CONTROL.initialTime * 1000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
  {
    id: 'p2',
    username: 'Player 2',
    type: 'human',
    playerNumber: 2,
    isReady: true,
    timeRemaining: TIME_CONTROL.initialTime * 1000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  },
];

/**
 * Create a minimal GameState suitable for capture-chain scenarios for the
 * specified board type, with empty board geometry that callers can populate.
 */
function createBaseChainCaptureState(gameId: string, boardType: BoardType): GameState {
  const initial = createInitialGameState(
    gameId,
    boardType,
    BASE_PLAYERS,
    TIME_CONTROL,
    false
  ) as unknown as GameState;

  initial.currentPlayer = 1;
  initial.currentPhase = 'movement';
  initial.gameStatus = 'active';

  initial.board.stacks.clear();
  initial.board.markers.clear();
  initial.board.collapsedSpaces.clear();
  initial.board.territories = new Map();
  initial.board.formedLines = [];
  initial.board.eliminatedRings = { 1: 0, 2: 0 };

  initial.totalRingsEliminated = 0;
  initial.players = initial.players.map((p) => ({
    ...p,
    ringsInHand: BOARD_CONFIGS[boardType].ringsPerPlayer,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));

  return initial;
}

/**
 * Helper to post-process a generated vector so that:
 * - ID matches the design doc.
 * - Category is forced to 'chain_capture'.
 * - status matches the actual ProcessTurnResult.status.
 * - sequence tag is attached.
 */
function finalizeChainCaptureVector(
  vector: ContractTestVector,
  id: string,
  description: string,
  sequenceTag: string,
  status: 'complete' | 'awaiting_decision'
): ContractTestVector {
  vector.id = id;
  vector.createdAt = '2026-12-16T05:39:50.000Z';
  vector.category = 'chain_capture';
  vector.description = description;
  vector.expectedOutput.status = status;

  const baseTags = vector.tags ?? [];
  const tags = new Set<string>([
    'chain_capture',
    'orchestrator',
    'parity',
    sequenceTag,
    ...baseTags,
  ]);
  vector.tags = Array.from(tags);

  return vector;
}

/** Reserve only the rings still off the board in these mid-turn fixtures. */
function countCaptureReserves(state: GameState): void {
  for (const stack of state.board.stacks.values()) {
    for (const owner of stack.rings) {
      state.players[owner - 1].ringsInHand -= 1;
    }
  }
}

/**
 * Family A1/A2 – Linear depth-3 chain on square8 / square19.
 *
 * Geometry (square boards):
 * - Attacker (P1) at (3,3), height 3.
 * - Targets (P2) at:
 *   - t1 = (5,3)
 *   - t2 = (7,5)
 *   - t3 = (5,7)
 *
 * Segments:
 *   1. from (3,3) over t1 to (7,3)
 *   2. from (7,3) over t2 to (7,7)
 *   3. from (7,7) over t3 to (2,7), five cells for the now five-ring stack
 */
function buildChainCaptureDepth3LinearSquare(boardType: BoardType): ContractTestVector[] {
  if (boardType !== 'square8' && boardType !== 'square19') {
    throw new Error(`buildChainCaptureDepth3LinearSquare: unsupported boardType ${boardType}`);
  }

  const sequenceTag = `sequence:chain_capture.depth3.linear.${boardType}`;
  const vectors: ContractTestVector[] = [];

  const state0 = createBaseChainCaptureState(`contract-chain-depth3-${boardType}`, boardType);
  const board = state0.board;

  const attackerPos: Position = { x: 3, y: 3 };
  const t1Pos: Position = { x: 5, y: 3 };
  const t2Pos: Position = { x: 7, y: 5 };
  const t3Pos: Position = { x: 5, y: 7 };

  board.stacks.set(positionToString(attackerPos), {
    position: attackerPos,
    rings: [1, 1, 1],
    stackHeight: 3,
    capHeight: 3,
    controllingPlayer: 1,
  } as any);

  board.stacks.set(positionToString(t1Pos), {
    position: t1Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  board.stacks.set(positionToString(t2Pos), {
    position: t2Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  board.stacks.set(positionToString(t3Pos), {
    position: t3Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  countCaptureReserves(state0);
  // --- Segment 1 ---
  const move1: Move = {
    id: `chain-depth3-${boardType}-seg1`,
    type: 'overtaking_capture',
    player: 1,
    from: attackerPos,
    captureTarget: t1Pos,
    to: { x: 7, y: 3 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  } as Move;

  const result1 = processTurn(state0, move1);
  const v1 = createContractTestVector(state0, move1, result1.nextState, {
    description: `Depth-3 chain capture on ${boardType}, segment 1`,
    tags: [sequenceTag],
    source: 'generated',
  });

  const idSuffix = boardType === 'square8' ? 'square8' : 'square19';
  finalizeChainCaptureVector(
    v1,
    `chain_capture.depth3.segment1.${idSuffix}`,
    `Depth-3 chain capture on ${boardType}, first segment`,
    sequenceTag,
    result1.status
  );
  vectors.push(v1);

  // --- Segment 2 ---
  const state1 = result1.nextState;
  const move2: Move = {
    id: `chain-depth3-${boardType}-seg2`,
    type: 'continue_capture_segment',
    player: 1,
    from: { x: 7, y: 3 },
    captureTarget: t2Pos,
    to: { x: 7, y: 7 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 2,
  } as Move;

  const result2 = processTurn(state1, move2);
  const v2 = createContractTestVector(state1, move2, result2.nextState, {
    description: `Depth-3 chain capture on ${boardType}, segment 2`,
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v2,
    `chain_capture.depth3.segment2.${idSuffix}`,
    `Depth-3 chain capture on ${boardType}, second segment`,
    sequenceTag,
    result2.status
  );
  vectors.push(v2);

  // --- Segment 3 ---
  const state2 = result2.nextState;
  const move3: Move = {
    id: `chain-depth3-${boardType}-seg3`,
    type: 'continue_capture_segment',
    player: 1,
    from: { x: 7, y: 7 },
    captureTarget: t3Pos,
    to: { x: 2, y: 7 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 3,
  } as Move;

  const result3 = processTurn(state2, move3);
  const v3 = createContractTestVector(state2, move3, result3.nextState, {
    description: `Depth-3 chain capture on ${boardType}, segment 3 (terminal)`,
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v3,
    `chain_capture.depth3.segment3.${idSuffix}`,
    `Depth-3 chain capture on ${boardType}, final segment`,
    sequenceTag,
    result3.status
  );
  vectors.push(v3);

  return vectors;
}

/**
 * Family A3 – Linear depth-3 chain on hexagonal board.
 *
 * Geometry (cube coordinates):
 * - Attacker (P1) at (0,0,0), height 3.
 * - Targets (P2) along a single axial direction:
 *   - t1 = (1,0,-1)
 *   - t2 = (4,0,-4)
 *   - t3 = (8,0,-8)
 *
 * Segments:
 *   1. from (0,0,0) over t1 to (3,0,-3)
 *   2. from (3,0,-3) over t2 to (7,0,-7)
 *   3. from (7,0,-7) over t3 to (12,0,-12)
 */
function buildChainCaptureDepth3LinearHex(): ContractTestVector[] {
  const boardType: BoardType = 'hexagonal';
  const sequenceTag = 'sequence:chain_capture.depth3.linear.hexagonal';
  const vectors: ContractTestVector[] = [];

  const state0 = createBaseChainCaptureState('contract-chain-depth3-hexagonal', boardType);
  const board = state0.board;

  const attackerPos: Position = { x: 0, y: 0, z: 0 };
  const t1Pos: Position = { x: 1, y: 0, z: -1 };
  const t2Pos: Position = { x: 4, y: 0, z: -4 };
  const t3Pos: Position = { x: 8, y: 0, z: -8 };

  board.stacks.set(positionToString(attackerPos), {
    position: attackerPos,
    rings: [1, 1, 1],
    stackHeight: 3,
    capHeight: 3,
    controllingPlayer: 1,
  } as any);

  board.stacks.set(positionToString(t1Pos), {
    position: t1Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  board.stacks.set(positionToString(t2Pos), {
    position: t2Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  board.stacks.set(positionToString(t3Pos), {
    position: t3Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  countCaptureReserves(state0);
  // --- Segment 1 ---
  const move1: Move = {
    id: 'chain-depth3-hex-seg1',
    type: 'overtaking_capture',
    player: 1,
    from: attackerPos,
    captureTarget: t1Pos,
    to: { x: 3, y: 0, z: -3 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  } as Move;

  const result1 = processTurn(state0, move1);
  const v1 = createContractTestVector(state0, move1, result1.nextState, {
    description: 'Depth-3 chain capture on hexagonal board, segment 1',
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v1,
    'chain_capture.depth3.segment1.hexagonal',
    'Depth-3 chain capture on hexagonal board, first segment',
    sequenceTag,
    result1.status
  );
  vectors.push(v1);

  // --- Segment 2 ---
  const state1 = result1.nextState;
  const move2: Move = {
    id: 'chain-depth3-hex-seg2',
    type: 'continue_capture_segment',
    player: 1,
    from: { x: 3, y: 0, z: -3 },
    captureTarget: t2Pos,
    to: { x: 7, y: 0, z: -7 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 2,
  } as Move;

  const result2 = processTurn(state1, move2);
  const v2 = createContractTestVector(state1, move2, result2.nextState, {
    description: 'Depth-3 chain capture on hexagonal board, segment 2',
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v2,
    'chain_capture.depth3.segment2.hexagonal',
    'Depth-3 chain capture on hexagonal board, second segment',
    sequenceTag,
    result2.status
  );
  vectors.push(v2);

  // --- Segment 3 ---
  const state2 = result2.nextState;
  const move3: Move = {
    id: 'chain-depth3-hex-seg3',
    type: 'continue_capture_segment',
    player: 1,
    from: { x: 7, y: 0, z: -7 },
    captureTarget: t3Pos,
    to: { x: 12, y: 0, z: -12 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 3,
  } as Move;

  const result3 = processTurn(state2, move3);
  const v3 = createContractTestVector(state2, move3, result3.nextState, {
    description: 'Depth-3 chain capture on hexagonal board, segment 3 (terminal)',
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v3,
    'chain_capture.depth3.segment3.hexagonal',
    'Depth-3 chain capture on hexagonal board, final segment',
    sequenceTag,
    result3.status
  );
  vectors.push(v3);

  return vectors;
}

/**
 * Build all Family A depth-3 linear chain-capture vectors across board types.
 */
function buildChainCaptureLongTailVectors(): ContractTestVector[] {
  const vectors: ContractTestVector[] = [];

  vectors.push(...buildChainCaptureDepth3LinearSquare('square8'));
  vectors.push(...buildChainCaptureDepth3LinearSquare('square19'));
  vectors.push(...buildChainCaptureDepth3LinearHex());

  return vectors;
}

// ============================================================================
// FAMILY B – Forced Elimination Vectors
// ============================================================================

/**
 * Family C1 – Overlong line followed by territory processing (square8).
 *
 * Tests transition from line_processing to territory phase.
 */
export function buildTerritoryLineOverlongSquare8Vectors(): ContractTestVector[] {
  const state = createInitialGameState(
    'contract-territory-line-overlong-square8',
    'square8',
    BASE_PLAYERS.map((p) => ({ ...p })),
    TIME_CONTROL,
    false,
    1
  );
  state.currentPhase = 'line_processing';
  state.gameStatus = 'active';
  for (let x = 0; x < 6; x++) {
    const position = { x, y: 3 };
    state.board.markers.set(positionToString(position), { position, player: 1, type: 'regular' });
  }
  // The overlong line has one full and three contiguous minimum choices.
  const moves = getValidMoves(state);
  if (moves.length !== 4) throw new Error('Expected four choices for six markers');
  return moves.map((move, index) => {
    const full = move.collapsedMarkers?.length === 6;
    const id = full
      ? 'territory_line.overlong_line.step1.square8'
      : 'territory_line.overlong_line.minimum.' + index + '.square8';
    const choice = { ...move, id, timestamp: new Date(0) };
    const result = processTurn(state, choice);
    const next = result.nextState;
    if (
      result.status !== 'awaiting_decision' ||
      next.currentPhase !== 'territory_processing' ||
      next.board.collapsedSpaces.size !== (full ? 6 : 4) ||
      next.board.markers.size !== (full ? 0 : 2)
    ) {
      throw new Error('Incorrect overlong collapse for ' + id);
    }
    const vector = createContractTestVector(state, choice, next, {
      description: full
        ? 'Collapse all six without a controlled stack'
        : 'Collapse four consecutive markers at the selected offset',
      tags: ['overlong_line', 'line', 'territory'],
      source: 'generated',
    });
    vector.id = id;
    vector.createdAt = '2026-12-16T07:13:00.000Z';
    vector.category = 'line_processing';
    vector.expectedOutput.status = result.status;
    vector.expectedOutput.assertions.player1TerritorySpaces = full ? 6 : 4;
    return vector;
  });
}

/**
 * Family D1 – Edge chain capture on hexagonal board.
 *
 * Tests chain capture along hex board edge.
 */
function buildHexEdgeChainVectors(): ContractTestVector[] {
  const sequenceTag = 'sequence:hex_edge_case.edge_chain.hexagonal';
  const vectors: ContractTestVector[] = [];

  const baseState = createBaseChainCaptureState('contract-hex-edge-chain', 'hexagonal');
  const board0 = baseState.board;

  // Stay on the radius-12 edge. The second jump needs three cells.
  const attackerPos: Position = { x: -12, y: 12, z: 0 };
  const t1Pos: Position = { x: -11, y: 12, z: -1 };
  const t2Pos: Position = { x: -9, y: 12, z: -3 };

  board0.stacks.set(positionToString(attackerPos), {
    position: attackerPos,
    rings: [1, 1],
    stackHeight: 2,
    capHeight: 2,
    controllingPlayer: 1,
  } as any);

  board0.stacks.set(positionToString(t1Pos), {
    position: t1Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  board0.stacks.set(positionToString(t2Pos), {
    position: t2Pos,
    rings: [2],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 2,
  } as any);

  countCaptureReserves(baseState);
  // Segment 1
  const move1: Move = {
    id: 'hex-edge-chain-seg1',
    type: 'overtaking_capture',
    player: 1,
    from: attackerPos,
    captureTarget: t1Pos,
    to: { x: -10, y: 12, z: -2 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  } as Move;

  const result1 = processTurn(baseState, move1);
  const v1 = createContractTestVector(baseState, move1, result1.nextState, {
    description: 'Hex edge chain capture segment 1',
    tags: [sequenceTag],
    source: 'generated',
  });

  finalizeChainCaptureVector(
    v1,
    'hex_edge_case.edge_chain.segment1.hexagonal',
    'Hex edge chain capture segment 1',
    sequenceTag,
    result1.status
  );
  v1.tags.push('hex', 'edge');
  vectors.push(v1);

  // Segment 2
  if (result1.status === 'awaiting_decision') {
    const state1 = result1.nextState as GameState;
    const move2: Move = {
      id: 'hex-edge-chain-seg2',
      type: 'continue_capture_segment',
      player: 1,
      from: { x: -10, y: 12, z: -2 },
      captureTarget: t2Pos,
      to: { x: -7, y: 12, z: -5 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 2,
    } as Move;

    const result2 = processTurn(state1, move2);
    const v2 = createContractTestVector(state1, move2, result2.nextState, {
      description: 'Hex edge chain capture segment 2',
      tags: [sequenceTag],
      source: 'generated',
    });

    finalizeChainCaptureVector(
      v2,
      'hex_edge_case.edge_chain.segment2.hexagonal',
      'Hex edge chain capture segment 2',
      sequenceTag,
      result2.status
    );
    v2.tags.push('hex', 'edge');
    vectors.push(v2);
  }

  return vectors;
}

/** R180. Replay the whole opening so both engines see the same swap window. */
export function buildMetaMoveVectors(): ContractTestVector[] {
  let state: GameState = createInitialGameState(
    'contract-pie-rule',
    'square8',
    BASE_PLAYERS.map((player) => ({ ...player })),
    TIME_CONTROL,
    false,
    1
  );
  state.gameStatus = 'active';
  state.rulesOptions = { swapRuleEnabled: true };
  const actions: Move['type'][] = [
    'place_ring',
    'move_stack',
    'no_line_action',
    'no_territory_action',
  ];
  for (const [index, type] of actions.entries()) {
    const options = getValidMoves(state);
    const choice = options.find(
      (m) =>
        m.type === type &&
        m.to.y === 3 &&
        (type === 'place_ring' ? m.to.x === 3 && m.placementCount === 1 : m.to.x === 4)
    );
    if (!choice && (options.length || !type.startsWith('no_')))
      throw new Error('Missing opening action ' + type);
    const move: Move = {
      type,
      player: 1,
      to: { x: 0, y: 0 },
      ...choice,
      id: 'opening-' + type,
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: index + 1,
    };
    const next = processTurn(state, move).nextState;
    state = { ...next, moveHistory: [...state.moveHistory, move] };
  }
  const swap: Move = {
    type: 'swap_sides',
    id: 'swap',
    player: 2,
    to: { x: 0, y: 0 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 5,
  };
  const result = processTurn(state, swap);
  if (result.status !== 'complete' || result.nextState.players[0].id !== state.players[1].id) {
    throw new Error('The opening did not produce a legal identity swap');
  }
  const vector = createContractTestVector(state, swap, result.nextState, {
    description: 'Swap seats at the first placement decision after a complete opening turn',
    tags: ['swap_sides', 'pie_rule', 'meta_move'],
    source: 'generated',
  });
  vector.id = 'meta.swap_sides.after_p1_first_move.square8';
  vector.createdAt = '2026-12-16T06:55:00.000Z';
  vector.category = 'edge_case';
  vector.expectedOutput.status = result.status;
  return [vector];
}

export function buildExtendedBundles(): BundleUpdates {
  const bundles = buildTerritoryBundles();
  return {
    ...bundles,
    chain_capture_long_tail: buildChainCaptureLongTailVectors(),
    territory_line_endgame: [
      ...buildTerritoryLineOverlongSquare8Vectors(),
      ...bundles.territory_line_endgame,
    ],
    hex_edge_cases: [...buildHexEdgeChainVectors(), ...bundles.hex_edge_cases],
    meta_moves: buildMetaMoveVectors(),
  };
}

if (require.main === module) runGenerator(buildExtendedBundles);
