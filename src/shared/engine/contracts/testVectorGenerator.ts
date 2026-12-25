/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Test Vector Generator for Contract-Based Parity Testing
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Generates test vectors from existing game states and moves in the canonical
 * format defined by the contract schemas. These vectors are used for:
 * 1. TypeScript ↔ Python parity validation
 * 2. Regression testing across engine refactors
 * 3. Contract compliance verification
 */

import type { GameState, Move } from '../../types/game';
import { computeProgressSnapshot, hashGameStateSHA256 } from '../core';
import { serializeGameState, computeStateDiff, SerializedGameState } from './serialization';

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Test vector category based on move type.
 */
export type TestVectorCategory =
  | 'placement'
  | 'movement'
  | 'capture'
  | 'chain_capture'
  | 'line_detection'
  | 'line_processing'
  | 'territory'
  | 'territory_processing'
  | 'victory'
  | 'edge_case';

/**
 * Test vector following the contract schema format.
 */
export interface ContractTestVector {
  id: string;
  version: string;
  category: TestVectorCategory;
  description: string;
  tags: string[];
  source: 'manual' | 'recorded' | 'generated' | 'regression';
  createdAt: string;

  input: {
    state: SerializedGameState;
    move: Move;
  };

  expectedOutput: {
    status: 'complete' | 'awaiting_decision';
    assertions: TestVectorAssertions;
  };
}

/**
 * Assertions to validate against the result state.
 */
export interface TestVectorAssertions {
  // Phase/turn state
  currentPlayer?: number;
  currentPhase?: string;
  gameStatus?: string;

  // Board counts
  stackCount?: number;
  markerCount?: number;
  collapsedCount?: number;

  // Player state
  player1RingsInHand?: number;
  player1EliminatedRings?: number;
  player1TerritorySpaces?: number;
  player2RingsInHand?: number;
  player2EliminatedRings?: number;
  player2TerritorySpaces?: number;
  player3RingsInHand?: number;
  player3EliminatedRings?: number;
  player3TerritorySpaces?: number;
  player4RingsInHand?: number;
  player4EliminatedRings?: number;
  player4TerritorySpaces?: number;

  // Invariants
  sInvariantDelta?: number;
  sInvariantValue?: number;

  // Victory
  victoryWinner?: number | null;
  victoryReason?: string;

  // Hash for exact match (optional)
  stateHash?: string;
}

// ═══════════════════════════════════════════════════════════════════════════
// Generator Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Infer the test vector category from a move type.
 */
export function inferCategory(moveType: Move['type']): TestVectorCategory {
  switch (moveType) {
    case 'place_ring':
    case 'skip_placement':
      return 'placement';
    case 'move_stack':
      return 'movement';
    case 'overtaking_capture':
      return 'capture';
    case 'continue_capture_segment':
      return 'chain_capture';
    case 'process_line':
    case 'choose_line_option':
      return 'line_processing';
    case 'choose_territory_option':
    case 'eliminate_rings_from_stack':
      return 'territory_processing';
    default:
      return 'edge_case';
  }
}

/**
 * Generate a unique test vector ID.
 */
export function generateVectorId(category: TestVectorCategory, suffix?: string): string {
  const timestamp = Date.now().toString(36);
  const random = Math.random().toString(36).substring(2, 6);
  const suffixPart = suffix ? `.${suffix}` : '';
  return `${category}.${timestamp}.${random}${suffixPart}`;
}

/**
 * Create a test vector from a before state, move, and after state.
 */
export function createContractTestVector(
  beforeState: GameState,
  move: Move,
  afterState: GameState,
  options: {
    description?: string | undefined;
    tags?: string[] | undefined;
    source?: ContractTestVector['source'] | undefined;
    includeHash?: boolean | undefined;
    includeAllPlayers?: boolean | undefined;
  } = {}
): ContractTestVector {
  const category = inferCategory(move.type);
  const diff = computeStateDiff(beforeState, afterState);

  const assertions: TestVectorAssertions = {
    currentPlayer: afterState.currentPlayer,
    currentPhase: afterState.currentPhase,
    gameStatus: afterState.gameStatus,
    stackCount: afterState.board.stacks.size,
    markerCount: afterState.board.markers.size,
    collapsedCount: afterState.board.collapsedSpaces.size,
    sInvariantDelta: diff.sInvariantDelta as number,
  };

  // Look up players by seat number rather than fragile array index.
  // Preserve default 2-seat checked-in vector output unless includeAllPlayers is set.
  const seats = options.includeAllPlayers ? ([1, 2, 3, 4] as const) : ([1, 2] as const);
  for (const seat of seats) {
    const player = afterState.players.find((p) => p.playerNumber === seat);
    if (!player) continue;
    assertions[`player${seat}RingsInHand`] = player.ringsInHand;
    assertions[`player${seat}EliminatedRings`] = player.eliminatedRings;
    if (options.includeAllPlayers) {
      assertions[`player${seat}TerritorySpaces`] = player.territorySpaces;
    }
  }

  // Add victory info if game is over
  if (afterState.gameStatus === 'completed' || afterState.gameStatus === 'finished') {
    assertions.victoryWinner = afterState.winner ?? null;
  }

  if (options.includeHash) {
    assertions.stateHash = hashGameStateSHA256(afterState);
  }

  return {
    id: generateVectorId(category),
    version: 'v2',
    category,
    description: options.description || `${move.type} by player ${move.player}`,
    tags: options.tags ? [...options.tags] : [],
    source: options.source || 'generated',
    createdAt: new Date().toISOString(),
    input: {
      state: serializeGameState(beforeState),
      move: { ...move },
    },
    expectedOutput: {
      status: 'complete',
      assertions,
    },
  };
}

/**
 * Create multiple test vectors from a game trace.
 */
export function createTestVectorsFromTrace(
  trace: { initialState: GameState; entries: Array<{ action: Move; stateAfter?: GameState }> },
  options: {
    tags?: string[];
    source?: ContractTestVector['source'];
  } = {}
): ContractTestVector[] {
  const vectors: ContractTestVector[] = [];
  let currentState = trace.initialState;

  for (const entry of trace.entries) {
    if (entry.stateAfter) {
      vectors.push(
        createContractTestVector(currentState, entry.action, entry.stateAfter, {
          tags: options.tags,
          source: options.source,
        })
      );
      currentState = entry.stateAfter;
    }
  }

  return vectors;
}

// ═══════════════════════════════════════════════════════════════════════════
// Validation Utilities
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Validate a result state against test vector assertions.
 */
export function validateAgainstAssertions(
  resultState: GameState,
  assertions: TestVectorAssertions,
  before?: GameState
): { valid: boolean; failures: string[] } {
  const failures: string[] = [];

  if (
    assertions.currentPlayer !== undefined &&
    resultState.currentPlayer !== assertions.currentPlayer
  ) {
    failures.push(
      `currentPlayer: expected ${assertions.currentPlayer}, got ${resultState.currentPlayer}`
    );
  }

  if (
    assertions.currentPhase !== undefined &&
    resultState.currentPhase !== assertions.currentPhase
  ) {
    failures.push(
      `currentPhase: expected ${assertions.currentPhase}, got ${resultState.currentPhase}`
    );
  }

  if (assertions.gameStatus !== undefined && resultState.gameStatus !== assertions.gameStatus) {
    failures.push(`gameStatus: expected ${assertions.gameStatus}, got ${resultState.gameStatus}`);
  }

  if (
    assertions.stackCount !== undefined &&
    resultState.board.stacks.size !== assertions.stackCount
  ) {
    failures.push(
      `stackCount: expected ${assertions.stackCount}, got ${resultState.board.stacks.size}`
    );
  }

  if (
    assertions.markerCount !== undefined &&
    resultState.board.markers.size !== assertions.markerCount
  ) {
    failures.push(
      `markerCount: expected ${assertions.markerCount}, got ${resultState.board.markers.size}`
    );
  }

  if (
    assertions.collapsedCount !== undefined &&
    resultState.board.collapsedSpaces.size !== assertions.collapsedCount
  ) {
    failures.push(
      `collapsedCount: expected ${assertions.collapsedCount}, got ${resultState.board.collapsedSpaces.size}`
    );
  }

  // Counters belong to a seat, even if the identities have swapped.
  for (const seat of [1, 2, 3, 4] as const) {
    const player = resultState.players.find((p) => p.playerNumber === seat);
    const fields = [
      ['RingsInHand', player?.ringsInHand],
      ['EliminatedRings', player?.eliminatedRings],
      ['TerritorySpaces', player?.territorySpaces],
    ] as const;
    for (const [suffix, actual] of fields) {
      const field = `player${seat}${suffix}` as const;
      const expected = assertions[field];
      if (expected !== undefined && actual !== expected) {
        failures.push(`${field}: expected ${expected}, got ${actual ?? 'missing seat'}`);
      }
    }
  }

  if (assertions.sInvariantDelta !== undefined || assertions.sInvariantValue !== undefined) {
    const value = computeProgressSnapshot(resultState).S;
    if (assertions.sInvariantValue !== undefined && assertions.sInvariantValue !== value) {
      failures.push(`sInvariantValue: expected ${assertions.sInvariantValue}, got ${value}`);
    }
    if (assertions.sInvariantDelta !== undefined) {
      if (!before) failures.push('sInvariantDelta requires the input state');
      else {
        const delta = value - computeProgressSnapshot(before).S;
        if (delta !== assertions.sInvariantDelta)
          failures.push(`sInvariantDelta: expected ${assertions.sInvariantDelta}, got ${delta}`);
      }
    }
  }

  if (assertions.victoryWinner !== undefined) {
    const actualWinner = resultState.winner ?? null;
    if (actualWinner !== assertions.victoryWinner) {
      failures.push(`victoryWinner: expected ${assertions.victoryWinner}, got ${actualWinner}`);
    }
  }

  if (assertions.stateHash !== undefined) {
    const actualHash = hashGameStateSHA256(resultState);
    if (actualHash !== assertions.stateHash) {
      failures.push(`stateHash: expected ${assertions.stateHash}, got ${actualHash}`);
    }
  }

  return {
    valid: failures.length === 0,
    failures,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Export Bundle
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Export test vectors to JSON format for Python consumption.
 */
export function exportVectorBundle(vectors: ContractTestVector[]): string {
  return JSON.stringify(
    {
      version: 'v2',
      generated: new Date().toISOString(),
      count: vectors.length,
      categories: [...new Set(vectors.map((v) => v.category))],
      vectors,
    },
    null,
    2
  );
}

/**
 * Import test vectors from JSON format.
 */
export function importVectorBundle(json: string): ContractTestVector[] {
  const bundle = JSON.parse(json) as { vectors?: unknown } | null;
  if (!bundle || typeof bundle !== 'object' || !Array.isArray(bundle.vectors)) {
    return [];
  }
  return bundle.vectors as ContractTestVector[];
}
