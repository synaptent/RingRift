/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Contract Vector Test Runner
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Runs contract test vectors against the TypeScript canonical engine.
 * These tests validate that the engine produces expected outputs for
 * well-defined input scenarios.
 *
 * FSM Validation:
 * - All contract vectors are validated through FSM (Finite State Machine)
 * - FSM validation is active by default (RINGRIFT_FSM_VALIDATION_MODE=active)
 * - Invalid phase-to-move combinations will be rejected by the FSM
 * - See tests/setup-env.ts for FSM environment configuration
 *
 * The same vectors can be run against the Python AI rules engine for
 * parity validation.
 */

import * as fs from 'fs';
import * as path from 'path';
import {
  validateAgainstAssertions,
  type ContractTestVector,
} from '../../src/shared/engine/contracts';
import {
  deserializeGameState,
  serializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import type { Move } from '../../src/shared/types/game';

// ═══════════════════════════════════════════════════════════════════════════
// Vector Loading
// ═══════════════════════════════════════════════════════════════════════════

const VECTORS_DIR = path.join(__dirname, '../fixtures/contract-vectors/v2');

interface VectorBundle {
  version: string;
  count: number;
  categories: string[];
  vectors: ContractTestVector[];
}

function loadVectorFile(filename: string): VectorBundle {
  const filePath = path.join(VECTORS_DIR, filename);
  const content = fs.readFileSync(filePath, 'utf-8');
  return JSON.parse(content) as VectorBundle;
}

function loadAllVectors(): ContractTestVector[] {
  const files = fs.readdirSync(VECTORS_DIR).filter((f) => f.endsWith('.vectors.json'));
  const allVectors: ContractTestVector[] = [];

  for (const file of files) {
    const bundle = loadVectorFile(file);
    if (bundle.count !== bundle.vectors.length)
      throw new Error('Incorrect vector count in ' + file);
    allVectors.push(...bundle.vectors);
  }

  return allVectors;
}

/**
 * Group vectors by a `sequence:<id>` tag so we can run multi-step
 * contract sequences end-to-end using the orchestrator.
 *
 * This allows us to:
 * - Verify that the serialized input state for each subsequent step matches
 *   the actual nextState of the previous step, and
 * - Reuse the existing single-step assertion helper for each hop.
 */
function groupVectorsBySequenceTag(
  vectors: ContractTestVector[]
): Map<string, ContractTestVector[]> {
  const sequences = new Map<string, ContractTestVector[]>();

  for (const vector of vectors) {
    const sequenceTag = vector.tags.find((t) => t.startsWith('sequence:'));
    if (!sequenceTag) continue;

    const sequenceId = sequenceTag.slice('sequence:'.length);
    const existing = sequences.get(sequenceId);
    if (existing) {
      existing.push(vector);
    } else {
      sequences.set(sequenceId, [vector]);
    }
  }

  // Ensure deterministic ordering within each sequence (e.g. segment1, segment2, ...)
  for (const [, seqVectors] of sequences) {
    seqVectors.sort((a, b) => a.id.localeCompare(b.id));
  }

  return sequences;
}

// ═══════════════════════════════════════════════════════════════════════════
// Test Utilities
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Convert a contract vector move to the Move type expected by processTurn.
 *
 * IMPORTANT: contract moves may carry additional decision-specific fields
 * (e.g. disconnectedRegions for choose_territory_option, eliminationFromStack
 * for eliminate_rings_from_stack). We must preserve those fields when
 * reconstructing the Move, otherwise the orchestrator/aggregates may treat
 * the move as a no-op (because key context is missing).
 */
function convertVectorMove(vectorMove: ContractTestVector['input']['move']): Move {
  // Start from a shallow copy so we preserve any extra properties that are not
  // explicitly listed in the core Move type (such as disconnectedRegions,
  // eliminationFromStack, collapsedMarkers, etc.).
  const base: any = { ...vectorMove };

  // Normalise timestamp to a Date instance; fall back to "now" if missing.
  if (base.timestamp) {
    base.timestamp = new Date(base.timestamp as string);
  } else {
    base.timestamp = new Date();
  }

  // Normalise thinkTime to a number.
  if (base.thinkTime == null) {
    base.thinkTime = 0;
  }

  return base as Move;
}

/**
 * Create a NO_LINE_ACTION or NO_TERRITORY_ACTION move for auto-completing phases.
 */
function createAutoCompleteMove(
  phase: 'line_processing' | 'territory_processing',
  player: number,
  moveNumber: number
): Move {
  return {
    id: `auto-${moveNumber}-${phase}`,
    moveNumber,
    type: phase === 'line_processing' ? 'no_line_action' : 'no_territory_action',
    player,
    to: { x: 0, y: 0 },
    timestamp: new Date(0),
    thinkTime: 0,
  };
}

/**
 * Add a move to the state's moveHistory, returning a new state.
 * This is needed because processTurn does NOT add the move to moveHistory internally;
 * hosts are expected to add moves after processTurn returns.
 */
function addMoveToHistory(
  state: typeof processTurn extends (s: infer S, ...args: any[]) => any ? S : never,
  move: Move
): typeof state {
  return {
    ...state,
    moveHistory: [...state.moveHistory, move],
  };
}

/**
 * Auto-complete a turn by processing through remaining phases until 'complete'.
 * Used when vectors expect 'complete' but orchestrator returns 'awaiting_decision'.
 * This handles the multi-phase turn model where movement/capture triggers
 * line_processing and territory_processing phases.
 *
 * @param initialResult - The result from the previous processTurn call
 * @param precedingMove - The move that was applied to get initialResult (needed for moveHistory)
 * @param maxIterations - Maximum number of auto-complete iterations
 */
function autoCompleteTurn(
  initialResult: ReturnType<typeof processTurn>,
  precedingMove: Move,
  maxIterations = 10
): ReturnType<typeof processTurn> {
  let result = initialResult;
  let lastMove = precedingMove;
  let iterations = 0;

  while (result.status === 'awaiting_decision' && iterations < maxIterations) {
    // Add the preceding move to the state's moveHistory before the next processTurn call.
    // This is critical for computeHadAnyActionThisTurn to correctly detect real actions.
    const stateWithHistory = addMoveToHistory(result.nextState, lastMove);
    const phase = stateWithHistory.currentPhase;

    // Only auto-complete line_processing and territory_processing phases
    if (phase !== 'line_processing' && phase !== 'territory_processing') {
      // Can't auto-complete other phases (capture, chain_capture, etc.)
      // Return result with updated moveHistory
      return { ...result, nextState: stateWithHistory };
    }

    const autoMove = createAutoCompleteMove(
      phase,
      stateWithHistory.currentPlayer,
      stateWithHistory.moveHistory.length + 1
    );
    result = processTurn(stateWithHistory, autoMove);
    lastMove = autoMove;
    iterations++;
  }

  // Add the last move to history in the final result
  if (lastMove !== precedingMove) {
    result = { ...result, nextState: addMoveToHistory(result.nextState, lastMove) };
  }

  return result;
}

/**
 * Run a single test vector and return validation results.
 *
 * NOTE: When a vector expects status='complete' but the orchestrator returns
 * 'awaiting_decision' (due to multi-phase turns), we auto-complete the turn
 * by applying NO_LINE_ACTION and NO_TERRITORY_ACTION moves. This allows legacy
 * vectors to work with the new multi-phase turn model without regeneration.
 */
function runVector(vector: ContractTestVector): {
  passed: boolean;
  failures: string[];
  skipped: boolean;
  skipReason?: string;
} {
  // Check for skip field on the vector
  if ((vector as any).skip) {
    return {
      passed: true,
      failures: [],
      skipped: true,
      skipReason: (vector as any).skip,
    };
  }

  // Skip vectors that use 'initialMove' (multi-step chain sequence format)
  // These require special handling not supported by runVector
  if (!vector.input.move && (vector.input as any).initialMove) {
    return {
      passed: true,
      failures: [],
      skipped: true,
      skipReason: 'Uses initialMove format (multi-step chain sequence) - requires special handling',
    };
  }

  try {
    // Deserialize input state
    const inputState = deserializeGameState(vector.input.state);

    // Convert the vector move to Move type
    const move = convertVectorMove(vector.input.move);

    // Run through the actual orchestrator
    let result = processTurn(inputState, move);

    // Auto-complete the turn if vector expects 'complete' but we got 'awaiting_decision'
    // This handles the multi-phase turn model where movement/capture triggers
    // line_processing and territory_processing phases automatically
    if (vector.expectedOutput.status === 'complete' && result.status === 'awaiting_decision') {
      result = autoCompleteTurn(result, move);
    }

    // Validate assertions against the result state
    const validation = validateAgainstAssertions(
      result.nextState,
      vector.expectedOutput.assertions,
      inputState
    );

    // Also check status if expected
    if (vector.expectedOutput.status) {
      if (vector.expectedOutput.status !== result.status) {
        validation.valid = false;
        validation.failures.push(
          `Expected status '${vector.expectedOutput.status}', got '${result.status}'`
        );
      }
    }

    return {
      passed: validation.valid,
      failures: validation.failures,
      skipped: false,
    };
  } catch (error) {
    return {
      passed: false,
      failures: [`Exception: ${error instanceof Error ? error.message : String(error)}`],
      skipped: false,
    };
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Test Suites
// ═══════════════════════════════════════════════════════════════════════════

describe('Contract Test Vectors', () => {
  describe('Vector Loading', () => {
    it('should load vectors from all bundle files', () => {
      const vectors = loadAllVectors();
      expect(vectors.length).toBeGreaterThan(0);
    });

    it('should have valid vector structure', () => {
      const vectors = loadAllVectors();
      for (const vector of vectors) {
        // Validate each vector has required structural properties
        expect(vector).toMatchObject({
          id: expect.any(String),
          category: expect.any(String),
          input: expect.objectContaining({
            state: expect.any(Object),
          }),
          expectedOutput: expect.objectContaining({
            status: expect.stringMatching(/^(complete|awaiting_decision)$/),
          }),
          tags: expect.any(Array),
        });

        // Vectors may use 'move' or 'initialMove' (for multi-step sequences)
        const hasMove =
          vector.input.move !== undefined || (vector.input as any).initialMove !== undefined;
        expect(hasMove).toBe(true);
      }
    });
  });

  describe('Placement Vectors (§§4, 8; FAQ Q1–Q3)', () => {
    let vectors: ContractTestVector[];

    beforeAll(() => {
      const bundle = loadVectorFile('placement.vectors.json');
      vectors = bundle.vectors;
    });

    it('should have placement vectors', () => {
      expect(vectors.length).toBeGreaterThan(0);
      expect(vectors.every((v) => v.category === 'placement')).toBe(true);
    });

    it('should pass all placement vectors', () => {
      for (const vector of vectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Placement test failed: ${vector.id}`, result.failures);
        }
        expect(result.failures).toEqual([]);
        expect(result.passed).toBe(true);
      }
    });
  });

  describe('Movement Vectors', () => {
    let vectors: ContractTestVector[];

    beforeAll(() => {
      const bundle = loadVectorFile('movement.vectors.json');
      vectors = bundle.vectors;
    });

    it('should have movement vectors', () => {
      expect(vectors.length).toBeGreaterThan(0);
      expect(vectors.every((v) => v.category === 'movement')).toBe(true);
    });

    // UNSKIPPED 2025-12-06: Auto-completion of multi-phase turns now handles this.
    // The runVector function auto-completes line_processing and territory_processing
    // phases when vectors expect 'complete' but orchestrator returns 'awaiting_decision'.
    it('should pass all movement vectors', () => {
      for (const vector of vectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Movement test failed: ${vector.id}`, result.failures);
        }
        expect(result.failures).toEqual([]);
        expect(result.passed).toBe(true);
      }
    });
  });

  describe('Capture Vectors', () => {
    let vectors: ContractTestVector[];

    beforeAll(() => {
      const bundle = loadVectorFile('capture.vectors.json');
      vectors = bundle.vectors;
    });

    it('should have capture vectors', () => {
      expect(vectors.length).toBeGreaterThan(0);
      expect(vectors.every((v) => v.category === 'capture')).toBe(true);
    });

    // UNSKIPPED 2025-12-06: Auto-completion of multi-phase turns now handles this.
    it('should pass all capture vectors', () => {
      for (const vector of vectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Capture test failed: ${vector.id}`, result.failures);
        }
        expect(result.failures).toEqual([]);
        expect(result.passed).toBe(true);
      }
    });
  });

  describe('Line Detection Vectors', () => {
    let vectors: ContractTestVector[];

    beforeAll(() => {
      const bundle = loadVectorFile('line_detection.vectors.json');
      vectors = bundle.vectors;
    });

    it('should have line detection vectors', () => {
      expect(vectors.length).toBeGreaterThan(0);
      expect(vectors.every((v) => v.category === 'line_detection')).toBe(true);
    });

    // UNSKIPPED 2025-12-06: Auto-completion of multi-phase turns now handles this.
    it('should pass all line detection vectors', () => {
      for (const vector of vectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Line detection test failed: ${vector.id}`, result.failures);
        }
        expect(result.failures).toEqual([]);
        expect(result.passed).toBe(true);
      }
    });
  });

  describe('Territory Vectors', () => {
    let vectors: ContractTestVector[];

    beforeAll(() => {
      const bundle = loadVectorFile('territory.vectors.json');
      vectors = bundle.vectors;
    });

    it('should have territory vectors', () => {
      expect(vectors.length).toBeGreaterThan(0);
      expect(vectors.every((v) => v.category === 'territory')).toBe(true);
    });

    const rejected: ContractTestVector[] = JSON.parse(
      fs.readFileSync(path.join(VECTORS_DIR, 'rejected_territory.reference.json'), 'utf8')
    );
    it.each(rejected)('rejects the original invalid $id', (vector) => {
      const state = deserializeGameState(vector.input.state);
      const move = convertVectorMove(vector.input.move);
      expect(() => processTurn(state, move)).toThrow(
        /Invalid territory decision|Not your turn|Non-canonical record/
      );
    });

    const originalMultiRegion = loadVectorFile('rejected_multi_region.reference.json')!.vectors;
    it.each(originalMultiRegion)('rejects the original invalid $id', (vector) => {
      const state = deserializeGameState(vector.input.state);
      const move = convertVectorMove(vector.input.move);
      expect(() => processTurn(state, move)).toThrow(
        /Invalid territory decision|Invalid line decision|Non-canonical record/
      );
    });

    it('should pass all territory vectors', () => {
      for (const vector of vectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Territory test failed: ${vector.id}`, result.failures);
        }
        expect(result.failures).toEqual([]);
        expect(result.passed).toBe(true);
      }
    });
  });

  it('rejects an incorrect progress change or missing seat even when board counts agree', () => {
    const vector = loadVectorFile('meta_moves.vectors.json')!.vectors[0];
    const inherited = vector.expectedOutput.assertions;
    const forged = {
      ...vector,
      expectedOutput: {
        ...vector.expectedOutput,
        assertions: { ...inherited, sInvariantDelta: 1 },
      },
    };
    expect(runVector(forged)).toMatchObject({
      passed: false,
      skipped: false,
      failures: [expect.stringContaining('sInvariantDelta')],
    });
    const state = deserializeGameState(vector.input.state);
    expect(
      validateAgainstAssertions(
        { ...state, players: state.players.slice(0, 1) },
        { player2RingsInHand: 18 }
      ).valid
    ).toBe(false);
  });

  describe('Smoke Tests', () => {
    it('should identify smoke-tagged vectors', () => {
      const vectors = loadAllVectors();
      const smokeVectors = vectors.filter((v) => v.tags.includes('smoke'));
      expect(smokeVectors.length).toBeGreaterThan(0);
    });

    // UNSKIPPED 2025-12-06: Auto-completion of multi-phase turns now handles this.
    it('should pass all smoke vectors', () => {
      const vectors = loadAllVectors();
      const smokeVectors = vectors.filter((v) => v.tags.includes('smoke'));

      for (const vector of smokeVectors) {
        const result = runVector(vector);
        if (!result.passed) {
          console.error(`Smoke test failed: ${vector.id}`, result.failures);
        }
        expect(result.passed).toBe(true);
      }
    });
  });

  describe('Line and recovery bookkeeping', () => {
    const recoveries = loadVectorFile('recovery_action.vectors.json')!.vectors;
    it.each(recoveries.map((v) => [v.id, v] as const))(
      'plays %s through the terminal check',
      (_, vector) => {
        const input = vector.input as typeof vector.input & { initialMove: Move };
        const move = convertVectorMove(input.initialMove);
        const state = deserializeGameState(input.state);
        const first = processTurn(state, move);
        expect(first.status).toBe('awaiting_decision');
        expect(
          validateAgainstAssertions(first.nextState, vector.expectedOutput.assertions, state)
            .failures
        ).toEqual([]);
        const end = autoCompleteTurn(first, move);
        expect(end.status).toBe('complete');
        expect(end.nextState.moveHistory.map((m) => m.type)).toEqual([
          'recovery_slide',
          'no_line_action',
          'no_territory_action',
        ]);
        const expected = (
          vector as typeof vector & { afterBookkeeping: typeof vector.expectedOutput.assertions }
        ).afterBookkeeping;
        expect(validateAgainstAssertions(end.nextState, expected, state).failures).toEqual([]);
      }
    );
    it('executes all four offered collapses and rejects the old unbound line index', () => {
      const cases = loadVectorFile('territory_line_endgame.vectors.json')!.vectors.filter((v) =>
        v.id.startsWith('territory_line.overlong_line.')
      );
      expect(cases).toHaveLength(4);
      const segments = new Set<string>();
      for (const v of cases) {
        expect(runVector(v)).toEqual({ passed: true, skipped: false, failures: [] });
        segments.add(v.input.move.collapsedMarkers!.map((p) => p.x).join(','));
      }
      expect(segments).toEqual(new Set(['0,1,2,3,4,5', '0,1,2,3', '1,2,3,4', '2,3,4,5']));
      const old = loadVectorFile('rejected_overlong.reference.json')!.vectors[0];
      expect(() =>
        processTurn(deserializeGameState(old.input.state), convertVectorMove(old.input.move))
      ).toThrow(/Invalid line/);
    });
  });

  describe('Meta-move vectors', () => {
    it('swaps identities once after a complete opening and keeps seat 2 to move', () => {
      const bundle = loadVectorFile('meta_moves.vectors.json');
      expect(bundle).not.toBeNull();
      const vector = bundle!.vectors.find(
        (v) => v.id === 'meta.swap_sides.after_p1_first_move.square8'
      )!;
      expect(runVector(vector)).toEqual({ passed: true, failures: [], skipped: false });
      const state = deserializeGameState(vector.input.state);
      expect(state.moveHistory.map((m) => m.type)).toEqual([
        'place_ring',
        'move_stack',
        'no_line_action',
        'no_territory_action',
      ]);
      const swap = convertVectorMove(vector.input.move);
      const after = addMoveToHistory(processTurn(state, swap).nextState, swap);
      expect(after.players.map((p) => p.id)).toEqual([state.players[1].id, state.players[0].id]);
      expect(after.currentPlayer).toBe(2);
      expect(validateMoveWithFSM(state, swap).valid).toBe(true);
      expect(validateMoveWithFSM(after, swap).valid).toBe(false);
      expect(
        validateMoveWithFSM({ ...state, rulesOptions: { swapRuleEnabled: false } }, swap).valid
      ).toBe(false);
      expect(() => processTurn(after, swap)).toThrow();
    });

    it('rejects the historic movement-phase swap without a completed first turn', () => {
      const vector = loadVectorFile('rejected_swap.reference.json')!.vectors[0];
      const state = deserializeGameState(vector.input.state);
      expect(state.currentPhase).toBe('movement');
      expect(() => processTurn(state, convertVectorMove(vector.input.move))).toThrow(/swap_sides/);
    });
  });
});

/**
 * Multi-step sequences test that chained game states are internally consistent.
 * Auto-complete logic handles multi-phase turns where movement/capture triggers
 * line_processing → territory_processing phases.
 *
 * Check complete segment geometry independently of the FSM event.
 */
describe('Multi-step contract sequences', () => {
  const allVectors = loadAllVectors();
  const sequences = groupVectorsBySequenceTag(allVectors);
  const sequenceEntries = Array.from(sequences.entries());

  it('executes every single-action vector, including every orchestrator family', () => {
    expect(new Set(allVectors.map((v) => v.id)).size).toBe(allVectors.length);
    expect(sequenceEntries.length).toBeGreaterThan(0);
    const single = allVectors.filter((v) => v.input.move);
    expect(single.length).toBeGreaterThanOrEqual(152);
    expect(allVectors.filter((v) => 'skip' in v && v.skip)).toEqual([]);
    for (const vector of single) {
      const result = runVector(vector);
      expect({ id: vector.id, ...result }).toMatchObject({
        id: vector.id,
        passed: true,
        skipped: false,
        failures: [],
      });
    }
  });

  const invalid: ContractTestVector[] = JSON.parse(
    fs.readFileSync(path.join(VECTORS_DIR, 'rejected_orchestrator.reference.json'), 'utf8')
  );
  it.each(invalid)('rejects obsolete orchestrator action $id', (vector) => {
    const state = deserializeGameState(vector.input.state);
    const move = convertVectorMove(vector.input.move);
    expect(() => processTurn(state, move)).toThrow(
      /Invalid territory decision|Non-canonical record|Invalid forced elimination/
    );
  });

  it('replays three blocked seats from one starting state, including every forced action', () => {
    const steps = allVectors.filter((v) => v.tags.includes('blocked_rotation'));
    expect(steps).toHaveLength(12);
    let state = deserializeGameState(steps[0].input.state);
    for (const [i, step] of steps.entries()) {
      expect(JSON.parse(JSON.stringify(serializeGameState(state)))).toEqual(step.input.state);
      const move = convertVectorMove(step.input.move);
      expect(move.type).toBe(
        ['no_placement_action', 'no_movement_action', 'no_line_action', 'forced_elimination'][i % 4]
      );
      expect(state.currentPlayer).toBe(1 + Math.floor(i / 4));
      const next = processTurn(state, move).nextState;
      expect(next.totalRingsEliminated).toBe(40 + 8 * Math.floor((i + 1) / 4));
      expect(next.winner).toBe(i === 11 ? 4 : undefined);
      state = { ...next, moveHistory: [...state.moveHistory, move] };
    }
  });

  it('checks the optional capture from the landing of the prior movement', () => {
    const vector = loadVectorFile('chain_capture.vectors.json').vectors.find(
      (v) => v.id === 'chain_capture.depth2.segment1.capture_phase.square19'
    )!;
    const state = deserializeGameState(vector.input.state);
    const move = convertVectorMove(vector.input.move);
    expect(getValidMoves(state)).toContainEqual(
      expect.objectContaining({
        type: move.type,
        player: move.player,
        from: move.from,
        captureTarget: move.captureTarget,
        to: move.to,
      })
    );
    expect(runVector(vector)).toMatchObject({ passed: true, skipped: false });
  });

  for (const [sequenceId, seqVectors] of sequenceEntries) {
    // Decision sequences include their complete history. Older isolated
    // capture segments deliberately store only the board and chain cursor.
    const keepsHistory = seqVectors.every(
      (v) =>
        v.tags.includes('explicit_payment') ||
        v.tags.includes('capture_to_victory') ||
        v.tags.includes('rotation')
    );
    it(`sequence ${sequenceId} is internally consistent across steps`, () => {
      expect(seqVectors.length).toBeGreaterThan(1);

      // Initialise from the first step's serialized state
      let currentState = deserializeGameState(seqVectors[0].input.state);

      seqVectors.forEach((vector, index) => {
        // For subsequent steps, ensure the stored input state matches the
        // previous step's nextState (round-tripped through serialization).
        if (index > 0) {
          const serialized = serializeGameState(currentState);
          expect(keepsHistory ? JSON.parse(JSON.stringify(serialized)) : serialized).toEqual(
            vector.input.state
          );
        }

        const move = convertVectorMove(vector.input.move);
        if (move.type === 'no_line_action' || move.type === 'no_territory_action') {
          expect(currentState.currentPhase).toBe(
            move.type === 'no_line_action' ? 'line_processing' : 'territory_processing'
          );
          expect(currentState.pendingLineRewardElimination).toBeFalsy();
          expect(getValidMoves(currentState)).toEqual([]);
        } else {
          expect(getValidMoves(currentState)).toContainEqual(
            expect.objectContaining({
              type: move.type,
              player: move.player,
              ...(move.captureTarget ? { from: move.from, captureTarget: move.captureTarget } : {}),
              ...(move.formedLines ? { formedLines: move.formedLines } : {}),
              ...(move.disconnectedRegions
                ? { disconnectedRegions: move.disconnectedRegions }
                : {}),
              ...(move.eliminationContext
                ? {
                    eliminationContext: move.eliminationContext,
                    eliminatedRings: move.eliminatedRings,
                  }
                : {}),
              to: move.to,
            })
          );
        }
        let result = processTurn(currentState, move);

        // Auto-complete multi-phase turns if vector expects 'complete' status
        if (
          !keepsHistory &&
          vector.expectedOutput.status === 'complete' &&
          result.status === 'awaiting_decision'
        ) {
          result = autoCompleteTurn(result, move);
        }

        const validation = validateAgainstAssertions(
          result.nextState,
          vector.expectedOutput.assertions,
          currentState
        );

        if (vector.expectedOutput.status && vector.expectedOutput.status !== result.status) {
          validation.valid = false;
          validation.failures.push(
            `Expected status '${vector.expectedOutput.status}', got '${result.status}'`
          );
        }

        if (!validation.valid) {
          const failures = validation.failures.join('\n');
          throw new Error(
            `Multi-step sequence '${sequenceId}', step ${index} (vector ${vector.id}) failed:\n${failures}`
          );
        }

        currentState = keepsHistory
          ? { ...result.nextState, moveHistory: [...currentState.moveHistory, move] }
          : result.nextState;
      });
    });
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// Utilities Export for CLI Usage
// ═══════════════════════════════════════════════════════════════════════════

export { loadAllVectors, loadVectorFile, runVector };
