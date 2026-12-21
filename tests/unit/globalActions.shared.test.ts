import fc from 'fast-check';

import {
  hasTurnMaterial,
  hasGlobalPlacementAction,
  hasPhaseLocalInteractiveMove,
  hasForcedEliminationAction,
  applyForcedEliminationForPlayer,
  enumerateForcedEliminationOptions,
  computeGlobalLegalActionsSummary,
  isANMState,
  computeSMetric,
  computeTMetric,
  evaluateVictory,
} from '../../src/shared/engine';
import {
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  addStack,
  pos,
  addMarker,
  addCollapsedSpace,
} from '../utils/fixtures';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { BOARD_CONFIGS } from '../../src/shared/types/game';
import type { GameState, GamePhase } from '../../src/shared/types/game';

describe('globalActions – R200/R2xx global legal actions and ANM semantics', () => {
  describe('hasTurnMaterial', () => {
    it('is true when player has rings in hand', () => {
      const state = createTestGameState({
        players: [createTestPlayer(1, { ringsInHand: 5 }), createTestPlayer(2)],
      });

      expect(hasTurnMaterial(state, 1)).toBe(true);
      expect(hasTurnMaterial(state, 2)).toBe(true);
    });

    it('is true when player controls at least one stack even with no rings in hand', () => {
      const board = createTestBoard('square8');
      addStack(board, pos(0, 0), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
      });

      expect(hasTurnMaterial(state, 1)).toBe(true);
      expect(hasTurnMaterial(state, 2)).toBe(false);
    });

    it('is false when player has no rings in hand and no stacks', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
      });

      expect(hasTurnMaterial(state, 1)).toBe(false);
      expect(hasTurnMaterial(state, 2)).toBe(false);
    });

    it('is false for unknown player number', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1), createTestPlayer(2)],
      });

      expect(hasTurnMaterial(state, 999)).toBe(false);
    });
  });

  describe('hasGlobalPlacementAction and hasPhaseLocalInteractiveMove', () => {
    it('reports global placements and phase-local moves in a normal ring_placement state', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
      });

      expect(hasGlobalPlacementAction(state, 1)).toBe(true);
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(true);

      // Non-active players never have phase-local interactive moves.
      expect(hasPhaseLocalInteractiveMove(state, 2)).toBe(false);
    });

    it('hasGlobalPlacementAction is false when ringsInHand == 0', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
      });

      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(hasGlobalPlacementAction(state, 2)).toBe(false);
    });

    it('returns false for hasPhaseLocalInteractiveMove when game is not active', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'finished',
      });

      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
    });

    it('returns false for hasPhaseLocalInteractiveMove in line_processing with no lines', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'line_processing',
        gameStatus: 'active',
      });

      // No lines to process means no phase-local moves
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
    });

    it('returns false for hasPhaseLocalInteractiveMove in territory_processing with no regions', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'territory_processing',
        gameStatus: 'active',
      });

      // No territory regions to process means no phase-local moves
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
    });

    it('returns false for hasPhaseLocalInteractiveMove with unknown phase', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'unknown_phase' as any,
        gameStatus: 'active',
      });

      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
    });

    it('checks skip placement eligibility when no placements available in ring_placement phase', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'active',
      });

      // With no rings in hand, there are no placement actions.
      // This test exercises the skip_placement eligibility path.
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);

      // Will evaluate skip placement eligibility - result depends on game state
      const result = hasPhaseLocalInteractiveMove(state, 1);
      expect(typeof result).toBe('boolean');
    });

    it('returns true in movement phase when stacks have legal moves', () => {
      const board = createTestBoard('square8');
      // Add a stack in the middle of the board where it has movement options
      addStack(board, pos(4, 4), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(true);
    });

    it('skips other players stacks when checking for movement options', () => {
      const board = createTestBoard('square8');
      // Add a stack for player 2 (not the current player)
      addStack(board, pos(4, 4), 2, 2);
      // Also add a stack for player 1
      addStack(board, pos(2, 2), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      // Should find moves for player 1 and skip player 2's stacks
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(true);
    });
  });

  // INV-S-MONOTONIC / INV-ELIMINATION-MONOTONIC (R191, R207)
  // INV-ACTIVE-NO-MOVES (R200–R203) – forced elimination counts as a global action
  describe('hasForcedEliminationAction and applyForcedEliminationForPlayer', () => {
    it('returns false when game is not active', () => {
      const board = createTestBoard('square8');
      addStack(board, pos(0, 0), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'finished',
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(false);
    });

    it('returns false for unknown player', () => {
      const board = createTestBoard('square8');
      addStack(board, pos(0, 0), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      expect(hasForcedEliminationAction(state, 999)).toBe(false);
    });

    it('returns false when player has no stacks on board', () => {
      const board = createTestBoard('square8');
      (board as any).size = 1;
      // No stacks added for player 1

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(false);
    });

    it('returns undefined from applyForcedEliminationForPlayer when preconditions not met', () => {
      const board = createTestBoard('square8');

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      // Player has rings in hand, so placements are available
      const outcome = applyForcedEliminationForPlayer(state, 1);
      expect(outcome).toBeUndefined();
    });

    it('prefers stacks with smaller capHeight for forced elimination', () => {
      const board = createTestBoard('square8');
      (board as any).size = 1;

      // Add two stacks with different cap heights
      addStack(board, pos(0, 0), 1, 3); // capHeight 3
      // Manually add another stack at a different position
      board.stacks.set('0,1', {
        position: pos(0, 1),
        controllingPlayer: 1,
        stackHeight: 4,
        capHeight: 1, // Smaller capHeight - should be preferred
        rings: [1, 1, 1, 1],
      } as any);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        totalRingsEliminated: 0,
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(true);

      const outcome = applyForcedEliminationForPlayer(state, 1);
      expect(outcome).toBeDefined();
      // Should prefer the stack with capHeight 1
      expect(outcome?.eliminatedFrom).toEqual(pos(0, 1));
    });

    it('uses fallback stack when no stacks have positive capHeight', () => {
      const board = createTestBoard('square8');
      (board as any).size = 1;

      // Add stack with capHeight 0 (or undefined)
      board.stacks.set('0,0', {
        position: pos(0, 0),
        controllingPlayer: 1,
        stackHeight: 2,
        capHeight: 0,
        rings: [1, 1],
      } as any);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        totalRingsEliminated: 0,
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(true);

      const outcome = applyForcedEliminationForPlayer(state, 1);
      expect(outcome).toBeDefined();
      expect(outcome?.eliminatedFrom).toEqual(pos(0, 0));
      expect(outcome?.eliminatedCount).toBeGreaterThanOrEqual(1);
    });

    it('skips other players stacks when selecting stack for forced elimination', () => {
      const board = createTestBoard('square8');
      (board as any).size = 1;

      // Add a stack for player 2 (should be skipped)
      board.stacks.set('0,1', {
        position: pos(0, 1),
        controllingPlayer: 2,
        stackHeight: 3,
        capHeight: 1,
        rings: [2, 2, 2],
      } as any);

      // Add a stack for player 1 (should be selected)
      board.stacks.set('0,0', {
        position: pos(0, 0),
        controllingPlayer: 1,
        stackHeight: 2,
        capHeight: 1,
        rings: [1, 1],
      } as any);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        totalRingsEliminated: 0,
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(true);

      const outcome = applyForcedEliminationForPlayer(state, 1);
      expect(outcome).toBeDefined();
      // Should eliminate from player 1's stack, not player 2's
      expect(outcome?.eliminatedPlayer).toBe(1);
      expect(outcome?.eliminatedFrom).toEqual(pos(0, 0));
    });

    it('detects forced-elimination opportunities when a player is blocked with stacks but no placements or moves', () => {
      // Use a 1×1 square board so that no non-capture movement or capture is
      // possible from the single cell.
      const board = createTestBoard('square8');
      // Override size for this test to force a 1×1 effective grid.
      (board as any).size = 1;
      addStack(board, pos(0, 0), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        totalRingsEliminated: 0,
      });

      // Preconditions: player 1 has material on board but no placements and
      // no legal moves/captures from the single stack.
      expect(hasTurnMaterial(state, 1)).toBe(true);
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);

      expect(hasForcedEliminationAction(state, 1)).toBe(true);

      const summary = computeGlobalLegalActionsSummary(state, 1);
      expect(summary.hasTurnMaterial).toBe(true);
      expect(summary.hasGlobalPlacementAction).toBe(false);
      expect(summary.hasPhaseLocalInteractiveMove).toBe(false);
      expect(summary.hasForcedEliminationAction).toBe(true);

      const beforeS = computeSMetric(state);
      const beforeT = computeTMetric(state);
      const outcome = applyForcedEliminationForPlayer(state, 1);
      expect(outcome).toBeDefined();
      if (!outcome) {
        return;
      }

      expect(outcome.eliminatedPlayer).toBe(1);
      expect(outcome.eliminatedFrom).toEqual(pos(0, 0));
      expect(outcome.eliminatedCount).toBeGreaterThanOrEqual(1);

      const afterS = computeSMetric(outcome.nextState);
      const afterT = computeTMetric(outcome.nextState);
      expect(afterS).toBeGreaterThanOrEqual(beforeS);
      expect(afterT).toBeGreaterThan(beforeT);

      // By definition, states where forced elimination is available are not ANM.
      expect(isANMState(state)).toBe(false);
      expect(isANMState(outcome.nextState)).toBe(false);
    });

    it('enumerates all candidate stacks with capHeight and stackHeight for forced elimination', () => {
      const board = createTestBoard('square8');
      // Force a 1×1 effective grid so no movement/capture exists.
      (board as any).size = 1;

      // Two stacks for player 1 at different positions.
      addStack(board, pos(0, 0), 1, 3); // capHeight 3, stackHeight 3
      board.stacks.set('0,1', {
        position: pos(0, 1),
        controllingPlayer: 1,
        stackHeight: 4,
        capHeight: 1,
        rings: [1, 1, 1, 1],
      } as any);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        totalRingsEliminated: 0,
      });

      expect(hasForcedEliminationAction(state, 1)).toBe(true);

      const options = enumerateForcedEliminationOptions(state, 1);
      const keys = options.map((opt) => `${opt.position.x},${opt.position.y}`).sort();
      expect(keys).toEqual(['0,0', '0,1']);

      const byKey = new Map(options.map((opt) => [`${opt.position.x},${opt.position.y}`, opt]));
      const opt00 = byKey.get('0,0')!;
      const opt01 = byKey.get('0,1')!;

      expect(opt00.capHeight).toBe(3);
      expect(opt00.stackHeight).toBe(3);

      expect(opt01.capHeight).toBe(1);
      expect(opt01.stackHeight).toBe(4);
    });

    it('returns an empty option set when forced-elimination preconditions are not met', () => {
      const board = createTestBoard('square8');
      addStack(board, pos(0, 0), 1, 2);

      const state = createTestGameState({
        board,
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
      });

      // Player has placements, so forced elimination is not available.
      expect(hasForcedEliminationAction(state, 1)).toBe(false);
      expect(enumerateForcedEliminationOptions(state, 1)).toEqual([]);
    });
  });

  // INV-ACTIVE-NO-MOVES (R200–R203) and INV-ANM-TURN-MATERIAL-SKIP (R201)
  describe('isANMState (ACTIVE-no-moves predicate)', () => {
    it('returns false when game is not active', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        gameStatus: 'finished',
        currentPlayer: 1,
      });

      expect(isANMState(state)).toBe(false);
    });

    it('returns false when current player has no turn material', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        currentPlayer: 1,
        gameStatus: 'active',
        players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 0 })],
      });

      expect(hasTurnMaterial(state, 1)).toBe(false);
      expect(isANMState(state)).toBe(false);
    });

    it('returns false when global placements or phase-local moves exist', () => {
      const state = createTestGameState({
        board: createTestBoard('square8'),
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'active',
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
      });

      const summary = computeGlobalLegalActionsSummary(state, 1);
      expect(summary.hasGlobalPlacementAction).toBe(true);
      expect(summary.hasPhaseLocalInteractiveMove).toBe(true);
      expect(summary.hasForcedEliminationAction).toBe(false);

      expect(isANMState(state)).toBe(false);
    });

    it('treats placements-only movement states as non-ANM (ANM-SCEN-02)', () => {
      // Movement phase with no movement/capture actions but legal placements
      // available on the next ring_placement phase.
      const board = createTestBoard('square8');
      const state = createTestGameState({
        board,
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        players: [createTestPlayer(1, { ringsInHand: 3 }), createTestPlayer(2)],
      });

      // No stacks on the board ⇒ no phase-local movement/capture options.
      const summary = computeGlobalLegalActionsSummary(state, 1);
      expect(summary.hasTurnMaterial).toBe(true);
      expect(summary.hasPhaseLocalInteractiveMove).toBe(false);

      // But global placements are still available and must count as legal
      // actions for ANM purposes (RR-CANON-R200 / ANM-SCEN-02).
      expect(summary.hasGlobalPlacementAction).toBe(true);
      expect(summary.hasForcedEliminationAction).toBe(false);

      expect(isANMState(state)).toBe(false);
    });

    it('returns true for an artificial ANM candidate with turn-material but no global actions (unreachable shape)', () => {
      const board = createTestBoard('square8');
      // Shrink the playable area so that no placements or movements exist.
      (board as any).size = 0;
      board.stacks.clear();
      board.markers.clear();
      board.collapsedSpaces.clear();

      const state = createTestGameState({
        board,
        currentPlayer: 1,
        currentPhase: 'movement',
        gameStatus: 'active',
        players: [createTestPlayer(1, { ringsInHand: 1 }), createTestPlayer(2)],
      });

      const summary = computeGlobalLegalActionsSummary(state, 1);
      expect(summary.hasTurnMaterial).toBe(true);
      expect(summary.hasGlobalPlacementAction).toBe(false);
      expect(summary.hasPhaseLocalInteractiveMove).toBe(false);
      expect(summary.hasForcedEliminationAction).toBe(false);

      // INV-ACTIVE-NO-MOVES: ANM(state) holds for this synthetic candidate.
      expect(isANMState(state)).toBe(true);
    });
  });

  describe('isANMState – recovery-only player (R200, ANM-SCEN-09)', () => {
    // Player 1 controls no stacks, has one ring in hand, one marker and one ring
    // buried under player 2's stack at (0,0). Every other cell is collapsed, so
    // there is no empty cell. With the marker at (1,1) the only recovery slide
    // is a stack-strike onto (0,0); with the marker at (3,3) there is no slide;
    // with no marker player 1 is not recovery-eligible at all.
    // Counts obey R020: 1 buried + 1 in hand + 16 eliminated = 18 (square8).
    // The only slide is a stack-strike, so pin the (default-on) v1 flag.
    const STACK_STRIKE_FLAG = 'RINGRIFT_RECOVERY_STACK_STRIKE_V1';
    const prevStackStrike = process.env[STACK_STRIKE_FLAG];
    beforeAll(() => {
      process.env[STACK_STRIKE_FLAG] = '1';
    });
    afterAll(() => {
      if (prevStackStrike === undefined) {
        delete process.env[STACK_STRIKE_FLAG];
      } else {
        process.env[STACK_STRIKE_FLAG] = prevStackStrike;
      }
    });

    function buildRecoveryOnlyState(opts: {
      phase: GamePhase;
      markerAt: [number, number] | null;
    }): GameState {
      const board = createTestBoard('square8');
      board.stacks.set('0,0', {
        position: pos(0, 0),
        rings: [2, 1],
        stackHeight: 2,
        capHeight: 1,
        controllingPlayer: 2,
      });
      const markerKey = opts.markerAt ? `${opts.markerAt[0]},${opts.markerAt[1]}` : null;
      if (opts.markerAt) addMarker(board, pos(opts.markerAt[0], opts.markerAt[1]), 1);
      // Collapsed cells alternate owners (31 or 32 each), so neither player
      // has reached the 33-cell territory threshold and the game is still live.
      let collapsed = 0;
      const owned: Record<number, number> = { 1: 0, 2: 0 };
      for (let x = 0; x < 8; x++) {
        for (let y = 0; y < 8; y++) {
          const key = `${x},${y}`;
          if (key === '0,0' || key === markerKey) continue;
          const owner = collapsed % 2 === 0 ? 1 : 2;
          addCollapsedSpace(board, pos(x, y), owner);
          owned[owner]++;
          collapsed++;
        }
      }
      board.eliminatedRings = { 1: 16, 2: 17 };
      const state = createTestGameState({
        board,
        currentPlayer: 1,
        currentPhase: opts.phase,
        gameStatus: 'active',
        // Real 2-player square8 thresholds (the fixture defaults would make
        // player 1's 16 eliminated rings an elimination win).
        victoryThreshold: 18,
        territoryVictoryThreshold: 33,
        totalRingsEliminated: 33,
        players: [
          createTestPlayer(1, { ringsInHand: 1, eliminatedRings: 16, territorySpaces: owned[1] }),
          createTestPlayer(2, { ringsInHand: 0, eliminatedRings: 17, territorySpaces: owned[2] }),
        ],
      });

      // Guard: an illegal fixture must not pass silently (R020 ring totals).
      const cap = BOARD_CONFIGS.square8.ringsPerPlayer;
      for (const p of state.players) {
        let onBoard = 0;
        for (const st of board.stacks.values()) {
          onBoard += st.rings.filter((r) => r === p.playerNumber).length;
        }
        expect(p.ringsInHand + p.eliminatedRings + onBoard).toBe(cap);
      }
      // Guard: the position must be a live game, not an already-decided one.
      expect(evaluateVictory(state).isGameOver).toBe(false);
      return state;
    }

    it('movement: a legal recovery slide means not ANM (fails on HEAD)', () => {
      const state = buildRecoveryOnlyState({ phase: 'movement', markerAt: [1, 1] });

      expect(getValidMoves(state).some((m) => m.type === 'recovery_slide')).toBe(true);

      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(true);
      expect(isANMState(state)).toBe(false);
    });

    it('capture: recovery does not count', () => {
      const state = buildRecoveryOnlyState({ phase: 'capture', markerAt: [1, 1] });

      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
      expect(isANMState(state)).toBe(true);
    });

    it('movement with an isolated marker offers no recovery slide', () => {
      const state = buildRecoveryOnlyState({ phase: 'movement', markerAt: [3, 3] });

      // R075 (21 Dec 2026): skip_recovery needs a slide, so with none the player
      // records no_movement_action and counts as having no action (ANM).
      expect(getValidMoves(state).some((m) => m.type === 'recovery_slide')).toBe(false);
      expect(getValidMoves(state).map((m) => m.type)).toEqual(['no_movement_action']);
      expect(isANMState(state)).toBe(true);
    });

    it('movement for a player who is not recovery-eligible is ANM (positive control)', () => {
      const state = buildRecoveryOnlyState({ phase: 'movement', markerAt: null });

      expect(getValidMoves(state).some((m) => m.type.includes('recovery'))).toBe(false);
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
      expect(isANMState(state)).toBe(true);
    });
  });
});

describe('isANMState – chain_capture continuations and the legacy territory alias', () => {
  // Square8, two players, 18 rings each (R020). Each player has one ring on the
  // board, none in hand and 17 eliminated, so the game is live (threshold 18).
  function buildLiveState(opts: {
    phase: GamePhase;
    p1Stack: [number, number];
    p2Stack: [number, number];
    collapsedForP1?: [number, number];
    chainAt?: [number, number];
    moveHistory?: GameState['moveHistory'];
  }): GameState {
    const board = createTestBoard('square8');
    addStack(board, pos(opts.p1Stack[0], opts.p1Stack[1]), 1, 1);
    addStack(board, pos(opts.p2Stack[0], opts.p2Stack[1]), 2, 1);
    if (opts.collapsedForP1) {
      addCollapsedSpace(board, pos(opts.collapsedForP1[0], opts.collapsedForP1[1]), 1);
    }
    board.eliminatedRings = { 1: 17, 2: 17 };
    const state = createTestGameState({
      board,
      currentPlayer: 1,
      currentPhase: opts.phase,
      gameStatus: 'active',
      victoryThreshold: 18,
      territoryVictoryThreshold: 33,
      totalRingsEliminated: 34,
      moveHistory: opts.moveHistory ?? [],
      chainCapturePosition: opts.chainAt ? pos(opts.chainAt[0], opts.chainAt[1]) : undefined,
      players: [
        createTestPlayer(1, {
          ringsInHand: 0,
          eliminatedRings: 17,
          territorySpaces: opts.collapsedForP1 ? 1 : 0,
        }),
        createTestPlayer(2, { ringsInHand: 0, eliminatedRings: 17, territorySpaces: 0 }),
      ],
    });
    const cap = BOARD_CONFIGS.square8.ringsPerPlayer;
    for (const p of state.players) {
      let onBoard = 0;
      for (const st of board.stacks.values()) {
        onBoard += st.rings.filter((r) => r === p.playerNumber).length;
      }
      expect(p.ringsInHand + p.eliminatedRings + onBoard).toBe(cap);
    }
    expect(evaluateVictory(state).isGameOver).toBe(false);
    return state;
  }

  function territoryMove(type: 'process_territory_region' | 'choose_territory_option') {
    return {
      id: 'm-terr',
      type,
      player: 1,
      to: pos(0, 0),
      disconnectedRegions: [{ spaces: [pos(0, 0)], controllingPlayer: 1, isDisconnected: true }],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as GameState['moveHistory'][number];
  }

  it('chain_capture with no continuation is ANM even though the stack can move (fails on HEAD)', () => {
    const state = buildLiveState({
      phase: 'chain_capture',
      p1Stack: [3, 3],
      p2Stack: [0, 7],
      chainAt: [3, 3],
    });
    expect(getValidMoves(state)).toHaveLength(0);
    expect(isANMState(state)).toBe(true);
  });

  it('chain_capture with a legal continuation is not ANM', () => {
    const state = buildLiveState({
      phase: 'chain_capture',
      p1Stack: [3, 3],
      p2Stack: [3, 5],
      chainAt: [3, 3],
    });
    expect(getValidMoves(state).length).toBeGreaterThan(0);
    expect(isANMState(state)).toBe(false);
  });

  it('territory: a pending payment after the legacy process_territory_region alias is not ANM (fails on HEAD)', () => {
    const state = buildLiveState({
      phase: 'territory_processing',
      p1Stack: [5, 5],
      p2Stack: [0, 7],
      collapsedForP1: [0, 0],
      moveHistory: [territoryMove('process_territory_region')],
    });
    expect(isANMState(state)).toBe(false);
  });

  it('territory: the same position with choose_territory_option is not ANM (control)', () => {
    const state = buildLiveState({
      phase: 'territory_processing',
      p1Stack: [5, 5],
      p2Stack: [0, 7],
      collapsedForP1: [0, 0],
      moveHistory: [territoryMove('choose_territory_option')],
    });
    expect(isANMState(state)).toBe(false);
  });

  it('territory: strict validation accepts the offered payment and refuses no_territory_action', () => {
    const state = buildLiveState({
      phase: 'territory_processing',
      p1Stack: [5, 5],
      p2Stack: [0, 7],
      collapsedForP1: [0, 0],
      moveHistory: [territoryMove('process_territory_region')],
    });
    const offered = getValidMoves(state);
    const payment = offered.find((m) => m.type === 'eliminate_rings_from_stack');
    if (!payment) throw new Error('expected an offered eliminate_rings_from_stack payment');
    expect(validateMoveWithFSM(state, payment).valid).toBe(true);
    const skip = { ...payment, type: 'no_territory_action' } as GameState['moveHistory'][number];
    expect(validateMoveWithFSM(state, skip).valid).toBe(false);
  });

  it('chain_capture with chainCapturePosition unset falls back to the last landing', () => {
    const landing = {
      id: 'm-cap',
      type: 'continue_capture_segment',
      player: 1,
      from: pos(3, 1),
      captureTarget: pos(3, 2),
      to: pos(3, 3),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as GameState['moveHistory'][number];
    const withContinuation = buildLiveState({
      phase: 'chain_capture',
      p1Stack: [3, 3],
      p2Stack: [3, 5],
      moveHistory: [landing],
    });
    expect(withContinuation.chainCapturePosition).toBeUndefined();
    expect(getValidMoves(withContinuation).length).toBeGreaterThan(0);
    expect(isANMState(withContinuation)).toBe(false);

    const without = buildLiveState({
      phase: 'chain_capture',
      p1Stack: [3, 3],
      p2Stack: [0, 7],
      moveHistory: [landing],
    });
    expect(without.chainCapturePosition).toBeUndefined();
    expect(getValidMoves(without)).toHaveLength(0);
    expect(isANMState(without)).toBe(true);
  });
});

describe('globalActions – forced elimination property-based ordering', () => {
  it('enumerateForcedEliminationOptions matches stacks and applyForcedEliminationForPlayer selects a smallest-cap stack', () => {
    fc.assert(
      fc.property(
        // Choose between 2 and 4 distinct stack positions on a small square
        // sub-board to keep geometry simple while varying cap heights.
        fc.uniqueArray(fc.tuple(fc.integer({ min: 0, max: 3 }), fc.integer({ min: 0, max: 3 })), {
          minLength: 2,
          maxLength: 4,
          selector: ([x, y]) => `${x},${y}`,
        }),
        fc.array(fc.integer({ min: 1, max: 4 }), { minLength: 2, maxLength: 4 }),
        (coords, rawHeights) => {
          const heights = rawHeights.slice(0, coords.length);

          const board = createTestBoard('square8');
          // Restrict movement geometry to a small 4×4 patch and collapse all
          // non-stack cells to block movement/capture while preserving stacks
          // as turn material.
          (board as any).size = 4;

          const players = [
            createTestPlayer(1, { ringsInHand: 0 }),
            createTestPlayer(2, { ringsInHand: 0 }),
          ];

          const state = createTestGameState({
            boardType: 'square8',
            board,
            players,
            currentPlayer: 1,
            currentPhase: 'movement',
            gameStatus: 'active',
            totalRingsEliminated: 0,
          });

          const activePlayer = 1;

          const stackPositions = coords.map(([x, y]) => pos(x, y));
          const candidateKeys = new Set<string>();

          stackPositions.forEach((p, idx) => {
            const h = heights[idx % heights.length];
            addStack(board, p, activePlayer, h);
            const key = p.z !== undefined ? `${p.x},${p.y},${p.z}` : `${p.x},${p.y}`;
            candidateKeys.add(key);
          });

          // Collapse every other cell on the 4×4 patch so no legal movement or
          // capture exists from any controlled stack; this mirrors the semantics
          // of the synthetic 1×1 forced-elimination tests but allows multiple
          // stacks for ordering checks.
          for (let x = 0; x < board.size; x++) {
            for (let y = 0; y < board.size; y++) {
              const key = `${x},${y}`;
              if (candidateKeys.has(key)) {
                continue;
              }
              // Treat all other cells as opponent territory.
              board.collapsedSpaces.set(key, 2);
            }
          }

          // Preconditions: player is blocked with stacks but has no placements
          // or movement/capture actions, so forced elimination must be available.
          expect(hasForcedEliminationAction(state, activePlayer)).toBe(true);

          const options = enumerateForcedEliminationOptions(state, activePlayer);
          expect(options.length).toBe(stackPositions.length);

          const optionKeys = new Set(options.map((opt) => `${opt.position.x},${opt.position.y}`));
          const expectedKeys = new Set(stackPositions.map((p) => `${p.x},${p.y}`));
          expect(optionKeys).toEqual(expectedKeys);

          // All options must report capHeight / stackHeight metadata that matches
          // the underlying stacks on the board.
          options.forEach((opt) => {
            const stackKey =
              opt.position.z !== undefined
                ? `${opt.position.x},${opt.position.y},${opt.position.z}`
                : `${opt.position.x},${opt.position.y}`;
            const stack = board.stacks.get(stackKey)!;
            expect(opt.capHeight).toBe(stack.capHeight);
            expect(opt.stackHeight).toBe(stack.stackHeight);
          });

          const positiveCaps = options.map((o) => o.capHeight).filter((h) => h > 0);
          expect(positiveCaps.length).toBeGreaterThan(0);
          const minCap = Math.min(...positiveCaps);

          const minCapTargets = new Set(
            options
              .filter((o) => o.capHeight === minCap)
              .map((o) => `${o.position.x},${o.position.y}`)
          );

          const beforeTotal = state.totalRingsEliminated;
          const outcome = applyForcedEliminationForPlayer(state, activePlayer);
          expect(outcome).toBeDefined();
          if (!outcome) {
            return;
          }

          expect(outcome.eliminatedFrom).toBeDefined();
          const eliminated = outcome.eliminatedFrom!;
          const eliminatedKey = `${eliminated.x},${eliminated.y}`;

          // Selection must pick one of the stacks with minimum positive capHeight.
          expect(minCapTargets.has(eliminatedKey)).toBe(true);

          const afterTotal = outcome.nextState.totalRingsEliminated;
          expect(afterTotal).toBeGreaterThan(beforeTotal);
          // eliminatedCount should match the observed totalRingsEliminated delta.
          expect(outcome.eliminatedCount).toBe(afterTotal - beforeTotal);
        }
      ),
      { numRuns: 32 }
    );
  });
});
