/**
 * R075: a player with rings in hand but no legal placement records
 * no_placement_action (a forced no-op), never skip_placement (a declined
 * choice). Old records that wrote skip_placement there still replay under
 * replayCompatibility. The Python mirror is in
 * ai-service/tests/rules/test_placement_helpers.py (same positions).
 */
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { evaluateSkipPlacementEligibility as evaluateAggregate } from '../../src/shared/engine/aggregates/PlacementAggregate';
import { evaluateSkipPlacementEligibility as evaluateHelper } from '../../src/shared/engine/placementHelpers';
import { validateSkipPlacement } from '../../src/shared/engine/validators/PlacementValidator';
import {
  hasGlobalPlacementAction,
  hasPhaseLocalInteractiveMove,
  isANMState,
} from '../../src/shared/engine/globalActions';
import { evaluateVictory } from '../../src/shared/engine';
import { replayRecordedActions } from '../../src/shared/replay/recordedActions';
import { BOARD_CONFIGS } from '../../src/shared/types/game';
import type { GameState, Move } from '../../src/shared/types/game';

const P = (x: number, y: number) => ({ x, y });

function stack(x: number, y: number, rings: number[]) {
  const top = rings[0];
  let cap = 0;
  for (const r of rings) {
    if (r !== top) break;
    cap++;
  }
  return {
    position: P(x, y),
    rings,
    stackHeight: rings.length,
    capHeight: cap,
    controllingPlayer: top,
  };
}

type Raw = Record<string, any>;

/**
 * square8 where every cell outside `free` is collapsed, owners alternating.
 * Ring totals follow R020 (hand + eliminated + on board = ringsPerPlayer for
 * each player), territorySpaces matches collapsed-space ownership, and the
 * game is not over. Returns the serialized form so recordings can start there.
 */
function rawPosition(
  stacks: ReturnType<typeof stack>[],
  markers: Array<[number, number, number]>,
  free: Array<[number, number]>,
  hands: [number, number] = [3, 3]
): Raw {
  const freeKeys = new Set(free.map(([x, y]) => `${x},${y}`));
  const collapsedSpaces: Record<string, number> = {};
  const owned: Record<number, number> = { 1: 0, 2: 0 };
  let n = 0;
  for (let x = 0; x < 8; x++) {
    for (let y = 0; y < 8; y++) {
      if (freeKeys.has(`${x},${y}`)) continue;
      const owner = n++ % 2 === 0 ? 1 : 2;
      collapsedSpaces[`${x},${y}`] = owner;
      owned[owner]++;
    }
  }
  const cap = BOARD_CONFIGS.square8.ringsPerPlayer;
  const eliminated: Record<number, number> = {};
  for (const p of [1, 2]) {
    const onBoard = stacks.reduce((t, st) => t + st.rings.filter((r) => r === p).length, 0);
    eliminated[p] = cap - hands[p - 1] - onBoard;
  }
  return {
    gameId: 'b050',
    board: {
      type: 'square8',
      size: 8,
      stacks: Object.fromEntries(stacks.map((s) => [`${s.position.x},${s.position.y}`, s])),
      markers: Object.fromEntries(
        markers.map(([x, y, p]) => [`${x},${y}`, { position: P(x, y), player: p, type: 'regular' }])
      ),
      collapsedSpaces,
      eliminatedRings: eliminated,
    },
    players: [1, 2].map((p) => ({
      playerNumber: p,
      ringsInHand: hands[p - 1],
      eliminatedRings: eliminated[p],
      territorySpaces: owned[p],
    })),
    currentPlayer: 1,
    currentPhase: 'ring_placement',
    turnNumber: 1,
    moveHistory: [],
    gameStatus: 'active',
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
    totalRingsEliminated: eliminated[1] + eliminated[2],
  };
}

function position(raw: Raw): GameState {
  const state = deserializeGameState(raw as any) as GameState;
  // Guard: an illegal fixture must not pass silently.
  const cap = BOARD_CONFIGS.square8.ringsPerPlayer;
  for (const p of state.players) {
    let onBoard = 0;
    for (const st of state.board.stacks.values()) {
      onBoard += st.rings.filter((r) => r === p.playerNumber).length;
    }
    expect(p.ringsInHand + p.eliminatedRings + onBoard).toBe(cap);
    const owned = [...state.board.collapsedSpaces.values()].filter((o) => o === p.playerNumber);
    expect(p.territorySpaces).toBe(owned.length);
    expect(owned.length).toBeLessThan(state.territoryVictoryThreshold);
  }
  expect(evaluateVictory(state).isGameOver).toBe(false);
  return state;
}

const cell = (x: number, y: number): [number, number] => [x, y];
const ALL_CELLS: Array<[number, number]> = [];
for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) ALL_CELLS.push(cell(x, y));

// P1 height-3 stack at (0,0) can slide over P2 markers to (3,0). Placing on
// (7,7) or on its own stack leaves a stack with no move, so no placement is legal.
const rawBlockedCanMove = () =>
  rawPosition(
    [stack(0, 0, [1, 1, 1]), stack(7, 7, [2])],
    [
      [1, 0, 2],
      [2, 0, 2],
      [3, 0, 2],
    ],
    [cell(0, 0), cell(1, 0), cell(2, 0), cell(3, 0), cell(7, 7)]
  );
const blockedCanMove = () => position(rawBlockedCanMove());

// P1 single ring at (0,0) is walled in; the only other open cell is (7,7).
const rawBlockedCannotMove = () =>
  rawPosition([stack(0, 0, [1]), stack(7, 7, [2])], [], [cell(0, 0), cell(7, 7)]);
const blockedCannotMove = () => position(rawBlockedCannotMove());

// P1 controls no stack but owns a marker and has a ring buried under P2's
// stack: recovery-eligible, with no legal placement.
const rawBlockedRecovery = () =>
  rawPosition([stack(7, 7, [2, 1])], [[0, 0, 1]], [cell(0, 0), cell(7, 7)]);
const blockedRecovery = () => position(rawBlockedRecovery());

// Open board: placements exist, and the stack at (3,3) can move.
const placementAvailable = () =>
  position(rawPosition([stack(3, 3, [1]), stack(7, 7, [2])], [], ALL_CELLS));

const bookkeeping = (type: Move['type']): Move =>
  ({
    id: `m-${type}`,
    type,
    player: 1,
    to: P(0, 0),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  }) as Move;

describe('R075: no_placement_action when rings are in hand but no placement is legal', () => {
  describe('blocked, can move', () => {
    it('offers only no_placement_action', () => {
      const state = blockedCanMove();
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(getValidMoves(state).map((m) => m.type)).toEqual(['no_placement_action']);
    });

    it('refuses skip_placement with a clear reason in every skip-eligibility check', () => {
      const state = blockedCanMove();
      const aggregate = evaluateAggregate(state, 1);
      expect(aggregate.eligible).toBe(false);
      expect(aggregate.code).toBe('NO_LEGAL_PLACEMENT');
      expect(aggregate.reason).toMatch(/no_placement_action/);
      expect(evaluateHelper(state, 1).canSkip).toBe(false);
      expect(
        validateSkipPlacement(state as any, { type: 'SKIP_PLACEMENT', playerId: 1 }).valid
      ).toBe(false);
      const legacy = validateMove(state, bookkeeping('skip_placement'));
      expect(legacy.valid).toBe(false);
      expect(legacy.reason).toMatch(/no legal placement/);
      const strictFsm = validateMoveWithFSM(state, bookkeeping('skip_placement'));
      expect(strictFsm.valid).toBe(false);
      expect(strictFsm.reason).toMatch(/no legal placement/);
    });

    it('accepts no_placement_action and moves on to movement for the same player', () => {
      const state = blockedCanMove();
      expect(validateMoveWithFSM(state, bookkeeping('no_placement_action')).valid).toBe(true);
      const next = processTurn(state, bookkeeping('no_placement_action')).nextState;
      expect(next.currentPhase).toBe('movement');
      expect(next.currentPlayer).toBe(1);
    });

    it('is not ANM: the player can move after no_placement_action', () => {
      const state = blockedCanMove();
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(true);
      expect(isANMState(state)).toBe(false);
    });

    it('still replays an old skip_placement record to the same next state', () => {
      // Strict validation refuses the skip; replayCompatibility still accepts it.
      const state = blockedCanMove();
      const skip = bookkeeping('skip_placement');
      expect(validateMoveWithFSM(state, skip).valid).toBe(false);
      expect(validateMoveWithFSM(state, skip, false, { replayCompatibility: true }).valid).toBe(
        true
      );
      // Strict replay of a recorded game (recordedReplay) also accepts it; live play does not.
      expect(validateMoveWithFSM(state, skip, false, { recordedReplay: true }).valid).toBe(true);
      expect(() => processTurn(state, skip)).toThrow(/no legal placement/);
      const strictReplay = processTurn(state, skip, { recordedReplay: true }).nextState;
      const canonicalNext = processTurn(state, bookkeeping('no_placement_action')).nextState;
      expect(strictReplay.currentPhase).toBe(canonicalNext.currentPhase);
      expect(strictReplay.currentPlayer).toBe(canonicalNext.currentPlayer);
      expect([...strictReplay.board.stacks.keys()]).toEqual([...canonicalNext.board.stacks.keys()]);
      const legacy = processTurn(state, skip, { replayCompatibility: true }).nextState;
      const canonical = processTurn(state, bookkeeping('no_placement_action')).nextState;
      expect(legacy.currentPhase).toBe(canonical.currentPhase);
      expect(legacy.currentPlayer).toBe(canonical.currentPlayer);
      expect([...legacy.board.stacks.keys()]).toEqual([...canonical.board.stacks.keys()]);
      expect(legacy.players.map((p) => p.ringsInHand)).toEqual(
        canonical.players.map((p) => p.ringsInHand)
      );
    });
  });

  describe('recorded replay', () => {
    const record = (raw: Raw, type: string) => ({
      initialState: raw,
      boardType: 'square8',
      numPlayers: 2,
      totalMoves: 1,
      completed: false,
      moves: [
        {
          id: 'r1',
          type,
          player: 1,
          moveNumber: 1,
          to: P(0, 0),
          timestamp: '2026-01-01T00:00:00.000Z',
        },
      ],
    });

    it('replayRecordedActions accepts a blocked skip_placement and matches no_placement_action', () => {
      const raw = rawBlockedCanMove();
      const legacy = replayRecordedActions(record(raw, 'skip_placement'));
      const canonical = replayRecordedActions(record(raw, 'no_placement_action'));
      expect(legacy.currentPhase).toBe('movement');
      expect(legacy.currentPlayer).toBe(canonical.currentPlayer);
      expect(legacy.currentPhase).toBe(canonical.currentPhase);
      expect([...legacy.board.stacks.keys()]).toEqual([...canonical.board.stacks.keys()]);
    });

    it('accepts a recovery-eligible blocked skip (the old rules allowed it)', () => {
      const state = blockedRecovery();
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(isANMState(state)).toBe(false);
      const replayed = replayRecordedActions(record(rawBlockedRecovery(), 'skip_placement'));
      expect(replayed.currentPhase).toBe('movement');
    });

    it('refuses a cannot-move blocked skip: the old rules never accepted it', () => {
      const raw = rawBlockedCannotMove();
      expect(() => replayRecordedActions(record(raw, 'skip_placement'))).toThrow(/invalid action/);
      expect(() =>
        processTurn(blockedCannotMove(), bookkeeping('skip_placement'), { recordedReplay: true })
      ).toThrow();
      expect(replayRecordedActions(record(raw, 'no_placement_action')).currentPhase).toBe(
        'movement'
      );
    });
  });

  describe('blocked, cannot move', () => {
    it('offers only no_placement_action (unchanged)', () => {
      const state = blockedCannotMove();
      expect(hasGlobalPlacementAction(state, 1)).toBe(false);
      expect(getValidMoves(state).map((m) => m.type)).toEqual(['no_placement_action']);
      expect(evaluateAggregate(state, 1).eligible).toBe(false);
    });
  });

  describe('control: a placement is available', () => {
    it('offers placements and skip_placement, and refuses no_placement_action', () => {
      const state = placementAvailable();
      expect(hasGlobalPlacementAction(state, 1)).toBe(true);
      const types = new Set(getValidMoves(state).map((m) => m.type));
      expect(types.has('place_ring')).toBe(true);
      expect(types.has('skip_placement')).toBe(true);
      expect(types.has('no_placement_action')).toBe(false);
      expect(evaluateAggregate(state, 1).eligible).toBe(true);
      expect(validateMoveWithFSM(state, bookkeeping('skip_placement')).valid).toBe(true);
      expect(validateMoveWithFSM(state, bookkeeping('no_placement_action')).valid).toBe(false);
      expect(isANMState(state)).toBe(false);
    });
  });
});
