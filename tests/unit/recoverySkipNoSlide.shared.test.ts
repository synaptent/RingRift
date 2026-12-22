/**
 * R075 / R200 (user decision 21 Dec 2026, Mission 1222 brief 051).
 *
 * 1. A recovery-eligible player with no legal recovery slide records
 *    no_movement_action; skip_recovery needs at least one slide. Old records
 *    that wrote skip_recovery there still replay under recordedReplay.
 * 2. In the capture phase only an overtaking capture from the last move's
 *    landing counts as an action for the ANM check (skip_capture does not).
 *
 * The Python mirror is ai-service/tests/rules/test_recovery_skip_no_slide.py.
 */
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { isLegacyNoSlideSkipRecovery } from '../../src/shared/engine/aggregates/RecoveryAggregate';
import {
  enumerateCapturePhaseCaptures,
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
 * game is not over.
 */
function rawPosition(opts: {
  phase: string;
  stacks: ReturnType<typeof stack>[];
  markers?: Array<[number, number, number]>;
  free: Array<[number, number]>;
  moveHistory?: Raw[];
  hands?: [number, number];
}): Raw {
  const hands = opts.hands ?? [3, 3];
  const freeKeys = new Set(opts.free.map(([x, y]) => `${x},${y}`));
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
    const onBoard = opts.stacks.reduce((t, st) => t + st.rings.filter((r) => r === p).length, 0);
    eliminated[p] = cap - hands[p - 1] - onBoard;
  }
  return {
    gameId: 'b051',
    board: {
      type: 'square8',
      size: 8,
      stacks: Object.fromEntries(opts.stacks.map((s) => [`${s.position.x},${s.position.y}`, s])),
      markers: Object.fromEntries(
        (opts.markers ?? []).map(([x, y, p]) => [
          `${x},${y}`,
          { position: P(x, y), player: p, type: 'regular' },
        ])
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
    currentPhase: opts.phase,
    turnNumber: 1,
    moveHistory: opts.moveHistory ?? [],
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

// P1: no stacks, one marker at (0,0), one ring buried under P2's stack at (7,7).
// (0,0) is walled in by collapsed cells, so the marker cannot slide anywhere.
const rawNoSlide = () =>
  rawPosition({
    phase: 'movement',
    stacks: [stack(7, 7, [2, 1])],
    markers: [[0, 0, 1]],
    free: [cell(0, 0), cell(7, 7)],
  });
// Same, with (0,1) empty: a fallback slide exists.
const rawSlide = () =>
  rawPosition({
    phase: 'movement',
    stacks: [stack(7, 7, [2, 1])],
    markers: [[0, 0, 1]],
    free: [cell(0, 0), cell(0, 1), cell(7, 7)],
  });
const noSlide = () => position(rawNoSlide());
const slide = () => position(rawSlide());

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

const same = (a: GameState, b: GameState) => {
  expect(a.currentPhase).toBe(b.currentPhase);
  expect(a.currentPlayer).toBe(b.currentPlayer);
  expect([...a.board.stacks.keys()]).toEqual([...b.board.stacks.keys()]);
  expect([...a.board.markers.keys()]).toEqual([...b.board.markers.keys()]);
  expect(a.players.map((p) => p.ringsInHand)).toEqual(b.players.map((p) => p.ringsInHand));
};

describe('R075: a recovery-eligible player with no slide records no_movement_action', () => {
  describe('no slide', () => {
    it('offers exactly [no_movement_action] (fails on HEAD: it offered skip_recovery)', () => {
      expect(getValidMoves(noSlide()).map((m) => m.type)).toEqual(['no_movement_action']);
    });

    it('refuses a live skip_recovery with a clear reason (fails on HEAD)', () => {
      const state = noSlide();
      const strict = validateMoveWithFSM(state, bookkeeping('skip_recovery'));
      expect(strict.valid).toBe(false);
      expect(strict.reason).toMatch(/no_movement_action/);
      expect(() => processTurn(state, bookkeeping('skip_recovery'))).toThrow(
        /no recovery slide exists/
      );
    });

    it('accepts no_movement_action: line_processing, same player, same next state as the old skip (fails on HEAD)', () => {
      const state = noSlide();
      expect(validateMoveWithFSM(state, bookkeeping('no_movement_action')).valid).toBe(true);
      const next = processTurn(state, bookkeeping('no_movement_action')).nextState;
      expect(next.currentPhase).toBe('line_processing');
      expect(next.currentPlayer).toBe(1);
      // The old skip, replayed from a record, gives the same state.
      const oldSkip = processTurn(state, bookkeeping('skip_recovery'), {
        recordedReplay: true,
      }).nextState;
      same(next, oldSkip);
    });

    it('is still ANM for that player', () => {
      const state = noSlide();
      expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
      expect(isANMState(state)).toBe(true);
    });
  });

  describe('old records', () => {
    it('strict recorded replay accepts the old skip and gives the no_movement_action state', () => {
      const state = noSlide();
      const skip = bookkeeping('skip_recovery');
      expect(isLegacyNoSlideSkipRecovery(state, skip)).toBe(true);
      expect(validateMoveWithFSM(state, skip, false, { recordedReplay: true }).valid).toBe(true);
      const replayed = processTurn(state, skip, { recordedReplay: true }).nextState;
      same(replayed, processTurn(state, bookkeeping('no_movement_action')).nextState);
    });

    it('live and replayCompatibility-only paths keep their own rules', () => {
      const state = noSlide();
      const skip = bookkeeping('skip_recovery');
      // Live: refused.
      expect(validateMoveWithFSM(state, skip).valid).toBe(false);
      expect(() => processTurn(state, skip)).toThrow();
      // The legacy-compat path already trusted recorded moves.
      expect(validateMoveWithFSM(state, skip, false, { replayCompatibility: true }).valid).toBe(
        true
      );
    });

    it('replayRecordedActions accepts the old skip and matches no_movement_action', () => {
      const record = (type: string) => ({
        initialState: rawNoSlide(),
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
      const legacy = replayRecordedActions(record('skip_recovery'));
      const canonical = replayRecordedActions(record('no_movement_action'));
      expect(legacy.currentPhase).toBe('line_processing');
      same(legacy, canonical);
    });

    it('is not a legacy record when a slide exists or the player is not eligible', () => {
      expect(isLegacyNoSlideSkipRecovery(slide(), bookkeeping('skip_recovery'))).toBe(false);
      const ineligible = position(
        rawPosition({
          phase: 'movement',
          stacks: [stack(7, 7, [2])],
          free: [cell(0, 0), cell(7, 7)],
        })
      );
      expect(isLegacyNoSlideSkipRecovery(ineligible, bookkeeping('skip_recovery'))).toBe(false);
      expect(() =>
        processTurn(ineligible, bookkeeping('skip_recovery'), { recordedReplay: true })
      ).toThrow();
    });
  });

  describe('control: a slide exists', () => {
    it('offers the slides and skip_recovery, accepts the skip and refuses no_movement_action', () => {
      const state = slide();
      const types = getValidMoves(state).map((m) => m.type);
      expect(types).toContain('recovery_slide');
      expect(types.filter((t) => t === 'skip_recovery')).toHaveLength(1);
      expect(types).not.toContain('no_movement_action');
      expect(validateMoveWithFSM(state, bookkeeping('skip_recovery')).valid).toBe(true);
      expect(validateMoveWithFSM(state, bookkeeping('no_movement_action')).valid).toBe(false);
      expect(processTurn(state, bookkeeping('skip_recovery')).nextState.currentPhase).toBe(
        'line_processing'
      );
      expect(isANMState(state)).toBe(false);
    });

    it('strict recorded replay of a skip with a slide still works', () => {
      const state = slide();
      expect(
        processTurn(state, bookkeeping('skip_recovery'), { recordedReplay: true }).nextState
          .currentPhase
      ).toBe('line_processing');
    });
  });
});

describe('R200: capture-phase ANM counts only captures from the last move landing', () => {
  const landed = (x: number, y: number) => [
    {
      id: 'h1',
      type: 'move_stack',
      player: 1,
      from: P(x, y - 2),
      to: P(x, y),
      moveNumber: 1,
      timestamp: '2026-01-01T00:00:00.000Z',
      thinkTime: 0,
    },
  ];

  // P1 lands on (3,3). It can still move, but nothing can be captured from there.
  const noCaptureFromLanding = () =>
    position(
      rawPosition({
        phase: 'capture',
        stacks: [stack(3, 3, [1]), stack(0, 7, [2])],
        free: ALL_CELLS,
        hands: [0, 3], // no rings in hand: placement cannot count as an action
        moveHistory: landed(3, 3),
      })
    );
  // P2 stack next to the landing with an empty cell behind it: a capture exists.
  const captureFromLanding = () =>
    position(
      rawPosition({
        phase: 'capture',
        stacks: [stack(3, 3, [1]), stack(3, 4, [2])],
        free: ALL_CELLS,
        hands: [0, 3], // no rings in hand: placement cannot count as an action
        moveHistory: landed(3, 3),
      })
    );
  // P1 has a capture, but from a stack that is not the one that just landed.
  const captureElsewhere = () =>
    position(
      rawPosition({
        phase: 'capture',
        stacks: [stack(3, 3, [1]), stack(0, 0, [1]), stack(0, 1, [2])],
        free: ALL_CELLS,
        hands: [0, 3], // no rings in hand: placement cannot count as an action
        moveHistory: landed(3, 3),
      })
    );

  it('S1: no capture from the landing but free moves elsewhere is ANM (fails on HEAD)', () => {
    const state = noCaptureFromLanding();
    expect(enumerateCapturePhaseCaptures(state, 1)).toEqual([]);
    expect(getValidMoves(state).map((m) => m.type)).toEqual(['skip_capture']);
    expect(hasPhaseLocalInteractiveMove(state, 1)).toBe(false);
    expect(isANMState(state)).toBe(true);
  });

  it('a capture from the landing is not ANM (control, same before and after)', () => {
    // Uses only functions that exist before and after this change.
    const state = captureFromLanding();
    const offered = getValidMoves(state).map((m) => m.type);
    expect(offered).toContain('overtaking_capture');
    expect(isANMState(state)).toBe(false);
  });

  it('the shared capture-phase helper finds the capture from the landing (new helper)', () => {
    expect(enumerateCapturePhaseCaptures(captureFromLanding(), 1).length).toBeGreaterThan(0);
  });

  it('a capture from another stack does not count (fails on HEAD)', () => {
    const state = captureElsewhere();
    expect(enumerateCapturePhaseCaptures(state, 1)).toEqual([]);
    expect(getValidMoves(state).map((m) => m.type)).toEqual(['skip_capture']);
    expect(isANMState(state)).toBe(true);
  });

  it('getValidMoves and the ANM check use the same captures', () => {
    for (const state of [noCaptureFromLanding(), captureFromLanding(), captureElsewhere()]) {
      const offered = getValidMoves(state).filter((m) => m.type === 'overtaking_capture');
      expect(offered.map((m) => m.id)).toEqual(
        enumerateCapturePhaseCaptures(state, 1).map((m) => m.id)
      );
    }
  });
});
