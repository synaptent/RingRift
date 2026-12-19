/**
 * Turn rotation in 3- and 4-player games, through the real turn orchestrator.
 *
 * Every position is built by hand and every move is a literal (type, from, to).
 * A move that the engine itself enumerates (getValidMoves) is looked up in that
 * list first, so a test cannot pass on a move the engine would not offer.
 * The two bookkeeping moves of a quiet turn (no_line_action, no_territory_action)
 * are not enumerated by getValidMoves for a phase with nothing to decide; the
 * engine announces them as a pending decision instead, and the test asserts that
 * announcement before it applies the literal move.
 *
 * What a quiet turn looks like here, per player: ring_placement (no rings in
 * hand, so the engine offers only no_placement_action) -> movement (one
 * move_stack) -> line_processing (no_line_action) -> territory_processing
 * (no_territory_action, the turn-ending move) -> next player in ring_placement.
 */

import { processTurn, getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type {
  Board,
  BoardType,
  GamePhase,
  GameState,
  Move,
  Player,
  Position,
} from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

type StackSpec = { at: Position; rings: number[] };

const BOARDS: Record<string, { boardType: BoardType; size: number; victoryThreshold: number }> = {
  square8: { boardType: 'square8', size: 8, victoryThreshold: 19 },
  square19: { boardType: 'square19', size: 19, victoryThreshold: 73 },
};

function makePlayer(playerNumber: number, ringsInHand: number): Player {
  return {
    id: `player-${playerNumber}`,
    username: `Player ${playerNumber}`,
    playerNumber,
    type: 'human',
    isReady: true,
    timeRemaining: 600000,
    ringsInHand,
    eliminatedRings: 0,
    territorySpaces: 0,
  };
}

function buildState(opts: {
  board: keyof typeof BOARDS;
  ringsInHand: number[]; // index 0 is player 1
  stacks: StackSpec[];
  currentPlayer: number;
  phase: GamePhase;
}): GameState {
  const cfg = BOARDS[opts.board];
  const stacks = new Map();
  for (const s of opts.stacks) {
    stacks.set(positionToString(s.at), {
      position: s.at,
      rings: s.rings,
      stackHeight: s.rings.length,
      capHeight: 1,
      controllingPlayer: s.rings[0],
    });
  }
  const board: Board = {
    type: cfg.boardType,
    size: cfg.size,
    stacks,
    markers: new Map(),
    territories: new Map(),
    formedLines: [],
    collapsedSpaces: new Map(),
    eliminatedRings: {},
  };
  const n = opts.ringsInHand.length;
  return {
    id: 'rotation-test',
    currentPlayer: opts.currentPlayer,
    currentPhase: opts.phase,
    gameStatus: 'active',
    boardType: cfg.boardType,
    players: opts.ringsInHand.map((hand, i) => makePlayer(i + 1, hand)),
    board,
    moveHistory: [],
    history: [],
    lastMoveAt: new Date(),
    createdAt: new Date(),
    isRated: false,
    spectators: [],
    timeControl: { type: 'rapid', initialTime: 600000, increment: 0 },
    maxPlayers: n,
    // NOTE(owner): 36 does not match the 3-4 rings actually on the board; the only read of
    // it in turnOrchestrator.ts is a step bound (:347-354), so the position is just unrealistic.
    totalRingsInPlay: 36,
    victoryThreshold: cfg.victoryThreshold,
  } as GameState;
}

function literalMove(type: 'no_line_action' | 'no_territory_action', state: GameState): Move {
  return {
    id: `${type}-${state.moveHistory.length + 1}`,
    type,
    player: state.currentPlayer,
    to: { x: 0, y: 0 },
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: state.moveHistory.length + 1,
  } as Move;
}

/**
 * Apply one move and append it to moveHistory, as the host does after processTurn returns.
 *
 * NOTE(owner): processTurn does not append the applied move to
 * nextState.moveHistory (checked by running: the length is the same before and
 * after, for every move type used here). The engine tells whether the player
 * acted this turn from moveHistory (computeHadAnyActionThisTurn,
 * src/shared/engine/orchestration/turnOrchestrator.ts:4076). Without the
 * append, no_line_action sees no action and, since the player has stacks, goes
 * to forced_elimination (turnOrchestrator.ts:3212-3233). The following
 * no_territory_action is then non-canonical. Hosts append after processTurn:
 * src/server/game/GameEngine.ts:971, src/client/sandbox/ClientSandboxEngine.ts:1684,
 * src/shared/replay/CanonicalReplayEngine.ts:311-327; turnOrchestrator.ts:3211
 * says the host adds the move after processTurn returns.
 */
function apply(state: GameState, move: Move) {
  const result = processTurn(state, move);
  const next: GameState = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
  return { result, next };
}

/** Find, in the engine's own list, the single move with this type and these coordinates. */
function offered(
  state: GameState,
  type: Move['type'],
  from: Position | undefined,
  to: Position
): Move {
  const matches = getValidMoves(state).filter(
    (m) =>
      m.type === type &&
      m.player === state.currentPlayer &&
      (from === undefined ? m.from === undefined : m.from?.x === from.x && m.from?.y === from.y) &&
      m.to?.x === to.x &&
      m.to?.y === to.y
  );
  expect(matches).toHaveLength(1);
  return matches[0];
}

/**
 * Play one whole quiet turn for the current player: no_placement_action,
 * move_stack from -> to, no_line_action, no_territory_action. Asserts every
 * intermediate step stays with the same player, then returns the result of the
 * turn-ending move and the state after it.
 */
function playQuietTurn(start: GameState, from: Position, to: Position) {
  const player = start.currentPlayer;
  expect(start.currentPhase).toBe('ring_placement');

  // 1. No rings in hand: the engine offers exactly one move, no_placement_action.
  const placementMoves = getValidMoves(start);
  expect(placementMoves.map((m) => m.type)).toEqual(['no_placement_action']);
  const s1 = apply(start, placementMoves[0]);
  expect(s1.result.status).toBe('complete');
  expect(s1.next.currentPlayer).toBe(player);
  expect(s1.next.currentPhase).toBe('movement');

  // 2. The stack move, taken from the engine's own list.
  const s2 = apply(s1.next, offered(s1.next, 'move_stack', from, to));
  expect(s2.result.status).toBe('awaiting_decision');
  expect(s2.result.pendingDecision?.type).toBe('no_line_action_required');
  expect(s2.next.currentPlayer).toBe(player);
  expect(s2.next.currentPhase).toBe('line_processing');

  // 3. Nothing to decide in line_processing: engine lists no move, host sends no_line_action.
  expect(getValidMoves(s2.next)).toEqual([]);
  const s3 = apply(s2.next, literalMove('no_line_action', s2.next));
  expect(s3.result.status).toBe('awaiting_decision');
  expect(s3.result.pendingDecision?.type).toBe('no_territory_action_required');
  expect(s3.next.currentPlayer).toBe(player);
  expect(s3.next.currentPhase).toBe('territory_processing');

  // 4. The turn-ending move.
  expect(getValidMoves(s3.next)).toEqual([]);
  return apply(s3.next, literalMove('no_territory_action', s3.next));
}

function expectHandOff(
  turn: { result: ReturnType<typeof processTurn>; next: GameState },
  expectedNextPlayer: number
) {
  expect(turn.result.status).toBe('complete');
  expect(turn.result.pendingDecision).toBeUndefined();
  expect(turn.result.nextState.currentPlayer).toBe(expectedNextPlayer);
  expect(turn.result.nextState.currentPhase).toBe('ring_placement');
  expect(turn.result.nextState.gameStatus).toBe('active');
}

describe.each(Object.keys(BOARDS))('turn rotation through processTurn on %s', (boardKey) => {
  const far = BOARDS[boardKey].size - 1;
  const corner1 = { x: 0, y: 0 };
  const corner2 = { x: far, y: 0 };
  const corner3 = { x: 0, y: far };
  const corner4 = { x: far, y: far };

  it('3 players: 1 -> 2 -> 3 -> 1 -> 2, each hand-off lands in ring_placement', () => {
    let state = buildState({
      board: boardKey,
      ringsInHand: [0, 0, 0],
      stacks: [
        { at: corner1, rings: [1] },
        { at: corner2, rings: [2] },
        { at: corner3, rings: [3] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const t1 = playQuietTurn(state, corner1, { x: 1, y: 0 });
    expectHandOff(t1, 2);
    state = t1.next;

    const t2 = playQuietTurn(state, corner2, { x: far, y: 1 });
    expectHandOff(t2, 3);
    state = t2.next;

    const t3 = playQuietTurn(state, corner3, { x: 1, y: far });
    expectHandOff(t3, 1); // wrap from the last seat to the first
    state = t3.next;

    // The second lap proves it is a cycle and not a one-off.
    const t4 = playQuietTurn(state, { x: 1, y: 0 }, { x: 2, y: 0 });
    expectHandOff(t4, 2);
  });

  it('4 players: 1 -> 2 -> 3 -> 4 -> 1 -> 2, including the wrap from 4 to 1', () => {
    let state = buildState({
      board: boardKey,
      ringsInHand: [0, 0, 0, 0],
      stacks: [
        { at: corner1, rings: [1] },
        { at: corner2, rings: [2] },
        { at: corner3, rings: [3] },
        { at: corner4, rings: [4] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const t1 = playQuietTurn(state, corner1, { x: 1, y: 0 });
    expectHandOff(t1, 2);
    state = t1.next;

    const t2 = playQuietTurn(state, corner2, { x: far, y: 1 });
    expectHandOff(t2, 3);
    state = t2.next;

    const t3 = playQuietTurn(state, corner3, { x: 1, y: far });
    expectHandOff(t3, 4);
    state = t3.next;

    const t4 = playQuietTurn(state, corner4, { x: far - 1, y: far - 1 });
    expectHandOff(t4, 1); // wrap from 4 to 1
    state = t4.next;

    const t5 = playQuietTurn(state, { x: 1, y: 0 }, { x: 2, y: 0 });
    expectHandOff(t5, 2);
  });
});

describe('skipping a player who has no rings anywhere (4 players, square8)', () => {
  // NOTE(owner): who is skipped. computeNextNonEliminatedPlayer
  // (src/shared/engine/orchestration/turnOrchestrator.ts:290-313) walks forward
  // from the player who just moved and returns the first seat for which
  // playerHasAnyRings (src/shared/engine/globalActions.ts:83-109) is true. That is
  // false only when the player has no rings in hand (line 90) and no ring of
  // theirs anywhere in any stack's rings array, buried ones included (lines 97-105).
  // The turn-ending move reaches it at turnOrchestrator.ts:2610 (no_territory_action).

  it('player 2 has no rings in hand and none on the board: player 1 hands to player 3', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [0, 0, 0, 0],
      stacks: [
        { at: { x: 0, y: 0 }, rings: [1] },
        { at: { x: 0, y: 7 }, rings: [3] },
        { at: { x: 7, y: 7 }, rings: [4] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const turn = playQuietTurn(state, { x: 0, y: 0 }, { x: 1, y: 0 });
    expectHandOff(turn, 3);
  });

  it('wrap skip: player 1 has no rings anywhere, so player 4 hands to player 2', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [0, 0, 0, 0],
      stacks: [
        { at: { x: 7, y: 0 }, rings: [2] },
        { at: { x: 0, y: 7 }, rings: [3] },
        { at: { x: 7, y: 7 }, rings: [4] },
      ],
      currentPlayer: 4,
      phase: 'ring_placement',
    });

    const turn = playQuietTurn(state, { x: 7, y: 7 }, { x: 7, y: 6 });
    expectHandOff(turn, 2);
  });

  it('player 2 has no rings in hand but owns a stack: not skipped, player 1 hands to player 2', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [0, 0, 0, 0],
      stacks: [
        { at: { x: 0, y: 0 }, rings: [1] },
        { at: { x: 7, y: 0 }, rings: [2] },
        { at: { x: 0, y: 7 }, rings: [3] },
        { at: { x: 7, y: 7 }, rings: [4] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const turn = playQuietTurn(state, { x: 0, y: 0 }, { x: 1, y: 0 });
    expectHandOff(turn, 2);
  });

  it('player 2 has no rings in hand and only a buried ring inside a player 3 stack: not skipped', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [0, 0, 0, 0],
      stacks: [
        { at: { x: 0, y: 0 }, rings: [1] },
        { at: { x: 0, y: 7 }, rings: [3, 2] },
        { at: { x: 7, y: 7 }, rings: [4] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const turn = playQuietTurn(state, { x: 0, y: 0 }, { x: 1, y: 0 });
    expectHandOff(turn, 2);
  });

  it('player 2 has no stacks but one ring in hand: not skipped', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [0, 1, 0, 0],
      stacks: [
        { at: { x: 0, y: 0 }, rings: [1] },
        { at: { x: 0, y: 7 }, rings: [3] },
        { at: { x: 7, y: 7 }, rings: [4] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    const turn = playQuietTurn(state, { x: 0, y: 0 }, { x: 1, y: 0 });
    expectHandOff(turn, 2);
  });
});

describe('place_ring in a 3-player game (square8)', () => {
  it('does not end the turn: player 1 stays current and moves on to movement with the placed stack as the only mover', () => {
    const state = buildState({
      board: 'square8',
      ringsInHand: [5, 5, 5],
      stacks: [
        { at: { x: 0, y: 0 }, rings: [1] },
        { at: { x: 7, y: 0 }, rings: [2] },
        { at: { x: 0, y: 7 }, rings: [3] },
      ],
      currentPlayer: 1,
      phase: 'ring_placement',
    });

    // The engine offers one place_ring per legal count at 3,3 (1, 2 and 3 rings);
    // take the single-ring placement.
    const placeOptions = getValidMoves(state).filter(
      (m) => m.type === 'place_ring' && m.to.x === 3 && m.to.y === 3
    );
    expect(placeOptions.map((m) => m.placementCount)).toEqual([1, 2, 3]);
    const place = placeOptions[0];

    const { result, next } = apply(state, place);

    expect(result.status).toBe('complete');
    expect(result.pendingDecision).toBeUndefined();
    expect(next.currentPlayer).toBe(1);
    expect(next.currentPhase).toBe('movement');
    expect(next.gameStatus).toBe('active');
    expect(next.players[0].ringsInHand).toBe(4);
    expect(next.players[1].ringsInHand).toBe(5);
    expect(next.players[2].ringsInHand).toBe(5);
    expect(next.board.stacks.get('3,3')?.controllingPlayer).toBe(1);
    expect(next.mustMoveFromStackKey).toBe('3,3');

    // Only the placed stack may move next: every move the engine offers starts at 3,3.
    const nextMoves = getValidMoves(next);
    expect(nextMoves.length).toBeGreaterThan(0);
    expect(nextMoves.every((m) => m.from?.x === 3 && m.from?.y === 3)).toBe(true);
  });
});
