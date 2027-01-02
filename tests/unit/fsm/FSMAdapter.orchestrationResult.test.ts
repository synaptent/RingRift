/**
 * What computeFSMOrchestration reports after a move: the next phase, the next
 * player, and the decision that waits. These positions pin the corrections
 * that the pure state machine can't make, because it doesn't see the board.
 */
import { computeFSMOrchestration } from '../../../src/shared/engine/fsm/FSMAdapter';
import type {
  BoardType,
  GamePhase,
  GameState,
  Move,
  Position,
} from '../../../src/shared/types/game';
import {
  addMarker,
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
} from '../../utils/fixtures';

type Stack = [at: Position, player: number, height: number];

function position(
  currentPhase: GamePhase,
  stacks: Stack[] = [],
  { boardType = 'square8' as BoardType, players = 2 } = {}
): GameState {
  const board = createTestBoard(boardType);
  for (const [at, player, height] of stacks) addStack(board, at, player, height);
  return createTestGameState({
    boardType,
    board,
    currentPhase,
    currentPlayer: 1,
    players: Array.from({ length: players }, (_, i) => createTestPlayer(i + 1)),
  });
}

function move(type: Move['type'], fields: Partial<Move> = {}): Move {
  return {
    id: 'move',
    type,
    player: 1,
    to: pos(3, 3),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
    ...fields,
  };
}

const EMPTY_SURFACE = {
  pendingLines: [],
  pendingRegions: [],
  chainContinuations: [],
  forcedEliminationCount: 0,
};

describe('computeFSMOrchestration after a movement', () => {
  const step = move('move_stack', { from: pos(3, 0), to: pos(3, 3) });

  it('offers a capture when the landing stack can make one', () => {
    const after = position('movement', [
      [pos(3, 3), 1, 2],
      [pos(3, 5), 2, 1],
    ]);
    const result = computeFSMOrchestration(after, step);

    expect(result).toMatchObject({ success: true, nextPhase: 'capture', nextPlayer: 1 });
    expect(result).not.toHaveProperty('pendingDecisionType');
    expect(result).not.toHaveProperty('decisionSurface');
  });

  it('goes on to the lines when only another stack can capture', () => {
    const after = position('movement', [
      [pos(3, 3), 1, 2],
      [pos(0, 0), 1, 2],
      [pos(0, 2), 2, 1],
    ]);

    expect(computeFSMOrchestration(after, step)).toMatchObject({
      nextPhase: 'line_processing',
      nextPlayer: 1,
      pendingDecisionType: 'no_line_action_required',
      decisionSurface: EMPTY_SURFACE,
    });
  });

  it('looks for captures on the board after the move', () => {
    const before = position('movement', [
      [pos(3, 0), 1, 2],
      [pos(3, 5), 2, 1],
    ]);
    const after = position('movement', [
      [pos(3, 3), 1, 2],
      [pos(3, 5), 2, 1],
    ]);

    expect(computeFSMOrchestration(before, step).nextPhase).toBe('line_processing');
    expect(
      computeFSMOrchestration(before, step, { postMoveStateForChainCheck: after }).nextPhase
    ).toBe('capture');
  });

  it.each<[string, Position]>([
    ['with z', pos(0, 0, 0)],
    ['without z', pos(0, 0)],
  ])('finds the capture on a hexagonal board from a landing %s', (_, to) => {
    const after = position(
      'movement',
      [
        [pos(0, 0, 0), 1, 2],
        [pos(1, 0, -1), 2, 1],
      ],
      { boardType: 'hex8' }
    );
    const hexStep = move('move_stack', { from: pos(-2, 0, 2), to });

    expect(computeFSMOrchestration(after, hexStep).nextPhase).toBe('capture');
  });
});

describe('computeFSMOrchestration after a capture', () => {
  const capture = move('overtaking_capture', {
    from: pos(3, 0),
    captureTarget: pos(3, 1),
    to: pos(3, 3),
  });
  const canGoOn: Stack[] = [
    [pos(3, 3), 1, 2],
    [pos(3, 5), 2, 1],
  ];

  it.each<[Move['type'], GamePhase]>([
    ['overtaking_capture', 'capture'],
    ['continue_capture_segment', 'chain_capture'],
  ])('keeps the chain going after %s while a continuation exists', (type, phase) => {
    const result = computeFSMOrchestration(position(phase, canGoOn), { ...capture, type });

    expect(result).toMatchObject({
      nextPhase: 'chain_capture',
      nextPlayer: 1,
      pendingDecisionType: 'chain_capture',
    });
    // One entry per landing space beyond the target: (3,6) and (3,7).
    expect(result.decisionSurface).toEqual({
      ...EMPTY_SURFACE,
      chainContinuations: [{ target: pos(3, 5) }, { target: pos(3, 5) }],
    });
  });

  it('counts targets that the chain has already visited', () => {
    const revisiting = { ...capture, captureChain: [pos(3, 5)] };

    expect(computeFSMOrchestration(position('capture', canGoOn), revisiting).nextPhase).toBe(
      'chain_capture'
    );
  });

  it.each<[Move['type'], GamePhase]>([
    ['overtaking_capture', 'capture'],
    ['continue_capture_segment', 'chain_capture'],
  ])('ends the chain after %s when nothing is left to capture', (type, phase) => {
    const after = position(phase, [[pos(3, 3), 1, 2]]);

    expect(computeFSMOrchestration(after, { ...capture, type })).toMatchObject({
      nextPhase: 'line_processing',
      nextPlayer: 1,
      pendingDecisionType: 'no_line_action_required',
      decisionSurface: EMPTY_SURFACE,
    });
  });
});

describe('computeFSMOrchestration in the line phase', () => {
  const ROW = [pos(0, 0), pos(1, 0), pos(2, 0), pos(3, 0)];
  const OTHER_ROW = [pos(0, 5), pos(1, 5), pos(2, 5), pos(3, 5)];

  function withLines(...lines: Position[][]): GameState {
    const state = position('line_processing', [[pos(7, 7), 1, 2]]);
    for (const at of lines.flat()) addMarker(state.board, at, 1);
    return state;
  }
  const claim = move('process_line', {
    to: pos(0, 0),
    formedLines: [{ positions: ROW, player: 1, length: 4, direction: pos(1, 0) }],
  });

  it('asks for the payment before it offers another line', () => {
    const result = computeFSMOrchestration(withLines(ROW, OTHER_ROW), {
      ...claim,
      type: 'choose_line_option',
      collapsedMarkers: ROW,
    });

    expect(result).toMatchObject({
      nextPhase: 'line_processing',
      nextPlayer: 1,
      pendingDecisionType: 'line_elimination_required',
    });
    expect(result.decisionSurface).toEqual({ ...EMPTY_SURFACE, pendingLineElimination: true });
  });

  it('offers the lines that are left', () => {
    const result = computeFSMOrchestration(withLines(ROW, OTHER_ROW), claim);

    expect(result.pendingDecisionType).toBe('line_order_required');
    expect(result.decisionSurface?.pendingLines).toHaveLength(2);
  });

  it('asks for a record that there is no territory to claim', () => {
    expect(computeFSMOrchestration(withLines(), move('no_line_action'))).toMatchObject({
      nextPhase: 'territory_processing',
      nextPlayer: 1,
      pendingDecisionType: 'no_territory_action_required',
      decisionSurface: EMPTY_SURFACE,
    });
  });
});

describe('computeFSMOrchestration at the end of a turn', () => {
  it('gives the turn to the next player, who starts with ring placement', () => {
    const result = computeFSMOrchestration(
      position('territory_processing'),
      move('no_territory_action')
    );

    expect(result).toMatchObject({ nextPhase: 'ring_placement', nextPlayer: 2 });
    expect(result).not.toHaveProperty('pendingDecisionType');
  });

  it('skips a player who has no rings left anywhere', () => {
    const state = position('territory_processing', [[pos(0, 0), 1, 1]], { players: 3 });
    state.players[1].ringsInHand = 0;

    expect(computeFSMOrchestration(state, move('no_territory_action')).nextPlayer).toBe(3);
  });

  it('does not skip a player whose last ring is buried in another stack', () => {
    const state = position('territory_processing', [[pos(0, 0), 1, 2]], { players: 3 });
    state.players[1].ringsInHand = 0;
    const stack = state.board.stacks.get('0,0');
    if (stack) stack.rings = [1, 2];

    expect(computeFSMOrchestration(state, move('no_territory_action')).nextPlayer).toBe(2);
  });
});

describe('computeFSMOrchestration without a transition', () => {
  it('leaves the phase alone for a move that the state machine does not know', () => {
    const result = computeFSMOrchestration(position('ring_placement'), move('swap_sides'));

    expect(result).toMatchObject({
      success: true,
      nextPhase: 'ring_placement',
      nextPlayer: 1,
      actions: [],
      debug: { inputPhase: 'ring_placement', inputPlayer: 1, event: null },
    });
  });
});
