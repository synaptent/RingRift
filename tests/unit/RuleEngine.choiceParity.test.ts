import { BoardManager } from '../../src/server/game/BoardManager';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import {
  positionToString,
  type BoardType,
  type Move,
  type RulesOptions,
} from '../../src/shared/types/game';
import { addCornerClaim } from '../helpers/territoryChoices';
import { addCollapsedSpace, addStack, createTestPlayer, pos } from '../utils/fixtures';

function setup(boardType: BoardType, rules: RulesOptions = {}) {
  const state = createInitialGameState(
    'movement',
    boardType,
    [createTestPlayer(1), createTestPlayer(2)],
    { type: 'rapid', initialTime: 600, increment: 0 },
    false,
    8,
    rules
  );
  state.gameStatus = 'active';
  state.currentPhase = 'movement';
  const origin = boardType === 'hex8' ? pos(0, 0, 0) : pos(0, 0);
  state.board.stacks.set(positionToString(origin), {
    position: origin,
    rings: [1, 2],
    stackHeight: 2,
    capHeight: 1,
    controllingPlayer: 1,
  });
  for (const player of state.players) player.ringsInHand--;
  const engine = new RuleEngine(new BoardManager(boardType), boardType);
  function choices() {
    const moves = engine.getValidMoves(state);
    expect(moves.map(moveMatchKey).sort()).toEqual(getValidMoves(state).map(moveMatchKey).sort());
    return moves;
  }
  return { state, origin, engine, choices };
}

describe('RuleEngine choices', () => {
  it('recognizes a saved axial stack when offering cube placements', () => {
    const { state, choices } = setup('hex8');
    state.currentPhase = 'ring_placement';
    addStack(state.board, pos(1, 0), 2);
    const atStack = choices().filter(
      (m) => m.type === 'place_ring' && m.to.x === 1 && m.to.y === 0
    );
    expect(atStack).toEqual([expect.objectContaining({ placedOnStack: true, placementCount: 1 })]);
  });

  it('offers a territory skip only before a claim, never instead of payment (R144–R145)', () => {
    const { state, engine, choices } = setup('square8');
    state.currentPhase = 'territory_processing';
    const claim = addCornerClaim(state);
    const before = choices();
    expect(before.map((m) => m.type)).toContain('choose_territory_option');
    const skip = before.find((m) => m.type === 'skip_territory_processing');
    if (!skip) throw new Error('Missing voluntary territory skip');
    expect(engine.validateMove(skip, state)).toBe(true);
    state.moveHistory.push(claim);
    const payments = choices();
    expect(payments.map((m) => m.type)).toEqual(['eliminate_rings_from_stack']);
    expect(engine.validateMove(skip, state)).toBe(false);
  });

  it('retains the explicit forced elimination and its cap details', () => {
    const { state, origin, choices } = setup('square8');
    state.currentPhase = 'forced_elimination';
    state.players[0].ringsInHand = 0;
    for (const cell of [pos(0, 1), pos(1, 0), pos(1, 1)]) addCollapsedSpace(state.board, cell, 2);
    expect(choices()).toMatchObject([
      {
        type: 'forced_elimination',
        to: origin,
        eliminatedRings: [{ player: 1, count: 1 }],
        eliminationFromStack: { position: origin, capHeight: 1, totalHeight: 2 },
      },
    ]);
  });

  it('distinguishes both ways to the same cell and accepts only the open route', () => {
    const { state, engine, choices } = setup('square8', { boardEdges: 'joined' });
    const across = (m: Move) => m.to.x === 4 && m.to.y === 0;
    const routes = choices().filter(across);
    expect(routes.map((m) => m.direction?.x).sort()).toEqual([-1, 1]);
    addCollapsedSpace(state.board, pos(1, 0), 2);
    expect(choices().filter(across)).toHaveLength(1);
    for (const route of routes) {
      expect(engine.validateMove(route, state)).toBe(route.direction?.x === -1);
    }
  });

  it('validates a jump across the join without allowing the reverse path', () => {
    const { state, engine, choices } = setup('square8', { boardEdges: 'joined' });
    addStack(state.board, pos(7, 0), 2);
    const jump = getValidMoves(state).find(
      (m) => m.type === 'overtaking_capture' && m.to.x === 6 && m.to.y === 0
    );
    if (!jump) throw new Error('Missing jump over the join');
    expect(jump).toMatchObject({ direction: pos(-1, 0), captureTarget: pos(7, 0) });
    expect(engine.validateMove(jump, state)).toBe(true);
    expect(engine.validateMove({ ...jump, direction: pos(1, 0) }, state)).toBe(false);
    expect(engine.validateMove({ ...jump, leaves: 'top' }, state)).toBe(false);
    choices();
  });

  it.each(['square8', 'hex8'] as const)(
    'offers marker, top and bottom for steps and jumps on %s',
    (boardType) => {
      const { state, engine, choices } = setup(boardType, { leaveRing: 'either' });
      addStack(state.board, boardType === 'hex8' ? pos(1, 0, -1) : pos(1, 0), 2);
      const moves = choices();
      for (const type of ['move_stack', 'overtaking_capture']) {
        const options = moves.filter((m) => m.type === type);
        expect(new Set(options.map((m) => m.leaves))).toEqual(
          new Set([undefined, 'top', 'bottom'])
        );
        for (const option of options) expect(engine.validateMove(option, state)).toBe(true);
      }
    }
  );

  it('respects a placed stack and an axial blocker on a saved hex board', () => {
    const { state, engine, choices } = setup('hex8');
    state.mustMoveFromStackKey = '0,0';
    addStack(state.board, pos(1, 0), 2);
    addStack(state.board, pos(-3, 0, 3), 1);
    const moves = choices();
    const across = moves.filter((m) => m.to.x === 2 && m.to.y === 0);
    expect(across.map((m) => m.type)).toEqual(['overtaking_capture']);
    expect(engine.validateMove(across[0], state)).toBe(true);
    for (const move of moves) expect(move.from).toEqual(pos(0, 0, 0));
  });

  it('only offers the last moved stack and skip after ordinary movement (R093)', () => {
    const { state, origin, engine, choices } = setup('square8');
    addStack(state.board, pos(1, 0), 2);
    addStack(state.board, pos(0, 4), 1);
    addStack(state.board, pos(1, 4), 2);
    const other = getValidMoves(state).find(
      (m) => m.type === 'overtaking_capture' && m.from?.y === 4
    );
    if (!other) throw new Error('Expected a legal jump from the second stack before moving');
    state.currentPhase = 'capture';
    state.moveHistory.push({
      id: 'step',
      type: 'move_stack',
      player: 1,
      from: pos(0, 2),
      to: origin,
      moveNumber: 1,
      timestamp: new Date(),
      thinkTime: 0,
    });
    const moves = choices();
    expect(moves.map((m) => m.type)).toContain('skip_capture');
    const jumps = moves.filter((m) => m.type === 'overtaking_capture');
    expect(jumps.length).toBeGreaterThan(0);
    for (const jump of jumps) {
      expect(jump.from).toEqual(origin);
      expect(engine.validateMove(jump, state)).toBe(true);
      expect(engine.validateMove({ ...jump, leaves: 'bottom' }, state)).toBe(false);
    }
    expect(engine.validateMove(other, state)).toBe(false);
  });

  it('resumes a chain at the previous landing with no skip and both ring choices (R103)', () => {
    const { state, origin, engine, choices } = setup('square8', { leaveRing: 'either' });
    addStack(state.board, pos(1, 0), 2);
    state.currentPhase = 'chain_capture';
    state.moveHistory.push({
      id: 'previous',
      type: 'overtaking_capture',
      player: 1,
      from: pos(0, 2),
      captureTarget: pos(0, 1),
      to: origin,
      moveNumber: 1,
      timestamp: new Date(),
      thinkTime: 0,
    });
    const moves = choices();
    expect(new Set(moves.map((m) => m.leaves))).toEqual(new Set([undefined, 'top', 'bottom']));
    for (const move of moves) {
      expect(move.type).toBe('continue_capture_segment');
      expect(move.from).toEqual(origin);
      expect(engine.validateMove(move, state)).toBe(true);
    }
  });
});
