import {
  applyEliminateRingsFromStackDecision,
  applyTerritoryDecision,
  enumerateTerritoryEliminationMoves,
  matchesTerritoryDecision,
  mutateEliminateStack,
  validateEliminateStack,
} from '../../src/shared/engine/aggregates/TerritoryAggregate';
import { mutateEliminateStack as mutateAction } from '../../src/shared/engine/mutators/TerritoryMutator';
import { validateEliminateStack as validateAction } from '../../src/shared/engine/validators/TerritoryValidator';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { gameActionToMove } from '../../src/shared/engine/moveActionAdapter';
import type { EliminateStackAction } from '../../src/shared/engine/types';
import {
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type RulesOptions,
} from '../../src/shared/types/game';
import { createTestPlayer, pos } from '../utils/fixtures';

// The claimed region is gone. A different stack must pay for its collapse (R114).
function payment(boardType: BoardType, rules: RulesOptions = {}) {
  const state = createInitialGameState(
    'payment',
    boardType,
    [createTestPlayer(1), createTestPlayer(2)],
    { type: 'rapid', initialTime: 600, increment: 0 },
    false,
    8,
    rules
  );
  state.gameStatus = 'active';
  state.currentPhase = 'territory_processing';
  state.players[0].ringsInHand = 0;
  const cell = pos(1, 0);
  const target = boardType === 'square8' ? cell : pos(1, 0, -1);
  const region = boardType === 'square8' ? pos(0, 0) : pos(0, 0, 0);
  state.board.stacks.set('1,0', {
    position: cell,
    rings: [2, 2, 1, 2, 1],
    controllingPlayer: 2,
    stackHeight: 5,
    capHeight: 2,
  });
  state.board.collapsedSpaces.set(positionToString(region), 1);
  const move = { player: 1, timestamp: new Date(), thinkTime: 0, to: region };
  state.moveHistory = [
    { ...move, id: 'slide', type: 'recovery_slide', moveNumber: 1 },
    {
      ...move,
      id: 'claim',
      type: 'choose_territory_option',
      moveNumber: 2,
      disconnectedRegions: [{ spaces: [region], isDisconnected: true, controllingPlayer: 1 }],
    },
  ];
  const action: EliminateStackAction = {
    type: 'ELIMINATE_STACK',
    playerId: 1,
    stackPosition: target,
    eliminationContext: 'recovery',
  };
  return { state, action, target };
}

function expectPayment(
  next: Pick<GameState, 'board' | 'totalRingsEliminated'> & {
    players: readonly { eliminatedRings: number }[];
  }
) {
  expect(next.board.stacks.size).toBe(1);
  expect(next.board.stacks.get('1,0')).toMatchObject({
    rings: [2, 2, 1, 2],
    controllingPlayer: 2,
    stackHeight: 4,
    capHeight: 2,
  });
  expect(next.players.map((p) => p.eliminatedRings)).toEqual([1, 0]);
  expect(next.board.eliminatedRings[1]).toBe(1);
  expect(next.totalRingsEliminated).toBe(1);
}

describe.each([
  ['square8', {}],
  ['square8', { boardEdges: 'joined' }],
  ['square8', { leaveRing: 'either' }],
  ['hex8', { leaveRing: 'either' }],
  ['hexagonal', {}],
] as const)('R113–R114 territory payment on %s %j', (board, rules) => {
  it('extracts only the bottommost buried ring and credits its owner in both action APIs', () => {
    const { state, action } = payment(board, rules);
    const [option] = enumerateTerritoryEliminationMoves(state, 1);
    expect(option).toMatchObject({
      eliminationContext: 'recovery',
      eliminatedRings: [{ player: 1, count: 1 }],
    });
    expectPayment(applyEliminateRingsFromStackDecision(state, option).nextState);
    expectPayment(mutateAction(state, action));
    expectPayment(mutateEliminateStack(state, action));
    expect(state.board.stacks.get('1,0')?.rings).toEqual([2, 2, 1, 2, 1]);
    expect(state.totalRingsEliminated).toBe(0);
  });

  it('accepts the recorded recovery cost and carries it through a territory decision', () => {
    const { state, action, target } = payment(board, rules);
    expect(validateEliminateStack(state, action).valid).toBe(true);
    expect(validateAction(state, action).valid).toBe(true);
    const result = applyTerritoryDecision(state, {
      type: 'eliminate_from_stack',
      player: 1,
      stackPosition: target,
    });
    if (!result.success) throw new Error(result.reason);
    expectPayment(result.newState);
  });
});

describe('territory payment identity', () => {
  it('retains the cap and price when a cube action names an axial stack', () => {
    const { state, action, target } = payment('hex8');
    const receipt: Move = {
      ...gameActionToMove(action, state),
      id: 'cost',
      timestamp: new Date(),
      moveNumber: 3,
    };
    expect(receipt).toMatchObject({
      eliminatedRings: [{ player: 1, count: 1 }],
      eliminationFromStack: { position: target, capHeight: 2, totalHeight: 5 },
    });
    const options = enumerateTerritoryEliminationMoves(state, 1);
    expect(matchesTerritoryDecision(state, receipt, options)).toBe(true);
    expect(validateMoveWithFSM(state, receipt).valid).toBe(true);
    expectPayment(processTurn(state, receipt).nextState);
    const wrongPrice = { ...receipt, eliminatedRings: [{ player: 1, count: 2 }] };
    expect(validateMoveWithFSM(state, wrongPrice).valid).toBe(false);
    expect(() => processTurn(state, wrongPrice)).toThrow(/territory/i);
    expect(matchesTerritoryDecision(state, { ...receipt, to: pos(1, 0, 3) }, options)).toBe(false);
    expect(
      gameActionToMove({ type: 'PLACE_RING', playerId: 1, position: target, count: 1 }, state)
        .placedOnStack
    ).toBe(true);
  });

  it('rejects payment inside the region, without a buried ring or across the turn boundary', () => {
    const { state, action } = payment('hex8');
    for (const validate of [validateAction, validateEliminateStack]) {
      const claim = state.moveHistory[1];
      const inside = {
        ...claim,
        disconnectedRegions: [{ spaces: [pos(1, 0)], isDisconnected: true, controllingPlayer: 1 }],
      };
      expect(
        validate({ ...state, moveHistory: [state.moveHistory[0], inside] }, action).valid
      ).toBe(false);
      expect(validate({ ...state, moveHistory: [state.moveHistory[0]] }, action).valid).toBe(false);
      const opening: Move = { ...claim, type: 'no_placement_action' };
      expect(
        validate({ ...state, moveHistory: [state.moveHistory[0], opening, claim] }, action).valid
      ).toBe(false);
      expect(validate(state, { ...action, eliminationContext: 'territory' }).valid).toBe(false);
    }
    const stack = state.board.stacks.get('1,0');
    if (!stack) throw new Error('Expected an outside stack');
    stack.rings = [2, 2, 2, 2, 2];
    stack.capHeight = 5;
    expect(validateAction(state, action).valid).toBe(false);
    expect(mutateEliminateStack(state, action)).toBe(state);
  });

  it('keeps ordinary cap costs and a line payment distinct on axial saves', () => {
    const { state, action } = payment('hex8');
    state.currentPlayer = 2;
    state.moveHistory = [];
    const cap = { ...action, playerId: 2, eliminationContext: 'territory' as const };
    expect(validateEliminateStack(state, cap).valid).toBe(true);
    expect(mutateEliminateStack(state, cap).board.stacks.get('1,0')?.rings).toEqual([1, 2, 1]);
    expect(
      mutateEliminateStack(state, { ...cap, eliminationContext: 'line' }).board.stacks.get('1,0')
        ?.rings
    ).toEqual([2, 1, 2, 1]);
    expect(validateEliminateStack(state, { ...cap, eliminationContext: 'recovery' }).valid).toBe(
      false
    );
  });
});
