import { BoardManager } from '../../src/server/game/BoardManager';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { enumerateTerritoryEliminationMoves } from '../../src/shared/engine/territoryDecisionHelpers';
import { positionToString, type BoardType, type RulesOptions } from '../../src/shared/types/game';
import { addStack, createTestGameState, pos } from '../utils/fixtures';

function afterRecovery(boardType: BoardType, rulesOptions: RulesOptions = {}) {
  const region = boardType === 'square8' ? pos(0, 0) : pos(0, 0, 0);
  const move = { player: 1, timestamp: new Date(), thinkTime: 0, to: region };
  const state = createTestGameState({
    boardType,
    rulesOptions,
    currentPlayer: 1,
    currentPhase: 'territory_processing',
    moveHistory: [
      { ...move, id: 'slide', type: 'recovery_slide', moveNumber: 1 },
      {
        ...move,
        id: 'claim',
        type: 'choose_territory_option',
        moveNumber: 2,
        disconnectedRegions: [{ spaces: [region], isDisconnected: true, controllingPlayer: 1 }],
      },
    ],
  });
  state.players[0].ringsInHand = 0;
  state.board.collapsedSpaces.set(positionToString(region), 1);
  state.board.stacks.set('1,0', {
    position: pos(1, 0),
    rings: [2, 2, 1],
    controllingPlayer: 2,
    capHeight: 2,
    stackHeight: 3,
  });
  return { state, engine: new RuleEngine(new BoardManager(boardType), boardType) };
}

const boards: [BoardType, RulesOptions][] = [
  ['square8', {}],
  ['square8', { boardEdges: 'joined', leaveRing: 'either' }],
  ['hex8', { leaveRing: 'either' }],
  ['hexagonal', {}],
];

describe.each(boards)('R114 payment on %s %j', (board, rules) => {
  it('offers the buried ring without an explicit context override', () => {
    const { state, engine } = afterRecovery(board, rules);
    const choice = expect.objectContaining({
      type: 'eliminate_rings_from_stack',
      eliminationContext: 'recovery',
      to: pos(1, 0),
      eliminatedRings: [{ player: 1, count: 1 }],
    });
    expect(getValidMoves(state)).toEqual([choice]);
    expect(enumerateTerritoryEliminationMoves(state, 1)).toEqual([choice]);
    expect(engine.getValidMoves(state)).toEqual([choice]);
  });

  it('accepts only the actual debt even though the opponent controls the stack', () => {
    const { state, engine } = afterRecovery(board, rules);
    const [payment] = getValidMoves(state);
    expect(engine.validateMove(payment, state)).toBe(true);
    expect(
      engine.validateMove({ ...payment, eliminatedRings: [{ player: 1, count: 2 }] }, state)
    ).toBe(false);
    expect(engine.validateMove({ ...payment, eliminationContext: 'territory' }, state)).toBe(false);
    expect(engine.validateMove({ ...payment, player: 2 }, state)).toBe(false);
    expect(
      engine.validateMove(payment, { ...state, moveHistory: state.moveHistory.slice(0, 1) })
    ).toBe(false);
    addStack(state.board, pos(1, 0), 2, 3);
    expect(engine.validateMove(payment, state)).toBe(false);
  });
});

it('excludes a region stored in cube coordinates even when the stack key is axial', () => {
  const { state } = afterRecovery('hex8');
  expect(
    enumerateTerritoryEliminationMoves(state, 1, {
      eliminationContext: 'recovery',
      processedRegion: { spaces: [pos(1, 0, -1)], isDisconnected: true, controllingPlayer: 1 },
    })
  ).toEqual([]);
});

it('validates a normal cap when the stack records a cube position under its axial key', () => {
  const { state, engine } = afterRecovery('hex8');
  state.moveHistory.shift();
  state.board.stacks.set('1,0', {
    position: pos(1, 0, -1),
    rings: [1, 1, 2],
    controllingPlayer: 1,
    capHeight: 2,
    stackHeight: 3,
  });
  const [payment] = getValidMoves(state);
  expect(payment).toMatchObject({
    eliminationContext: 'territory',
    eliminatedRings: [{ player: 1, count: 2 }],
  });
  expect(engine.validateMove(payment, state)).toBe(true);
  expect(
    engine.validateMove({ ...payment, eliminatedRings: [{ player: 1, count: 1 }] }, state)
  ).toBe(false);
  expect(enumerateTerritoryEliminationMoves(state, 1)[0].id).toBe('eliminate-1,0');
});
