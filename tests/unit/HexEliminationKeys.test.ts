import bundle from '../fixtures/contract-vectors/v2/forced_elimination.vectors.json';
import { addStack, createTestGameState } from '../utils/fixtures';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../src/shared/engine/contracts/serialization';
import {
  eliminateFromStack,
  enumerateEligibleStacks,
  hasEligibleEliminationTarget,
} from '../../src/shared/engine/aggregates/EliminationAggregate';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { positionToString } from '../../src/shared/types/game';

function fixture<T>(value: T | undefined): T {
  if (value === undefined) throw new Error('Missing hex elimination fixture');
  return value;
}

const cube = { x: -1, y: 2, z: -1 };
const axial = { x: -1, y: 2 };

describe.each(['hex8', 'hexagonal'] as const)('elimination on a saved %s board', (boardType) => {
  function pending() {
    const game = createTestGameState({
      boardType,
      currentPhase: 'line_processing',
      currentPlayer: 1,
      gameStatus: 'active',
    });
    game.pendingLineRewardElimination = true;
    addStack(game.board, { x: 1, y: 1, z: -2 }, 2, 2);
    addStack(game.board, cube, 1, 2);
    const original = fixture(game.board.stacks.get(positionToString(cube)));
    game.board.stacks.delete(positionToString(cube));
    game.board.stacks.set(positionToString(axial), original);
    return game;
  }

  it('charges the generated R123 payment before clearing the debt', () => {
    const game = pending();
    const [move] = getValidMoves(game);
    expect(move).toMatchObject({ eliminationContext: 'line', to: cube });
    const next = processTurn(game, move).nextState;
    expect(next.players[0].eliminatedRings).toBe(1);
    expect(next.totalRingsEliminated).toBe(1);
    expect(next.board.eliminatedRings[1]).toBe(1);
    expect(next.board.stacks.get('-1,2')?.rings).toEqual([1]);
    expect(next.board.stacks.has('-1,2,-1')).toBe(false);
    expect(next.pendingLineRewardElimination).toBeFalsy();
    expect(game.board.stacks.get('-1,2')?.stackHeight).toBe(2);
  });

  it.each(['territory', 'forced', 'recovery'] as const)(
    'updates the stored stack for %s',
    (context) => {
      const { board } = pending();
      board.stacks.set('-1,2', {
        ...fixture(board.stacks.get('-1,2')),
        rings: [1, 1, 2],
        stackHeight: 3,
      });
      const player = context === 'recovery' ? 2 : 1;
      const result = eliminateFromStack({ board, stackPosition: cube, player, context });
      expect(result.success).toBe(true);
      expect(result.updatedBoard.stacks.get('-1,2')?.rings).toEqual(
        context === 'recovery' ? [1, 1] : [2]
      );
      expect(result.updatedBoard.stacks.size).toBe(2);
      expect(board.stacks.get('-1,2')?.rings).toEqual([1, 1, 2]);
    }
  );

  it('resolves an axial position stored under a cube key and honors axial exclusions', () => {
    const { board } = pending();
    board.stacks.set('-1,2,-1', { ...fixture(board.stacks.get('-1,2')), position: axial });
    board.stacks.delete('-1,2');
    const excluded = new Set(['-1,2']);
    expect(enumerateEligibleStacks(board, 1, 'territory', excluded)).toEqual([]);
    expect(hasEligibleEliminationTarget(board, 1, 'territory', excluded)).toBe(false);
    const result = eliminateFromStack({ board, player: 1, context: 'line', stackPosition: axial });
    expect(result.updatedBoard.stacks.get('-1,2,-1')?.rings).toEqual([1]);
    expect(result.updatedBoard.stacks.has('-1,2')).toBe(false);
  });

  it('excludes region cells by either key and never projects a malformed cube', () => {
    const { board } = pending();
    const excluded = new Set([positionToString(cube)]);
    expect(enumerateEligibleStacks(board, 1, 'territory', excluded)).toEqual([]);
    expect(hasEligibleEliminationTarget(board, 1, 'territory', excluded)).toBe(false);
    const result = eliminateFromStack({
      board,
      player: 1,
      context: 'line',
      stackPosition: { ...cube, z: 0 },
    });
    expect(result.success).toBe(false);
    expect(board.stacks.get('-1,2')?.stackHeight).toBe(2);
  });
});

it('takes the entire cap in a blocked hex game even when the map uses an axial key', () => {
  const input = fixture(
    bundle.vectors.find((v) => v.id === 'forced_elimination.anm_guard.hexagonal')
  ).input;
  const game = deserializeGameState(input.state as unknown as SerializedGameState);
  game.board.stacks.set('0,0', fixture(game.board.stacks.get('0,0,0')));
  game.board.stacks.delete('0,0,0');
  const [move] = getValidMoves(game);
  expect(move).toMatchObject({ type: 'forced_elimination', to: { x: 0, y: 0, z: 0 } });
  const next = processTurn(game, move).nextState;
  expect(next.players[0].eliminatedRings).toBe(2);
  expect(next.currentPlayer).toBe(2);
  expect(next.board.stacks.has('0,0')).toBe(false);
  expect(next.board.stacks.has('0,0,0')).toBe(false);
});
