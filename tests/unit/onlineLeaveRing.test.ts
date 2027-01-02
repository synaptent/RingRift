/**
 * Choosing in an online game which ring a stack leaves behind.
 *
 * @jest-environment jsdom
 */
import { act, renderHook } from '@testing-library/react';
import {
  useBackendBoardHandlers,
  type UseBackendBoardHandlersDeps,
} from '../../src/client/hooks/useBackendBoardHandlers';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { rulesForNewGame, type RulesChoice } from '../../src/shared/engine/standardRules';
import type { GameState, Position } from '../../src/shared/types/game';
import { addStack, createTestGameState } from '../utils/fixtures';

jest.mock('react-hot-toast', () => ({
  toast: Object.assign(jest.fn(), { success: jest.fn(), error: jest.fn() }),
}));

const FROM = { x: 1, y: 1 };
const TO = { x: 1, y: 4 };

function setUp(
  rings: number[],
  choice: RulesChoice = { level: 'expert' },
  over: Partial<UseBackendBoardHandlersDeps> = {}
) {
  const state: GameState = createTestGameState({
    currentPhase: 'movement',
    currentPlayer: 1,
    rulesOptions: rulesForNewGame('square8', 2, choice),
  });
  addStack(state.board, FROM, rings[0], rings.length);
  state.board.stacks.get('1,1')!.rings = rings;
  state.board.stacks.get('1,1')!.capHeight = rings.findIndex((ring) => ring !== rings[0]);
  if (rings.every((ring) => ring === rings[0]))
    state.board.stacks.get('1,1')!.capHeight = rings.length;
  const submitMove = jest.fn();
  const deps: UseBackendBoardHandlersDeps = {
    gameState: state,
    validMoves: getValidMoves(state),
    selected: FROM,
    validTargets: [TO],
    mustMoveFrom: undefined,
    setSelected: jest.fn(),
    setValidTargets: jest.fn(),
    submitMove,
    submitMoveById: jest.fn(),
    isPlayer: true,
    isConnectionActive: true,
    isMyTurn: true,
    triggerInvalidMove: jest.fn(),
    ...over,
  };
  const { result } = renderHook(() => useBackendBoardHandlers(deps));
  const press = (at: Position) => act(() => result.current.handleCellClick(at, state.board));
  return { press, submitMove, shown: () => result.current.ringToLeave.shown };
}

it.each([
  [0, undefined],
  [1, 'top'],
  [2, 'bottom'],
  [3, undefined],
])('after %i presses on the chosen stack it leaves %s', (presses, leaves) => {
  const { press, submitMove, shown } = setUp([1, 2]);
  for (let n = 0; n < presses; n++) press(FROM);
  expect(shown()?.leaves).toBe(leaves);
  press(TO);
  expect(submitMove).toHaveBeenCalledTimes(1);
  const sent = submitMove.mock.calls[0][0];
  expect(sent).toMatchObject({ type: 'move_stack', from: FROM, to: TO });
  expect(sent.leaves).toBe(leaves);
});

it('offers one ring when both ends have the same colour', () => {
  const { press, shown } = setUp([1, 1]);
  press(FROM);
  expect(shown()?.leaves).toBe('top');
  press(FROM);
  expect(shown()?.leaves).toBeUndefined();
});

it.each([
  ['a single ring', [1], undefined],
  ['the simple rules', [1, 2], { level: 'simple' as const }],
])('offers nothing with %s', (_name, rings, choice) => {
  const { press, submitMove, shown } = setUp(rings, choice);
  expect(shown()).toBeUndefined();
  press(TO);
  expect(submitMove.mock.calls[0][0]).not.toHaveProperty('leaves');
});

it('offers nothing to a spectator', () => {
  const { press, submitMove } = setUp([1, 2], undefined, { isPlayer: false });
  press(FROM);
  press(TO);
  expect(submitMove).not.toHaveBeenCalled();
});
