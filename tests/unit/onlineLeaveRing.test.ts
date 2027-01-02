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
import { GameEngine } from '../../src/server/game/GameEngine';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { rulesForNewGame, type RulesChoice } from '../../src/shared/engine/standardRules';
import type { GameState, Move, Position } from '../../src/shared/types/game';
import { addStack, createTestGameState, createTestPlayer } from '../utils/fixtures';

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

describe.each(['skilled', 'expert'] as const)('the second jump of a turn, %s rules', (level) => {
  /** The server's game after the first jump, and what it then sends to the page. */
  async function afterFirstJump() {
    const players = [1, 2].map((n) => createTestPlayer(n));
    const clock = { type: 'rapid' as const, initialTime: 600, increment: 0 };
    const engine = new GameEngine('second-jump', 'square8', players, clock, false);
    const state = createTestGameState({
      currentPhase: 'movement',
      currentPlayer: 1,
      players,
      rulesOptions: rulesForNewGame('square8', 2, { level }),
    });
    addStack(state.board, FROM, 1, 2);
    state.board.stacks.get('1,1')!.rings = [1, 2];
    state.board.stacks.get('1,1')!.capHeight = 1;
    addStack(state.board, { x: 1, y: 2 }, 2, 1);
    addStack(state.board, { x: 1, y: 5 }, 2, 1);
    (engine as unknown as { gameState: GameState }).gameState = state;
    const jump = { type: 'overtaking_capture', player: 1, from: FROM, to: { x: 1, y: 3 } } as const;
    const answer = await engine.makeMove({ ...jump, captureTarget: { x: 1, y: 2 }, thinkTime: 0 });
    expect(answer.error).toBeUndefined();
    expect(engine.getGameState().currentPhase).toBe('chain_capture');
    return { engine, gameState: engine.getGameState(), validMoves: engine.getValidMoves(1) };
  }

  it('has the same choices on the server as in the shared rules', async () => {
    const { gameState, validMoves } = await afterFirstJump();
    const choices = (moves: readonly Move[]) =>
      moves
        .map((m) => JSON.stringify([m.type, m.from, m.captureTarget, m.to, m.leaves ?? null]))
        .sort();
    expect(choices(validMoves)).toEqual(choices(getValidMoves(gameState)));
    expect(new Set(validMoves.map((m) => m.leaves))).toEqual(new Set([undefined, 'top', 'bottom']));
    expect(new Set(validMoves.map((m) => m.id)).size).toBe(validMoves.length);
  });

  it.each([
    [0, undefined],
    [1, 'top'],
    [2, 'bottom'],
  ])('plays what the board shows after %i presses', async (presses, leaves) => {
    const { engine, gameState, validMoves } = await afterFirstJump();
    const at = { x: 1, y: 3 };
    const landing = { x: 1, y: 6 };
    const { press, submitMove, shown } = setUp([1, 2], undefined, {
      gameState,
      validMoves,
      selected: at,
      validTargets: [landing],
    });
    for (let n = 0; n < presses; n++) press(at);
    expect(shown()?.leaves).toBe(leaves);
    press(landing);
    const sent = submitMove.mock.calls[0][0];
    expect(sent).toMatchObject({ type: 'continue_capture_segment', from: at, to: landing });
    expect(sent.leaves).toBe(leaves);
    const answer = await engine.makeMove({ ...sent, player: 1, thinkTime: 0 });
    expect(answer.error).toBeUndefined();
    const { stacks, markers } = engine.getGameState().board;
    const ring = { top: 1, bottom: 2 }[leaves as 'top' | 'bottom'];
    expect(stacks.get('1,3')?.rings).toEqual(ring && [ring]);
    expect(markers.has('1,3')).toBe(!leaves);
  });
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
