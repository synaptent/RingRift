/** @jest-environment jsdom */
import { createElement } from 'react';
import { BoardView } from '../../src/client/components/BoardView';
import { act, render, renderHook } from '@testing-library/react';
import { useBackendBoardHandlers } from '../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../src/client/hooks/useBackendBoardSelection';
import type { GameState, Move, Position } from '../../src/shared/types/game';
import { addStack, createTestGameState } from '../utils/fixtures';

const stack = { x: 2, y: 2 };
const empty = { x: 3, y: 2 };
const place: Move = {
  id: 'stack',
  player: 1,
  type: 'place_ring',
  to: stack,
  placementCount: 1,
  placedOnStack: true,
  moveNumber: 1,
  timestamp: new Date(0),
  thinkTime: 0,
};
const options: Move[] = [
  place,
  { ...place, id: 'empty', to: empty, placedOnStack: false },
  { ...place, id: 'skip', type: 'skip_placement' },
];

function selectStack(initialMoves = options) {
  const game = createTestGameState({ currentPlayer: 1 });
  addStack(game.board, stack, 1);
  const submitMove = jest.fn();
  const view = renderHook(
    ({ gameState, validMoves }: { gameState: GameState; validMoves: Move[] }) => {
      const selection = useBackendBoardSelection(gameState, validMoves);
      const { handleCellClick, pendingRingPlacement, clearPendingRingPlacement } =
        useBackendBoardHandlers({
          ...selection,
          gameState,
          validMoves,
          submitMove,
          submitMoveById: jest.fn(),
          isPlayer: true,
          isConnectionActive: true,
          isMyTurn: true,
          triggerInvalidMove: jest.fn(),
        });
      return {
        ...selection,
        clearPendingRingPlacement,
        pendingRingPlacement,
        click: (pos: Position) => handleCellClick(pos, gameState.board),
      };
    },
    { initialProps: { gameState: game, validMoves: initialMoves } }
  );
  const press = (pos: Position) => act(() => view.result.current.click(pos));
  press(stack);
  expect(submitMove).not.toHaveBeenCalled();
  expect(view.result.current.selected).toEqual(stack);
  const receive = (patch: Partial<GameState>, validMoves = options) =>
    view.rerender({ gameState: { ...game, ...patch }, validMoves });
  return { game, result: view.result, press, submitMove, receive };
}

it('treats a press on the same stack as a first press after a missed round', () => {
  const { receive, press, submitMove, result } = selectStack();
  // Only the sequence change is relevant. The original stack is still playable.
  receive({
    moveHistory: [
      options[1],
      { ...options[1], id: 'opponent', player: 2, moveNumber: 2, to: { x: 4, y: 6 } },
    ],
  });
  press(stack);
  expect(submitMove).not.toHaveBeenCalled();
  expect(result.current.selected).toEqual(stack);
  press(stack);
  expect(submitMove).toHaveBeenCalledTimes(1);
  expect(submitMove).toHaveBeenCalledWith(
    expect.objectContaining({ type: 'place_ring', to: stack })
  );
});

it('uses the only available placement count in a new room instead of skipping', () => {
  const { receive, press, submitMove } = selectStack();
  receive({ id: 'rematch' });
  press(empty);
  expect(submitMove).toHaveBeenCalledTimes(1);
  expect(submitMove).toHaveBeenCalledWith(
    expect.objectContaining({ type: 'place_ring', to: empty })
  );
});

it('previews an empty cell instead of skipping placement for a stack selected in another game', () => {
  const { receive, press, submitMove, result } = selectStack();
  receive({ id: 'rematch' }, [
    ...options,
    { ...place, id: 'pair', to: empty, placedOnStack: false, placementCount: 2 },
  ]);
  press(empty);
  expect(submitMove).not.toHaveBeenCalled();
  expect(result.current.pendingRingPlacement).toMatchObject({ position: empty });
});

it('keeps a deliberate two-click shortcut over a refresh of the same decision', () => {
  const { receive, press, submitMove } = selectStack();
  receive(
    { moveHistory: [] },
    options.map((move) => ({ ...move }))
  );
  press(empty);
  expect(submitMove).toHaveBeenCalledTimes(1);
  expect(submitMove).toHaveBeenCalledWith(
    expect.objectContaining({ type: 'skip_placement' }),
    expect.any(Function)
  );
});

it('clears old movement targets and allows a new forced selection', () => {
  const { receive, result } = selectStack();
  const move: Move = { ...place, type: 'move_stack', from: stack, to: empty };
  const other = { x: 5, y: 5 };
  const second = { ...move, id: 'other', from: other };
  receive({ currentPhase: 'movement' }, [move, second]);
  expect(result.current.selected).toBeUndefined();
  expect(result.current.validTargets).toEqual([]);
  receive({ currentPhase: 'movement', mustMoveFromStackKey: '5,5' }, [second]);
  expect(result.current.selected).toEqual(other);
  expect(result.current.validTargets).toEqual([empty]);
});

it.each([{ currentPlayer: 2 }, { gameStatus: 'completed' as const }])(
  'drops a selection across %j even if the view returns to the previous seat',
  (patch) => {
    const { result, receive } = selectStack();
    receive(patch, []);
    expect(result.current.selected).toBeUndefined();
    expect(result.current.validTargets).toEqual([]);
    receive({});
    expect(result.current.selected).toBeUndefined();
    expect(result.current.validTargets).toEqual([stack, empty]);
  }
);

it('keeps the forced source when another room offers the same move list', () => {
  const { receive, result } = selectStack();
  const moves: Move[] = [{ ...place, type: 'move_stack', from: stack, to: empty }];
  receive({ currentPhase: 'movement' }, moves);
  expect(result.current.selected).toEqual(stack);
  receive({ id: 'new', currentPhase: 'movement' }, moves);
  expect(result.current.selected).toEqual(stack);
  expect(result.current.validTargets).toEqual([empty]);
});

const offRay = { x: 4, y: 3 };
const landing = { x: 2, y: 4 };
const refreshed = () => [
  ...options.map((move) => ({ ...move })),
  { ...place, id: 'elsewhere', to: offRay, placedOnStack: false },
];

it('keeps only landing targets when the server repeats the current placement decision', () => {
  const { receive, result } = selectStack(refreshed());
  const before = result.current.validTargets;
  expect(before).toContainEqual(landing);
  expect(before).not.toContainEqual(offRay);
  receive({}, refreshed());
  expect(result.current.validTargets).toEqual(before);
  act(result.current.clearPendingRingPlacement);
  expect(result.current.validTargets).toContainEqual(offRay);
});

it('retains the current preview height and its minimum travel on refresh', () => {
  const { receive, result, press, submitMove } = selectStack();
  const moves = [
    ...refreshed(),
    { ...place, id: 'pair', to: empty, placedOnStack: false, placementCount: 2 },
  ];
  act(result.current.clearPendingRingPlacement);
  receive({}, moves);
  press(empty);
  press(empty);
  const before = result.current.validTargets;
  expect(before).toContainEqual({ x: 5, y: 2 });
  expect(before).not.toContainEqual({ x: 4, y: 2 });
  receive(
    {},
    moves.map((move) => ({ ...move }))
  );
  expect(result.current.pendingRingPlacement?.currentCount).toBe(2);
  expect(result.current.validTargets).toEqual(before);
  expect(submitMove).not.toHaveBeenCalled();
});

it.each([offRay, landing])('uses the refreshed target list for a real stack drop at %j', (to) => {
  const { receive, result, submitMove, game } = selectStack(refreshed());
  const onMiss = jest.fn();
  const board = () =>
    createElement(BoardView, {
      board: game.board,
      boardType: game.board.type,
      selectedPosition: result.current.selected,
      validTargets: result.current.validTargets,
      onCellClick: result.current.click,
      stackDrag: { player: 1, targets: result.current.validTargets, onMiss },
    });
  const view = render(board());
  const at = (p: Position) => {
    const cell = view.container.querySelector<HTMLElement>(`[data-x="${p.x}"][data-y="${p.y}"]`);
    if (!cell) throw new Error('Missing board cell');
    return cell;
  };
  // jsdom lacks layout and PointerEvent. Simulate hit testing, not the drop logic.
  const original = document.elementFromPoint;
  document.elementFromPoint = () => at(to);
  function pointer(type: string, target: EventTarget, x: number) {
    const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX: x });
    Object.assign(event, { pointerId: 1, isPrimary: true, pointerType: 'mouse' });
    act(() => {
      target.dispatchEvent(event);
    });
  }
  try {
    pointer('pointerdown', at(stack), 0);
    pointer('pointermove', window, 40);
    receive({}, refreshed());
    view.rerender(board());
    pointer('pointerup', window, 80);
    if (to === offRay) {
      expect(submitMove).not.toHaveBeenCalled();
      expect(onMiss).toHaveBeenCalledWith(offRay);
    } else {
      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({ type: 'skip_placement' }),
        expect.any(Function)
      );
      expect(onMiss).not.toHaveBeenCalled();
    }
  } finally {
    document.elementFromPoint = original;
  }
});

it('hides targets while placement options are absent, then restores the same selection', () => {
  const { receive, result } = selectStack();
  const before = result.current.validTargets;
  receive({}, []);
  expect(result.current.validTargets).toEqual([]);
  receive({});
  expect(result.current.validTargets).toEqual(before);
});
