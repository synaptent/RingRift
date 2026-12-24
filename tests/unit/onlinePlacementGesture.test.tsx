/** @jest-environment jsdom */
import { BoardView } from '../../src/client/components/BoardView';
import { useLastStackWarning } from '../../src/client/hooks/useLastStackWarning';
import { fireEvent, render } from '@testing-library/react';
import { usePlacementGesture } from '../../src/client/hooks/usePlacementGesture';
import { useBackendBoardHandlers } from '../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../src/client/hooks/useBackendBoardSelection';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Position } from '../../src/shared/types/game';
import { addCollapsedSpace, createTestGameState } from '../utils/fixtures';

function table(boardType: 'square8' | 'hex8') {
  const gameState = createTestGameState({ boardType, currentPlayer: 1 });
  const board = gameState.board;
  const square = boardType === 'square8';
  const point = (x: number, y: number): Position => (square ? { x, y } : { x, y, z: -x - y });
  const first = square ? point(3, 4) : point(1, 1);
  const corner = square ? point(0, 0) : point(-4, 0);
  // Block every ray two cells out. Only a height-one stack can leave the corner.
  const blockers = square
    ? [point(2, 0), point(0, 2), point(2, 2)]
    : [point(-2, 0), point(-4, 2), point(-2, -2)];
  for (const pos of blockers) addCollapsedSpace(board, pos, 2);
  const validMoves = getValidMoves(gameState);
  const countsAt = (pos: Position) =>
    validMoves
      .filter((m) => m.type === 'place_ring' && m.to.x === pos.x && m.to.y === pos.y)
      .map((m) => m.placementCount);
  expect(countsAt(corner)).toEqual([1]);
  expect(countsAt(first)).toEqual([1, 2, 3]);
  const submitMove = jest.fn();
  function Table() {
    const placementGesture = usePlacementGesture(submitMove);
    const selection = useBackendBoardSelection(gameState, validMoves);
    const handlers = useBackendBoardHandlers({
      ...selection,
      gameState,
      validMoves,
      isPlayer: true,
      isMyTurn: true,
      isConnectionActive: true,
      submitMove: placementGesture.submit,
      submitMoveById: jest.fn(),
      triggerInvalidMove: jest.fn(),
    });
    const lastStack = useLastStackWarning({
      state: gameState,
      canAct: true,
      pendingChoice: null,
      from: selection.selected,
      ringsAdded: handlers.pendingRingPlacement?.currentCount,
      landings: selection.validTargets,
      validMoves,
      play: (to) => handlers.handleCellClick(to, board),
    });
    return (
      <BoardView
        boardType={boardType}
        board={board}
        dispatchCellClick={placementGesture.dispatchCellClick}
        onCellClick={lastStack.press}
        onCellDoubleClick={(to) => handlers.handleCellDoubleClick(to, board)}
      />
    );
  }

  const { container } = render(<Table />);
  const cell = (pos: Position) => {
    const button = container.querySelector<HTMLButtonElement>(
      `button[data-x="${pos.x}"][data-y="${pos.y}"]`
    );
    if (!button) throw new Error('Missing cell');
    return button;
  };
  function doubleClick(pos: Position) {
    fireEvent.click(cell(pos), { detail: 1 });
    fireEvent.click(cell(pos), { detail: 2 });
    fireEvent.doubleClick(cell(pos), { detail: 2 });
  }
  return { submitMove, cell, doubleClick, corner, first };
}

describe.each(['square8', 'hex8'] as const)('online %s placement gestures', (boardType) => {
  it('submits once when the first click already placed the only legal count', () => {
    const { submitMove, doubleClick, corner } = table(boardType);
    doubleClick(corner);
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1]);
    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to: corner })
    );
  });
  it('still accumulates and confirms two rings when both clicks are previews', () => {
    const { submitMove, doubleClick, first } = table(boardType);
    doubleClick(first);
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([2]);
  });
});

describe.each(['square8', 'hex8'] as const)('independent %s placements', (boardType) => {
  it('does not reinterpret a landing as a second placement', () => {
    const { cell, submitMove, doubleClick, first } = table(boardType);
    fireEvent.click(cell(first), { detail: 1 });
    const landing = boardType === 'square8' ? { x: 4, y: 4 } : { x: 2, y: 1, z: -3 };
    doubleClick(landing);
    expect(submitMove.mock.calls.map(([m]) => m.to)).toEqual([first]);
  });
  it('allows a new first click without waiting for a timer', () => {
    const { submitMove, cell, corner, doubleClick } = table(boardType);
    doubleClick(corner);
    fireEvent.click(cell(corner), { detail: 1 });
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1, 1]);
  });
  it('does not block keyboard activation or a different target', () => {
    const { submitMove, cell, corner, first, doubleClick } = table(boardType);
    doubleClick(corner);
    fireEvent.doubleClick(cell(first), { detail: 2 });
    fireEvent.click(cell(corner), { detail: 0 });
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1, 2, 1]);
  });
  it('keeps a standalone double click', () => {
    const { submitMove, cell, corner } = table(boardType);
    fireEvent.doubleClick(cell(corner), { detail: 2 });
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1]);
  });
});
