/** @jest-environment jsdom */
import { act, renderHook } from '@testing-library/react';
import { useBackendBoardHandlers } from '../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../src/client/hooks/useBackendBoardSelection';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Position } from '../../src/shared/types/game';
import { addCollapsedSpace, createTestGameState } from '../utils/fixtures';

function startPreview(boardType: 'square8' | 'hex8') {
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
  const { result } = renderHook(() => {
    const selection = useBackendBoardSelection(gameState, validMoves);
    return useBackendBoardHandlers({
      ...selection,
      gameState,
      validMoves,
      isPlayer: true,
      isMyTurn: true,
      isConnectionActive: true,
      submitMove,
      submitMoveById: jest.fn(),
      triggerInvalidMove: jest.fn(),
    });
  });
  const click = (pos: Position) => act(() => result.current.handleCellClick(pos, board));
  const menu = (pos: Position) => act(() => result.current.handleCellContextMenu(pos, board));
  click(first);
  expect(result.current.pendingRingPlacement?.position).toEqual(first);
  expect(submitMove).not.toHaveBeenCalled();
  return { result, submitMove, click, menu, first, corner, blocked: blockers[0] };
}

describe.each(['square8', 'hex8'] as const)('%s hosted placement preview', (boardType) => {
  it.each(['click', 'context menu', 'count dialog'])(
    'retires the preview on submission by %s',
    (via) => {
      const { result, submitMove, click, menu, first, corner } = startPreview(boardType);
      if (via === 'click') click(corner);
      else if (via === 'context menu') menu(corner);
      else {
        menu(first);
        act(() => result.current.handleConfirmRingPlacementCount(2));
      }
      expect(submitMove).toHaveBeenCalledWith(
        expect.objectContaining({
          type: 'place_ring',
          to: via === 'count dialog' ? first : corner,
          placementCount: via === 'count dialog' ? 2 : 1,
        })
      );
      // Confirm again before a server response, as with the Enter shortcut.
      const pending = result.current.pendingRingPlacement;
      act(() => result.current.confirmPendingRingPlacement());
      expect(submitMove).toHaveBeenCalledTimes(1);
      expect(pending).toBeNull();
    }
  );

  it('retires the Enter handler before handing a replacement to the transport', () => {
    const { result, submitMove, click, corner } = startPreview(boardType);
    const confirmPrevious = result.current.confirmPendingRingPlacement;
    submitMove.mockImplementationOnce(() => confirmPrevious());
    click(corner);
    expect(submitMove).toHaveBeenCalledTimes(1);
    expect(result.current.pendingRingPlacement).toBeNull();
  });

  it('consumes the preview just once when the next press chooses a landing', () => {
    const { result, submitMove, click, first } = startPreview(boardType);
    const confirmPrevious = result.current.confirmPendingRingPlacement;
    submitMove.mockImplementationOnce(() => confirmPrevious());
    click(boardType === 'square8' ? { x: 4, y: 4 } : { x: 2, y: 1, z: -3 });
    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to: first, placementCount: 1 }),
      expect.any(Function)
    );
    expect(submitMove).toHaveBeenCalledTimes(1);
    expect(result.current.pendingRingPlacement).toBeNull();
  });

  it('keeps a revised count available for confirmation', () => {
    const { result, submitMove, click, first } = startPreview(boardType);
    click(first);
    expect(result.current.pendingRingPlacement?.currentCount).toBe(2);
    expect(submitMove).not.toHaveBeenCalled();
    act(() => result.current.confirmPendingRingPlacement());
    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to: first, placementCount: 2 })
    );
  });

  it.each(['cancel', 'blocked cell'])('keeps a usable preview after %s', (action) => {
    const { result, submitMove, click, menu, first, blocked } = startPreview(boardType);
    if (action === 'cancel') {
      menu(first);
      act(() => result.current.closeRingPlacementPrompt());
    } else click(blocked);
    expect(submitMove).not.toHaveBeenCalled();
    expect(result.current.pendingRingPlacement?.position).toEqual(first);
    act(() => result.current.confirmPendingRingPlacement());
    expect(submitMove).toHaveBeenCalledTimes(1);
    expect(submitMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'place_ring', to: first, placementCount: 1 })
    );
  });
});
