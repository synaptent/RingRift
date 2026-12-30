/** @jest-environment jsdom */
import { BoardView } from '../../src/client/components/BoardView';
import { useLastStackWarning } from '../../src/client/hooks/useLastStackWarning';
import { fireEvent, render } from '@testing-library/react';
import { usePlacementGesture } from '../../src/client/hooks/usePlacementGesture';
import { useBackendBoardHandlers } from '../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../src/client/hooks/useBackendBoardSelection';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { Position } from '../../src/shared/types/game';
import { addCollapsedSpace, addStack, createTestGameState } from '../utils/fixtures';

function table(boardType: 'square8' | 'hex8', reserve?: 0 | 17) {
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
  if (reserve !== undefined) {
    addStack(board, first, 1);
    gameState.players[0].ringsInHand = reserve;
    if (reserve === 0) addStack(board, corner, 1, 17);
  }
  const validMoves = getValidMoves(gameState);
  const countsAt = (pos: Position) =>
    validMoves
      .filter((m) => m.type === 'place_ring' && m.to.x === pos.x && m.to.y === pos.y)
      .map((m) => m.placementCount);
  if (reserve === undefined) {
    expect(countsAt(corner)).toEqual([1]);
    expect(countsAt(first)).toEqual([1, 2, 3]);
  }
  const submitMove = jest.fn();
  function Table({ state }: { state: typeof gameState }) {
    const gameState = state;
    const board = state.board;
    const validMoves = getValidMoves(state);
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

  const { container, rerender } = render(<Table state={gameState} />);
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
  function acknowledgeSkip() {
    const move = validMoves.find((m) => m.type === submitMove.mock.calls[0][0].type);
    if (!move) throw new Error('No legal placement skip');
    const next = processTurn(gameState, move).nextState;
    expect(next.currentPhase).toBe('movement');
    // The host publishes the accepted move in history alongside the new phase.
    rerender(<Table state={{ ...next, moveHistory: [...gameState.moveHistory, move] }} />);
  }
  return { submitMove, cell, doubleClick, corner, first, acknowledgeSkip };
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

describe.each(['square8', 'hex8'] as const)('online %s double tap', (boardType) => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  function tap(button: HTMLButtonElement) {
    fireEvent.touchStart(button, { touches: [{ identifier: 1 }] });
    return fireEvent.touchEnd(button, { touches: [], cancelable: true });
  }

  function touchClick(space: HTMLButtonElement) {
    const click = new MouseEvent('click', { bubbles: true, detail: 1 });
    Object.defineProperty(click, 'pointerType', { value: 'touch' });
    fireEvent(space, click);
  }

  it('ignores a compatibility click after a completed double tap', () => {
    const { submitMove, cell, corner } = table(boardType);
    const space = cell(corner);
    tap(space);
    touchClick(space);
    expect(tap(space)).toBe(false);
    touchClick(space);
    expect(submitMove.mock.calls.map(([move]) => move.placementCount)).toEqual([1]);

    tap(space);
    touchClick(space);
    expect(submitMove.mock.calls.map(([move]) => move.placementCount)).toEqual([1, 1]);
  });

  it('never submits the only legal ring count from a touch cancelled by focus loss', () => {
    const { submitMove, cell, corner } = table(boardType);
    const space = cell(corner);
    fireEvent.touchStart(space, { touches: [{ identifier: 1 }] });
    fireEvent.blur(window);
    fireEvent.focus(window);
    fireEvent.touchEnd(space);
    touchClick(space);
    expect(submitMove).not.toHaveBeenCalled();
    tap(space);
    touchClick(space);
    expect(submitMove.mock.calls.map(([move]) => move.placementCount)).toEqual([1]);
  });

  it('does not confirm a ring preview with a tap after a cancelled touch', () => {
    const { submitMove, cell, first } = table(boardType);
    const space = cell(first);
    tap(space);
    fireEvent.click(space, { detail: 1 });
    expect(submitMove).not.toHaveBeenCalled();

    fireEvent.touchStart(space, { touches: [{ identifier: 2 }] });
    fireEvent.touchCancel(space);
    tap(space);
    expect(submitMove.mock.calls.map(([move]) => move.placementCount)).toEqual([]);

    tap(space);
    expect(submitMove.mock.calls.map(([move]) => move.placementCount)).toEqual([1]);
  });

  it('skips placement just once when a double tap chooses a landing for an existing stack', () => {
    const { first, cell, submitMove, acknowledgeSkip } = table(boardType, 17);
    const landing = boardType === 'square8' ? { x: 4, y: 4 } : { x: 2, y: 1, z: -3 };
    fireEvent.click(cell(first), { detail: 1 });
    tap(cell(landing));
    fireEvent.click(cell(landing), { detail: 1 });
    expect(tap(cell(landing))).toBe(false);
    expect(submitMove.mock.calls.map(([m]) => m.type)).toEqual(['skip_placement']);
    acknowledgeSkip();
    expect(submitMove.mock.calls.map(([m]) => m.type)).toEqual(['skip_placement', 'move_stack']);
  });

  it('does not replay the placement sent by the first tap’s compatibility click', () => {
    const { cell, corner, submitMove } = table(boardType);
    expect(tap(cell(corner))).toBe(true);
    fireEvent.click(cell(corner), { detail: 1 });
    expect(submitMove).toHaveBeenCalledTimes(1);
    expect(tap(cell(corner))).toBe(false);
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1]);
  });

  it('does not place again at a landing selected by the first tap', () => {
    const { cell, first, submitMove } = table(boardType);
    const landing = boardType === 'square8' ? { x: 4, y: 4 } : { x: 2, y: 1, z: -3 };
    fireEvent.click(cell(first), { detail: 1 });
    tap(cell(landing));
    fireEvent.click(cell(landing), { detail: 1 });
    expect(tap(cell(landing))).toBe(false);
    expect(submitMove.mock.calls.map(([m]) => m.to)).toEqual([first]);
  });

  it('keeps a touch-only double tap after a separate placement on that cell', () => {
    const { cell, corner, submitMove } = table(boardType);
    fireEvent.click(cell(corner), { detail: 1 });
    tap(cell(corner));
    expect(tap(cell(corner))).toBe(false);
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1, 1]);
  });

  it('still confirms an unsent preview from the first tap', () => {
    const { cell, first, submitMove } = table(boardType);
    tap(cell(first));
    fireEvent.click(cell(first), { detail: 1 });
    expect(submitMove).not.toHaveBeenCalled();
    expect(tap(cell(first))).toBe(false);
    expect(submitMove.mock.calls.map(([m]) => m.placementCount)).toEqual([1]);
  });
});

describe.each(['square8', 'hex8'] as const)('online %s selected stack', (boardType) => {
  it.each([17, 0] as const)(
    'skips once with %i rings in hand and plays the queued landing only after acknowledgement',
    (reserve) => {
      const { first, cell, doubleClick, submitMove, acknowledgeSkip } = table(boardType, reserve);
      const landing = boardType === 'square8' ? { x: 4, y: 4 } : { x: 2, y: 1, z: -3 };
      fireEvent.click(cell(first), { detail: 1 });
      expect(submitMove).not.toHaveBeenCalled();
      doubleClick(landing);
      const expected = reserve ? 'skip_placement' : 'no_placement_action';
      expect(submitMove.mock.calls.map(([m]) => m.type)).toEqual([expected]);
      acknowledgeSkip();
      expect(submitMove).toHaveBeenCalledTimes(2);
      expect(submitMove).toHaveBeenLastCalledWith(
        expect.objectContaining({
          type: 'move_stack',
          from: first,
          to: landing,
        })
      );
    }
  );
});
