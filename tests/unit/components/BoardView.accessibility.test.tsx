import { render, screen, act, waitFor, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardView } from '../../../src/client/components/BoardView';
import { deriveBoardDecisionHighlights } from '../../../src/client/adapters/gameViewModels';
import { positionToString } from '../../../src/shared/types/game';
import type { BoardState, Position, RingEliminationChoice } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

function emptyBoard(): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };
}

describe('BoardView accessibility announcements', () => {
  it.each(['square8', 'hex8'] as const)('names the offered payment on %s stacks', (boardType) => {
    const game = createTestGameState({ boardType, currentPlayer: 1 });
    const position = boardType === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
    game.board.stacks.set(positionToString(position), {
      position,
      rings: [1, 1, 1, 2],
      stackHeight: 4,
      capHeight: 3,
      controllingPlayer: 1,
    });
    const option = {
      stackPosition: position,
      moveId: 'payment',
      capHeight: 3,
      totalHeight: 4,
      ringsToEliminate: 3,
    };
    const area: RingEliminationChoice = {
      id: 'area',
      gameId: game.id,
      playerNumber: 1,
      type: 'ring_elimination',
      eliminationContext: 'territory',
      prompt: 'Pick a stack',
      options: [option],
    };
    const board = (choice: RingEliminationChoice | null) => {
      const decisionHighlights = deriveBoardDecisionHighlights(game, choice);
      return (
        <BoardView
          boardType={boardType}
          board={game.board}
          {...(decisionHighlights && { decisionHighlights })}
        />
      );
    };
    const { container, rerender } = render(board(area));
    const stack = () => container.querySelector('button[data-x="0"][data-y="0"]');
    expect(stack()).toHaveAccessibleName(/Stack height 4, cap 3, player 1.*Remove 3 rings/);

    const one = { ...option, ringsToEliminate: 1 };
    rerender(board({ ...area, eliminationContext: 'line', options: [one] }));
    expect(stack()).toHaveAccessibleName(/Remove 1 ring from this stack/);

    for (const choice of [
      { ...area, options: [one] },
      { ...area, options: [option, one] },
      { ...area, options: [{ ...option, totalHeight: 5 }] },
      { ...area, eliminationContext: 'forced' as const },
    ]) {
      rerender(board(choice));
      expect(stack()).toHaveAccessibleName(/Ring elimination candidate$/);
    }
    rerender(board(null));
    expect(stack()).not.toHaveAccessibleName(/Remove|elimination candidate/);
  });

  it('announces valid move count when a piece is selected', () => {
    const selected: Position = { x: 1, y: 1 };
    const validTargets: Position[] = [
      { x: 1, y: 2 },
      { x: 2, y: 1 },
    ];

    render(
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        selectedPosition={selected}
        validTargets={validTargets}
      />
    );

    const announcement = screen.getByRole('status');
    expect(announcement).toHaveTextContent('Piece selected. 2 valid moves available');
  });

  it('clears the move count on Undo and announces the same placement again', () => {
    const placed = (
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        selectedPosition={{ x: 1, y: 1 }}
        validTargets={[{ x: 1, y: 2 }]}
      />
    );
    const { rerender } = render(placed);
    const status = screen.getByRole('status');
    expect(status).toHaveTextContent('Piece selected. 1 valid move available');

    rerender(<BoardView boardType="square8" board={emptyBoard()} />);
    expect(status).toBeEmptyDOMElement();
    rerender(placed);
    expect(status).toHaveTextContent('Piece selected. 1 valid move available');
  });

  it.each([
    ['ArrowUp', -1],
    ['ArrowDown', 1],
  ])('%s reaches the next row from every space of a hex board', (key, step) => {
    render(<BoardView boardType="hex8" board={{ ...emptyBoard(), size: 9, type: 'hex8' }} />);
    const spaces = [...screen.getByTestId('board-view').querySelectorAll('button')];
    expect(spaces).toHaveLength(61);

    for (const space of spaces) {
      act(() => space.focus());
      fireEvent.keyDown(space, { key });
      const row = Number(space.dataset.x);
      const last = row === step * 4;
      expect(Number((document.activeElement as HTMLElement).dataset.x)).toBe(
        last ? row : row + step
      );
    }
  });

  it('supports keyboard navigation and help shortcut', async () => {
    const onCellClick = jest.fn();
    const onShowKeyboardHelp = jest.fn();

    render(
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        onCellClick={onCellClick}
        onShowKeyboardHelp={onShowKeyboardHelp}
      />
    );

    const grid = screen.getByTestId('board-view');

    await act(async () => {
      grid.focus();
    });

    // First ArrowRight initializes focus on the first cell; second moves right.
    await act(async () => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    });
    await act(async () => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    });

    // Press Enter to invoke onCellClick at the focused cell.
    await act(async () => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    });

    await waitFor(() => {
      expect(onCellClick).toHaveBeenCalledTimes(1);
    });

    // Question mark should open keyboard help.
    await act(async () => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key: '?', bubbles: true }));
    });

    await waitFor(() => {
      expect(onShowKeyboardHelp).toHaveBeenCalledTimes(1);
    });
  });

  it.each([
    { name: 'plain', init: {}, opens: true },
    { name: 'Shift', init: { shiftKey: true }, opens: true },
    { name: 'Ctrl', init: { ctrlKey: true }, opens: false },
    { name: 'Meta', init: { metaKey: true }, opens: false },
    { name: 'Alt', init: { altKey: true }, opens: false },
    { name: 'composition', init: { isComposing: true }, opens: false },
    { name: 'repeat', init: { repeat: true }, opens: false, consumed: true },
    { name: 'already handled', init: {}, opens: false, prevented: true },
    { name: 'no handler', init: {}, opens: false, missing: true },
  ])(
    'handles the board help shortcut with $name',
    ({ init, opens, consumed, prevented, missing }) => {
      const onShowKeyboardHelp = jest.fn();
      const onCellClick = jest.fn();
      render(
        <BoardView
          boardType="square8"
          board={emptyBoard()}
          onCellClick={onCellClick}
          {...(missing ? {} : { onShowKeyboardHelp })}
        />
      );

      const cell = screen.getByTestId('board-view').querySelector('button')!;
      act(() => cell.focus());
      const event = new KeyboardEvent('keydown', {
        key: '?',
        bubbles: true,
        cancelable: true,
        ...init,
      });
      if (prevented) event.preventDefault();
      fireEvent(cell, event);

      expect(onShowKeyboardHelp).toHaveBeenCalledTimes(opens ? 1 : 0);
      expect(event.defaultPrevented).toBe(Boolean(opens || consumed || prevented));
      expect(onCellClick).not.toHaveBeenCalled();
    }
  );

  it('does not announce a cancellation when the selected stack has to move', () => {
    render(
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        selectedPosition={{ x: 0, y: 0 }}
        validTargets={[{ x: 0, y: 1 }]}
        onCellClick={jest.fn()}
      />
    );
    const grid = screen.getByTestId('board-view');
    fireEvent.keyDown(grid, { key: 'Escape' });
    expect(screen.getByRole('status')).toHaveTextContent('1 valid move');
    expect(grid).toHaveAccessibleName(/Enter or Space to select/);
    expect(grid).not.toHaveAccessibleName(/Escape to clear selection/);
  });

  it('announces when selection is cleared via Escape', async () => {
    const clear = jest.fn();
    const selected: Position = { x: 0, y: 0 };
    const validTargets: Position[] = [{ x: 0, y: 1 }];

    render(
      <BoardView
        boardType="square8"
        board={emptyBoard()}
        selectedPosition={selected}
        onClearSelection={clear}
        validTargets={validTargets}
      />
    );

    const grid = screen.getByTestId('board-view');
    const status = screen.getByRole('status');

    expect(grid).toHaveAccessibleName(/Escape to clear selection/);
    // Initial announcement includes valid move count.
    expect(status).toHaveTextContent('1 valid move');

    await act(async () => {
      grid.focus();
    });

    fireEvent.keyDown(grid, { key: 'Escape', repeat: true });
    expect(clear).not.toHaveBeenCalled();
    expect(status).toHaveTextContent('1 valid move');
    await act(async () => {
      grid.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    });

    await waitFor(() => {
      expect(status).toHaveTextContent('Selection cleared');
      expect(clear).toHaveBeenCalledTimes(1);
    });
  });
});
