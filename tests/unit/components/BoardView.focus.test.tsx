import { act, fireEvent, render } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { createTestGameState } from '../../utils/fixtures';

describe.each([
  { boardType: 'square8', from: { x: 3, y: 3 }, right: { x: 4, y: 3 } },
  { boardType: 'hex8', from: { x: 1, y: 0, z: -1 }, right: { x: 1, y: 1, z: -2 } },
] as const)('$boardType board keyboard focus', ({ boardType, from, right }) => {
  function setup() {
    const game = createTestGameState({ boardType });
    const click = jest.fn();
    const clear = jest.fn();
    const { getByTestId } = render(
      <BoardView
        boardType={boardType}
        board={game.board}
        onCellClick={click}
        onClearSelection={clear}
      />
    );
    const region = getByTestId('board-view');
    const cell = region.querySelector<HTMLButtonElement>(
      `button[data-x="${from.x}"][data-y="${from.y}"]`
    );
    if (!cell) throw new Error('Missing starting cell');
    act(() => cell.focus());
    return { region, cell, click, clear };
  }

  it('Escape clears selection without losing the next activation at the same cell', () => {
    const { cell, click, clear } = setup();
    fireEvent.keyDown(cell, { key: 'Escape' });
    expect(clear).toHaveBeenCalledTimes(1);
    expect(cell).toHaveFocus();
    expect(click).not.toHaveBeenCalled();
    fireEvent.keyDown(cell, { key: 'Enter' });
    expect(click).toHaveBeenCalledWith(from);
    expect(click).toHaveBeenCalledTimes(1);
  });

  it('continues from the visible focus after Escape instead of jumping to a corner', () => {
    const { cell, click } = setup();
    fireEvent.keyDown(cell, { key: 'Escape' });
    fireEvent.keyDown(cell, { key: 'ArrowRight' });
    expect(click).not.toHaveBeenCalled();
    const next = document.activeElement;
    if (!next) throw new Error('Lost board focus');
    fireEvent.keyDown(next, { key: ' ' });
    expect(click).toHaveBeenCalledWith(right);
  });

  it.each(['Enter', ' '])(
    'does not play at a remembered cell with %j on the board region',
    (key) => {
      const { region, cell, click } = setup();
      act(() => region.focus());
      expect(region).toHaveFocus();
      fireEvent.keyDown(region, { key });
      expect(click).not.toHaveBeenCalled();
      act(() => cell.focus());
      fireEvent.keyDown(cell, { key });
      expect(click).toHaveBeenCalledWith(from);
      expect(click).toHaveBeenCalledTimes(1);
    }
  );
});
