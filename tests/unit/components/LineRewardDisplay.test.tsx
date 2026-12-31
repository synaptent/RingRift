import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { lineRewardFromClick } from '../../../src/client/utils/lineRewardClick';
import { lineRange } from '../../../src/client/utils/lineRewardDisplay';
import { createTestGameState } from '../../utils/fixtures';
import { BoardView } from '../../../src/client/components/BoardView';
import { LineRewardChoices } from '../../../src/client/components/game/LineRewardChoices';
import { deriveBoardDecisionHighlights } from '../../../src/client/adapters/gameViewModels';
import {
  positionToString,
  type BoardType,
  type LineRewardChoice,
  type Position,
} from '../../../src/shared/types/game';

function offer(boardType: BoardType, length: number) {
  const state = createTestGameState({ boardType, currentPhase: 'line_processing' });
  const cells = Array.from({ length }, (_, i) =>
    boardType === 'square8' || boardType === 'square19'
      ? { x: i, y: 2 }
      : { x: i - 3, y: 0, z: 3 - i }
  );
  for (const position of cells)
    state.board.markers.set(positionToString(position), { position, player: 1, type: 'regular' });
  const free = cells.slice(3).map((_, start) => ({
    optionId: 'free-' + start,
    isCollapseAll: false,
    positions: cells.slice(start, start + 4),
  }));
  const choice: LineRewardChoice = {
    id: 'overlength',
    gameId: state.id,
    playerNumber: 1,
    type: 'line_reward_option',
    prompt: 'Choose',
    options: [
      'option_1_collapse_all_and_eliminate',
      ...free.map(() => 'option_2_min_collapse_no_elimination' as const),
    ],
    linePositions: cells,
    segments: [{ optionId: 'pay', isCollapseAll: true, positions: cells }, ...free],
  };
  return { state, cells, choice };
}

describe('identifying free line segments', () => {
  it('names each square across a joined edge and submits the chosen segment', async () => {
    const { choice } = offer('square8', 5);
    const cells = [6, 7, 0, 1, 2].map((x) => ({ x, y: 2 }));
    const select = jest.fn();
    const user = userEvent.setup();
    choice.linePositions = cells;
    choice.segments = [
      { optionId: 'pay', isCollapseAll: true, positions: cells },
      { optionId: 'first', isCollapseAll: false, positions: cells.slice(0, 4) },
      { optionId: 'second', isCollapseAll: false, positions: cells.slice(1) },
    ];
    render(<LineRewardChoices boardType="square8" choice={choice} onSelect={select} />);
    expect(screen.getByRole('button', { name: /g6, h6, a6, b6/ })).toBeVisible();
    await user.click(screen.getByRole('button', { name: /h6, a6, b6, c6/ }));
    expect(select.mock.calls).toEqual([['second']]);
  });

  it.each([
    ['square8', 'e6–h6'],
    ['hex8', 'e4–e1'],
  ] as const)(
    'offers all five free ranges together with their cost on %s',
    async (boardType, last) => {
      const { choice } = offer(boardType, 8);
      const select = jest.fn();
      const user = userEvent.setup();
      render(<LineRewardChoices boardType={boardType} choice={choice} onSelect={select} />);
      const free = screen.getByRole('group', { name: 'Take 4 spaces for free' });
      const buttons = within(free).getAllByRole('button');
      expect(buttons.map((button) => button.textContent)).toEqual(
        choice.segments?.slice(1).map((part) => lineRange(part.positions, boardType))
      );
      expect(buttons[4]).toHaveAccessibleName('Take 4 spaces for free (' + last + ')');
      await user.click(buttons[4]);
      expect(select.mock.calls).toEqual([['free-4']]);
    }
  );

  it('keeps every square in a joined three-space choice and submits the exact range', async () => {
    const { choice } = offer('square8', 6);
    const cells = [5, 6, 7, 0, 1, 2].map((x) => ({ x, y: 2 }));
    choice.linePositions = cells;
    choice.segments = [
      { optionId: 'pay', isCollapseAll: true, positions: cells },
      ...cells.slice(2).map((_, i) => ({
        optionId: 'short-' + i,
        isCollapseAll: false,
        positions: cells.slice(i, i + 3),
      })),
    ];
    const select = jest.fn();
    const user = userEvent.setup();
    render(<LineRewardChoices boardType="square8" choice={choice} onSelect={select} />);
    const free = screen.getByRole('group', { name: 'Take 3 spaces for free' });
    const button = within(free).getByRole('button', {
      name: 'Take 3 spaces for free (h6, a6, b6)',
    });
    expect(button).toHaveTextContent('h6, a6, b6');
    await user.click(button);
    expect(select.mock.calls).toEqual([['short-2']]);
  });

  it('distinguishes joined ranks and corners from ordinary lines', () => {
    const ranks = [6, 7, 0, 1];
    expect(
      lineRange(
        ranks.map((y) => ({ x: 3, y })),
        'square8'
      )
    ).toBe('d2, d1, d8, d7');
    expect(
      lineRange(
        ranks.map((y) => ({ x: y, y })),
        'square8'
      )
    ).toBe('g2, h1, a8, b7');
    expect(
      lineRange(
        [3, 2, 1, 0].map((x) => ({ x, y: 0 })),
        'hex8'
      )
    ).toBe('e2–e5');
  });

  it.each([
    ['square8', 'd6–g6'],
    ['square19', 'd17–g17'],
    ['hex8', 'e5–e2'],
    ['hexagonal', 'm13–m10'],
  ] as const)(
    'names the fourth segment using %s board coordinates and sends that move',
    async (boardType, range) => {
      const { choice } = offer(boardType, 7);
      const user = userEvent.setup();
      const select = jest.fn();
      render(<LineRewardChoices boardType={boardType} choice={choice} onSelect={select} />);
      const fourth = screen.getByRole('button', { name: new RegExp(range) });
      expect(fourth).toHaveTextContent(range);
      expect(fourth).toHaveAccessibleName(/free/i);
      fourth.focus();
      await user.keyboard('{Enter}');
      expect(select.mock.calls).toEqual([['free-3']]);
    }
  );

  it.each([
    ['square8', 'pay', '{Enter}'],
    ['hex8', 'free-1', ' '],
  ] as const)(
    'returns the keyboard to the local board after %s line choices',
    async (boardType, id, key) => {
      const { state, choice } = offer(boardType, 5);
      const user = userEvent.setup();
      const select = jest.fn();
      const marks = deriveBoardDecisionHighlights(state, choice);
      if (!marks) throw new Error('Expected line highlights');
      const activate = jest.fn((pos: Position) => lineRewardFromClick(choice, pos));
      const { container } = render(
        <main data-local-game="">
          <BoardView
            board={state.board}
            boardType={boardType}
            decisionHighlights={marks}
            onCellClick={activate}
          />
          <LineRewardChoices boardType={boardType} choice={choice} onSelect={select} />
        </main>
      );
      const marker = screen.getAllByRole('button', { name: /Marker of player 1/ })[2];
      await user.click(marker);
      await user.tab({ shift: true });
      expect(marker).toHaveFocus();
      await user.keyboard('{Enter}');
      const menu = screen.getByRole('group', { name: 'Ways to take this line' });
      expect(menu).toHaveFocus();
      const options = within(menu).getAllByRole('button');
      options[id === 'pay' ? 0 : 2].focus();
      await user.keyboard(key);
      expect(select.mock.calls).toEqual([[id]]);
      const board = screen.getByTestId('board-view');
      expect(board).toHaveFocus();
      activate.mockClear();
      await user.keyboard('{Enter}');
      expect(activate).not.toHaveBeenCalled();
      await user.keyboard('{ArrowRight}');
      expect(board.querySelector('[data-x]:focus')).toHaveFocus();
      expect(marker).not.toHaveFocus();
      expect(container).not.toHaveTextContent('Selected empty cell');
    }
  );

  it('leaves pointer focus and online submissions alone', async () => {
    const { choice } = offer('square8', 5);
    const user = userEvent.setup();
    const select = jest.fn();
    const view = (local: boolean) => (
      <main data-local-game={local ? '' : undefined}>
        <div className="board-container" tabIndex={0} />
        <LineRewardChoices boardType="square8" choice={choice} onSelect={select} />
      </main>
    );
    const { rerender } = render(view(true));
    const first = screen.getAllByRole('button')[0];
    await user.click(first);
    expect(first).toHaveFocus();
    rerender(view(false));
    await user.keyboard('{Enter}');
    expect(first).toHaveFocus();
    expect(select.mock.calls).toEqual([['pay'], ['pay']]);
  });

  it.each(['square8', 'hex8'] as const)(
    'identifies markers that open the line choices on %s',
    async (boardType) => {
      const { state, choice } = offer(boardType, 5);
      const marks = deriveBoardDecisionHighlights(state, choice);
      if (!marks) throw new Error('Expected line highlights');
      const user = userEvent.setup();
      const select = jest.fn();
      const name = /Marker of player 1.*Show line choices/;
      const { rerender } = render(
        <>
          <BoardView
            board={state.board}
            boardType={boardType}
            decisionHighlights={marks}
            onCellClick={(pos) => {
              const id = lineRewardFromClick(choice, pos);
              if (id) select(id);
            }}
          />
          <LineRewardChoices boardType={boardType} choice={choice} onSelect={select} />
        </>
      );
      const shared = screen.getAllByRole('button', { name });
      expect(shared).toHaveLength(5);
      await user.click(shared[0]);
      expect(screen.getByRole('group', { name: 'Ways to take this line' })).toHaveFocus();
      expect(select).not.toHaveBeenCalled();

      // A single matching segment would select that option immediately.
      const single = {
        ...marks,
        highlights: marks.highlights.filter((h) => h.groupId === 'collapse-all'),
      };
      const board = { board: state.board, boardType, decisionHighlights: marks };
      rerender(<BoardView {...board} onCellClick={select} decisionHighlights={single} />);
      expect(screen.queryByRole('button', { name })).toBeNull();
      rerender(<BoardView {...board} onCellClick={select} isSpectator />);
      expect(screen.queryByRole('button', { name })).toBeNull();
      rerender(<BoardView {...board} />);
      expect(screen.queryByRole('button', { name })).toBeNull();
    }
  );

  it.each(['square8', 'hex8'] as const)(
    'uses the same segment colours at both ends and in the overlap on %s',
    (boardType) => {
      const { state, cells, choice } = offer(boardType, 5);
      const marks = deriveBoardDecisionHighlights(state, choice);
      if (!marks) throw new Error('Expected line highlights');
      const { container } = render(
        <BoardView board={state.board} boardType={boardType} decisionHighlights={marks} />
      );
      const cell = (index: number) =>
        container.querySelector(
          'button[data-x="' + cells[index].x + '"][data-y="' + cells[index].y + '"]'
        );
      expect(cell(0)).toHaveClass('line-segment-min-1');
      expect(cell(2)).toHaveClass(
        'line-segment-min-1',
        'line-segment-min-2',
        'line-segment-collapse-all'
      );
      expect(cell(4)).toHaveClass('line-segment-min-2');
      expect(cell(4)).not.toHaveClass('line-segment-min-1');
    }
  );
});
