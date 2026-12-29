import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { createTestGameState } from '../../utils/fixtures';
import { BoardView } from '../../../src/client/components/BoardView';
import { LineRewardChoices } from '../../../src/client/components/game/LineRewardChoices';
import { deriveBoardDecisionHighlights } from '../../../src/client/adapters/gameViewModels';
import {
  positionToString,
  type BoardType,
  type LineRewardChoice,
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
