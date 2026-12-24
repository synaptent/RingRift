import { render } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'square19'] as const)('%s file labels', (boardType) => {
  it.each([true, false])('agrees with cell names with bottom-up ranks %s', (fromBottom) => {
    const board = createTestBoard(boardType);
    const { container } = render(
      <BoardView
        boardType={boardType}
        board={board}
        showCoordinateLabels
        squareRankFromBottom={fromBottom}
      />
    );
    const files = Array.from(
      container.querySelectorAll('[data-coordinate="file"]'),
      (el) => el.textContent
    );
    expect(files).toHaveLength(board.size);
    const rank = fromBottom ? board.size : 1;
    const cells = Array.from(
      container.querySelectorAll('button[data-y="0"]'),
      (el) => el.getAttribute('aria-label')?.split('.')[0]
    );
    expect(cells).toEqual(files.map((file) => `Cell ${file}${rank}`));
    expect(files.join('')).toBe('abcdefghijklmnopqrs'.slice(0, board.size));
  });
});
