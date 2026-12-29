import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { describeRecordedDecision } from '../../../src/client/adapters/decisionHistory';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import type { Move } from '../../../src/shared/types/game';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import { enumerateChooseLineOptionsForLine } from '../../../src/shared/engine/aggregates/LineAggregate';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

const state = createTestGameState({
  boardType: 'square8',
  numPlayers: 2,
  currentPlayer: 1,
  currentPhase: 'line_processing',
});
const cells = [0, 1, 2, 3, 4].map((x) => ({ x, y: 2 }));
const moves = enumerateChooseLineOptionsForLine(
  state,
  1,
  { positions: cells, player: 1, length: 5, direction: { x: 1, y: 0 } },
  0
);

it('identifies the actual selected segment in the review, even when the representative is outside it', async () => {
  expect(moves.map((move) => move.collapsedMarkers)).toEqual([
    cells,
    cells.slice(0, 4),
    cells.slice(1),
  ]);
  expect(moves[2].to).toEqual(cells[0]);
  render(
    <GameReviewDialog
      load={async () => ({ moves: [moves[2]], boardAt: () => state.board })}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  const caption = await screen.findByTestId('review-step');
  expect(caption).toHaveTextContent(/b6.*e6/i);
  expect(caption).not.toHaveTextContent('a6');
});

it.each([
  ['a6–e6', 0],
  ['a6–d6', 1],
  ['b6–e6', 2],
] as const)('shows %s in the move list and its tooltip', (range, index) => {
  render(
    <MoveHistory
      moves={[moves[index]]}
      boardType="square8"
      notationOptions={{ squareRankFromBottom: true }}
    />
  );
  const row = screen.getByRole('button');
  expect(row).toHaveTextContent(range);
  expect(row.title).toContain(range);
});

const bottom = { boardType: 'square8', squareRankFromBottom: true } as const;

it('uses the same selection in the event log and the selected replay card, without guessing a cost', () => {
  const chosen = moves[2];
  const row: ReplayMoveRecord = {
    moveNumber: chosen.moveNumber,
    turnNumber: 1,
    player: 1,
    phase: 'line_processing',
    moveType: 'choose_line_option',
    move: { to: chosen.to },
    timestamp: null,
    thinkTimeMs: 126,
  };
  const card = (recordedMove: Move) => (
    <MoveInfo
      move={row}
      moveNumber={row.moveNumber}
      recordedMove={recordedMove}
      notationOptions={bottom}
    />
  );
  const view = render(card(chosen));
  expect(screen.getByText(/b6–e6/)).toBeVisible();
  expect(screen.getByText('126ms')).toBeVisible();
  expect(screen.queryByText('a6')).not.toBeInTheDocument();
  expect(describeRecordedDecision(chosen, bottom)).toContain('b6–e6');
  expect(describeRecordedDecision(moves[0], bottom)).not.toMatch(/free|cost|gave up|paid|ring/i);
  view.rerender(card({ ...chosen, moveNumber: row.moveNumber + 1 }));
  expect(screen.queryByText(/b6–e6|a6/)).not.toBeInTheDocument();
});

it('honours the board orientation without mutating unordered recorded markers', () => {
  const shuffled = [cells[3], cells[1], cells[4], cells[2]];
  const choice = { ...moves[2], collapsedMarkers: shuffled };
  const row = (flip: boolean) => (
    <MoveHistory
      boardType="square8"
      notationOptions={{ squareRankFromBottom: flip }}
      moves={[choice]}
    />
  );
  const view = render(row(false));
  expect(screen.getByRole('button')).toHaveTextContent('b3–e3');
  view.rerender(row(true));
  expect(screen.getByRole('button')).toHaveTextContent('b6–e6');
  expect(shuffled).toEqual([cells[3], cells[1], cells[4], cells[2]]);
});

it('uses Hex8 coordinates and keeps a crossing of joined edges explicit', () => {
  const line = (move: Move, boardType: 'hex8' | 'square8') => (
    <MoveHistory
      moves={[move]}
      boardType={boardType}
      notationOptions={{ squareRankFromBottom: true }}
    />
  );
  const hexCells = [-2, -1, 0, 1, 2].map((y) => ({ x: 0, y, z: -y }));
  const hex = enumerateChooseLineOptionsForLine(
    createTestGameState({ boardType: 'hex8', numPlayers: 2 }),
    1,
    { positions: hexCells, player: 1, length: 5, direction: { x: 0, y: 1, z: -1 } },
    0
  );
  const view = render(line(hex[2], 'hex8'));
  expect(screen.getByRole('button')).toHaveTextContent('d5–g5');
  const wrapped = [6, 7, 0, 1].map((x) => ({ x, y: 2 }));
  const choice = {
    ...moves[2],
    collapsedMarkers: wrapped,
    formedLines: [
      { positions: [...wrapped, cells[2]], length: 5, player: 1, direction: { x: 1, y: 0 } },
    ],
  };
  view.rerender(line(choice, 'square8'));
  const row = screen.getByRole('button');
  for (const name of ['g6', 'h6', 'a6', 'b6']) expect(row).toHaveTextContent(name);
  expect(row).not.toHaveTextContent(/c6|a6–h6|g6–b6/);
});

it('does not turn the representative square into a choice if the selection is missing or inconsistent', () => {
  const { collapsedMarkers: _cells, ...unknown } = moves[2];
  const rows = [
    unknown,
    { ...unknown, collapsedMarkers: [] },
    { ...unknown, collapsedMarkers: [cells[1], cells[1]] },
    { ...unknown, collapsedMarkers: [cells[1], { x: 9, y: 2 }] },
    { ...unknown, collapsedMarkers: [{ x: 6, y: 6 }, cells[2]] },
    { ...moves[2], player: 2 },
  ].map((move, index) => ({ ...move, id: 'sample-' + index, moveNumber: index + 1 }));
  render(<MoveHistory moves={rows} boardType="square8" notationOptions={bottom} />);
  for (const row of screen.getAllByRole('button')) {
    expect(row).toHaveTextContent(/line/i);
    expect(row.textContent + row.title).not.toMatch(/\b[a-h][1-8]\b|paid|free/i);
  }
});
