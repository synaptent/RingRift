import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { describeRecordedDecision } from '../../../src/client/adapters/decisionHistory';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import { positionToString, type BoardType, type Move } from '../../../src/shared/types/game';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import { enumerateChooseLineOptionsForLine } from '../../../src/shared/engine/aggregates/LineAggregate';
import { lineRange } from '../../../src/client/utils/lineRewardDisplay';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { toEventLogViewModel } from '../../../src/client/adapters/gameViewModels';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import recoveryFixture from '../../fixtures/recovery-line-choices.json';
import {
  addMarker,
  createTestPlayer,
  createTestGameState,
  createTestMove,
} from '../../utils/fixtures';

function marked(intensity = 'primary') {
  const cells = screen
    .getByRole('dialog')
    .querySelectorAll<HTMLButtonElement>('[data-decision-highlight="' + intensity + '"]');
  return Array.from(cells, (cell) => cell.dataset.x + ',' + cell.dataset.y).sort();
}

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
  expect(marked()).toEqual(['1,2', '2,2', '3,2', '4,2']);
  expect(screen.getAllByLabelText(/Selected line/)).toHaveLength(4);
  expect(screen.getByLabelText(/^Cell a6\./)).not.toHaveAccessibleName(/Selected line/);
  fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: '0' } });
  expect(marked()).toEqual([]);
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

function crossing() {
  const game = createTestGameState({
    boardType: 'square8',
    numPlayers: 2,
    currentPhase: 'line_processing',
    currentPlayer: 1,
  });
  for (let i = 0; i < 4; i++) {
    for (const position of [
      { x: i, y: 0 },
      { x: 0, y: i },
    ]) {
      game.board.markers.set(position.x + ',' + position.y, {
        position,
        player: 1,
        type: 'regular',
      });
    }
  }
  const exact = getValidMoves(game).filter((move) => move.type === 'process_line');
  expect(exact).toHaveLength(2);
  expect(exact[0].to).toEqual(exact[1].to);
  return { game, exact };
}

it('distinguishes exact lines that start on the same marker in the list and event log', () => {
  const { game, exact } = crossing();
  render(<MoveHistory moves={exact} boardType="square8" notationOptions={bottom} />);
  const labels = screen.getAllByRole('button').map((row) => row.textContent);
  const entries = exact.map((move) => {
    const after = processTurn(game, move).nextState;
    const line = move.formedLines?.[0];
    if (!line) throw new Error('No recorded line');
    for (const { x, y } of line.positions)
      expect(after.board.collapsedSpaces.get(x + ',' + y)).toBe(1);
    const history = [createHistoryEntry(game, after, move)];
    return toEventLogViewModel(history, [], null, bottom).entries[0].text;
  });
  for (const parts of [labels, entries]) {
    expect(parts).toEqual(
      expect.arrayContaining([expect.stringContaining('a8–d8'), expect.stringContaining('a8–a5')])
    );
  }
});

it('shows the exact line in review and the matching card without inventing a payment', async () => {
  const { game, exact } = crossing();
  const down = exact.find((move) => move.formedLines?.[0].positions.every((pos) => pos.x === 0));
  if (!down) throw new Error('Missing column');
  const row: ReplayMoveRecord = {
    moveNumber: down.moveNumber,
    turnNumber: 1,
    player: 1,
    phase: 'line_processing',
    moveType: down.type,
    move: { to: down.to },
    timestamp: null,
    thinkTimeMs: 92,
  };
  const card = (move: Move) => (
    <MoveInfo move={row} moveNumber={row.moveNumber} recordedMove={move} notationOptions={bottom} />
  );
  const after = processTurn(game, down).nextState;
  const view = render(card(down));
  expect(view.container).toHaveTextContent('a8–a5');
  expect(view.container).not.toHaveTextContent(/cost|paid|ring|free/i);
  view.rerender(card({ ...down, moveNumber: down.moveNumber + 1 }));
  expect(view.container).not.toHaveTextContent(/a8|a5/);
  view.unmount();
  render(
    <GameReviewDialog
      load={async () => ({
        moves: [down],
        boardAt: (step) => (step === 1 ? after.board : game.board),
      })}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  expect(await screen.findByTestId('review-step')).toHaveTextContent('a8–a5');
  expect(marked()).toEqual(['0,0', '0,1', '0,2', '0,3']);
});

it('keeps the offered joined-edge cells in an exact line and all eight parts of a full lap', () => {
  for (const xs of [
    [6, 7, 0, 1],
    [0, 1, 2, 3, 4, 5, 6, 7],
  ]) {
    const game = createTestGameState({
      boardType: 'square8',
      numPlayers: 2,
      currentPhase: 'line_processing',
      currentPlayer: 1,
    });
    game.board.edges = 'joined';
    for (const x of xs)
      game.board.markers.set(x + ',2', { position: { x, y: 2 }, player: 1, type: 'regular' });
    const choices = getValidMoves(game).filter(
      (m) => m.type === 'process_line' || m.type === 'choose_line_option'
    );
    expect(choices).toHaveLength(xs.length === 4 ? 1 : 9);
    const descriptions = choices.map((move) => {
      const positions = move.collapsedMarkers ?? move.formedLines?.[0]?.positions;
      if (!positions?.length) throw new Error('Missing line geometry');
      const description = describeRecordedDecision(move, bottom);
      expect(description).toContain(lineRange(positions, 'square8'));
      return description;
    });
    expect(new Set(descriptions).size).toBe(choices.length);
    expect(descriptions.some((label) => label?.includes('g6, h6, a6, b6'))).toBe(true);
  }
});

it('keeps both free recovery choices distinct in review even when the ends of the slide match', async () => {
  const slide = {
    ...createTestMove(1),
    type: 'recovery_slide' as const,
    from: { x: 2, y: 2 },
    to: { x: 3, y: 3 },
    recoveryMode: 'line' as const,
    recoveryOption: 2 as const,
    extractionStacks: [],
  };
  const column = [1, 2, 3, 4, 5].map((y) => ({ x: 3, y }));
  const first = { ...slide, collapsePositions: column.slice(0, 4) };
  const last = { ...slide, collapsePositions: column.slice(1) };
  expect(describeRecordedDecision(first, bottom)).toMatch(/c6 to d5.*free segment d7–d4/);
  expect(describeRecordedDecision(last, bottom)).toMatch(/c6 to d5.*free segment d6–d3/);
  expect(
    describeRecordedDecision(last, { boardType: 'square8', squareRankFromBottom: false })
  ).toContain('d3–d6');
  render(
    <GameReviewDialog
      load={async () => ({ moves: [last], boardAt: () => state.board })}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  const text = await screen.findByTestId('review-step');
  expect(text).toHaveTextContent(/c6 to d5.*free segment d6–d3/);
  expect(marked()).toEqual(['3,2', '3,3', '3,4', '3,5']);
  expect(marked('secondary')).toEqual(['2,2']);
  expect(text).not.toHaveTextContent(/paid|gave up|buried/);
});

// These are the engine's crossing recovery fixtures. A path and even
// its stack payment can leave multiple different legal outcomes.
it.each(recoveryFixture.cases)('distinguishes every recorded recovery in $name', (c) => {
  const at = ([x, y, z]: number[]) => (z === undefined ? { x, y } : { x, y, z });
  const boardType = c.board as BoardType;
  const game = createTestGameState({
    boardType,
    currentPlayer: 1,
    currentPhase: 'movement',
    players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 5 })],
  });
  const stack = at(c.stack);
  game.board.stacks.set(positionToString(stack), {
    position: stack,
    rings: [2, 1],
    stackHeight: 2,
    capHeight: 1,
    controllingPlayer: 2,
  });
  for (const p of [c.from, ...c.lines.flat()]) {
    if (String(p) !== String(c.to)) addMarker(game.board, at(p), 1);
  }
  const choices = getValidMoves(game).filter(
    (m) =>
      m.type === 'recovery_slide' &&
      m.from &&
      positionToString(m.from) === String(c.from) &&
      positionToString(m.to) === String(c.to)
  );
  expect(choices).toHaveLength(c.choices.length);
  const options = { boardType, squareRankFromBottom: true };
  const view = render(
    <MoveHistory moves={choices} boardType={boardType} notationOptions={options} />
  );
  const rows = screen.getAllByRole('button');
  const labels = choices.map((move, i) => {
    const after = processTurn(game, move, {
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
    }).nextState;
    const entry = createHistoryEntry(game, after, move);
    const sentence = toEventLogViewModel([entry], [], null, options).entries[0].text;
    const collapse = move.collapsePositions;
    if (!collapse) throw new Error('Missing collapse');
    expect([...after.board.collapsedSpaces.keys()].sort()).toEqual(
      collapse.map(positionToString).sort()
    );
    const range = lineRange(collapse, boardType);
    expect(rows[i]).toHaveTextContent(range);
    expect(rows[i].title).toContain(range);
    expect(sentence).toContain(range);
    if (move.recoveryOption === 2) expect(sentence).not.toMatch(/gave up|buried/);
    else expect(sentence).toContain('gave up 1 buried ring');
    return sentence;
  });
  expect(new Set(labels).size).toBe(choices.length);
  view.unmount();
});

it('does not announce live capture targets or highlight a stale representative during review', async () => {
  const path = {
    ...createTestMove(1),
    type: 'move_stack' as const,
    from: { x: 0, y: 1 },
    to: { x: 4, y: 1 },
  };
  const { collapsedMarkers: _absent, ...unknown } = moves[2];
  render(
    <GameReviewDialog
      load={async () => ({ moves: [path, unknown], boardAt: () => state.board })}
      offline
      onBack={jest.fn()}
    />
  );
  const scrubber = await screen.findByLabelText('Move scrubber');
  fireEvent.change(scrubber, { target: { value: '1' } });
  expect(marked()).toEqual(['4,1']);
  expect(marked('secondary')).toEqual(['0,1']);
  expect(
    screen.queryByLabelText(/Capture landing|Capture target stack|valid move target/i)
  ).toBeNull();
  fireEvent.change(scrubber, { target: { value: '2' } });
  expect(marked()).toEqual([]);
  expect(marked('secondary')).toEqual([]);
});

it('clears a broken recorded marker run from both the caption and the review board', async () => {
  const broken = { ...moves[2], collapsedMarkers: cells.filter(({ x }) => x !== 2) };
  render(
    <GameReviewDialog
      load={async () => ({ moves: [moves[2], broken], boardAt: () => state.board })}
      offline
      onBack={jest.fn()}
    />
  );
  const scrubber = await screen.findByLabelText('Move scrubber');
  fireEvent.change(scrubber, { target: { value: '1' } });
  expect(marked()).toHaveLength(4);
  fireEvent.change(scrubber, { target: { value: '2' } });
  expect(marked()).toEqual([]);
  const caption = screen.getByTestId('review-step');
  expect(caption).toHaveTextContent(/line/i);
  expect(caption).not.toHaveTextContent(/\b[a-e]6\b/);
});

it('checks a recorded marker run against the board axes and the shortest multiplayer line', () => {
  const row = [-1, 0, 1].map((x) => ({ x, y: 0, z: -x }));
  const bent = [-1, 0, 1].map((x) => ({ x, y: x, z: -2 * x }));
  const { formedLines: _line, ...choice } = moves[2];
  const hex = (collapsedMarkers: typeof row) =>
    describeRecordedDecision({ ...choice, collapsedMarkers }, { boardType: 'hex8' });
  expect(hex([row[1], row[0], row[2]])).toMatch(/chose .+ for the line/);
  expect(hex(bent)).toBe('chose how to score a line');
  const short = { ...choice, collapsedMarkers: cells.slice(0, 3) };
  expect(describeRecordedDecision(short, bottom)).toContain('a6–c6');
  expect(describeRecordedDecision(short, { boardType: 'square19' })).toBe(
    'chose how to score a line'
  );
});

it('falls back to the slide and its payer when recovery geometry has a gap', async () => {
  const move: Move = {
    ...createTestMove(1),
    type: 'recovery_slide',
    from: { x: 2, y: 2 },
    to: { x: 3, y: 3 },
    recoveryMode: 'line',
    recoveryOption: 1,
    extractionStacks: ['7,7'],
    collapsePositions: [1, 3, 4, 5].map((y) => ({ x: 3, y })),
  };
  render(
    <GameReviewDialog
      load={async () => ({ moves: [move], boardAt: () => state.board })}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  const caption = await screen.findByTestId('review-step');
  expect(caption).toHaveTextContent(/c6 to d5.*gave up 1 buried ring from h1/);
  expect(marked('secondary')).toEqual(['2,2', '7,7']);
  expect(marked()).toEqual(['3,3']);
  expect(caption).not.toHaveTextContent(/line|d7|d4|d3/);
  expect(screen.queryByLabelText(/Selected line/)).toBeNull();
});

it('checks recovery geometry on Hex8 and preserves joined Square8 segments', () => {
  const free: Move = {
    ...createTestMove(1),
    type: 'recovery_slide',
    from: { x: 0, y: -1, z: 1 },
    to: { x: 0, y: 0, z: 0 },
    recoveryMode: 'line',
    recoveryOption: 2,
    extractionStacks: [],
  };
  const hex = (collapsePositions: NonNullable<Move['collapsePositions']>) =>
    describeRecordedDecision({ ...free, collapsePositions }, { boardType: 'hex8' });
  expect(hex([-1, 0, 1].map((x) => ({ x, y: x, z: -2 * x })))).not.toMatch(/free segment/);
  expect(hex([0, -1, 1].map((x) => ({ x, y: 0, z: -x })))).toMatch(/free segment/);
  const joined = {
    ...free,
    from: { x: 0, y: 1 },
    to: { x: 0, y: 2 },
    collapsePositions: [6, 7, 0, 1].map((x) => ({ x, y: 2 })),
  };
  expect(describeRecordedDecision(joined, bottom)).toContain('free segment g6, h6, a6, b6');
});
