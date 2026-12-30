import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import { gameApi } from '../../../src/client/services/api';
import type { BoardType } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState } from '../../utils/fixtures';
import hosted from '../../fixtures/hosted-recovery-712.json';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn() },
}));

async function history(
  boardType: BoardType,
  data: Record<string, unknown>[],
  rowType = 'move_stack',
  joined = false
) {
  const roomState = createTestGameState({ boardType, board: createTestBoard(boardType) });
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: roomState.id,
    totalMoves: data.length,
    ...(joined && { rulesOptions: { swapRuleEnabled: false, boardEdges: 'joined' as const } }),
    moves: data.map((payload, i) => ({
      playerId: 'p2',
      playerName: 'Second',
      moveNumber: i + 1,
      moveType: rowType,
      moveData: { player: 2, ...payload, moveNumber: i + 1 },
      timestamp: hosted.startedAt,
    })),
  });
  render(<GameHistoryPanel gameId={roomState.id} roomState={roomState} boardType={boardType} />);
  return screen.findAllByRole('button', { name: /Second/ });
}

it('names the actual forced loss, recovery and strike in the room history without opening raw data', async () => {
  const [loss, slide, strike] = await history(
    'square8',
    [131, 137, 153].map((n) => hosted.moves[n - 1])
  );
  expect(loss).toHaveTextContent(/b7.*Forced loss of 4 rings/);
  expect(slide).toHaveTextContent(/d6→c6.*Pay 1 from a1/);
  expect(strike).toHaveAccessibleName(/Strike a2→a1.*Pay 1 from d8/);
  expect(strike).not.toHaveTextContent('from a2 to a1');
  expect(strike).toHaveAttribute('aria-expanded', 'false');
  fireEvent.click(strike);
  expect(screen.getByText(/"stack_strike"/)).toHaveTextContent('"3,0"');
});

const hit = {
  type: 'recovery_slide',
  recoveryMode: 'stack_strike',
  from: { x: -3, y: 4, z: -1 },
  to: { x: -4, y: 4, z: 0 },
};

it('distinguishes otherwise identical Hex8 strikes and never chooses a payer from alternatives', async () => {
  const rows = await history(
    'hex8',
    [['-2,3,-1'], ['1,1,-2'], ['-3,0,3'], ['-2,3,-1', '1,1,-2'], ['1,1,1']].map(
      (extractionStacks) => ({ ...hit, extractionStacks })
    )
  );
  for (const [n, cell] of ['h7', 'f4', 'e8'].entries()) {
    expect(rows[n]).toHaveAccessibleName(new RegExp('Strike i8→i9.*Pay 1 from ' + cell));
  }
  for (const row of rows.slice(3)) {
    expect(row).toHaveTextContent('Strike i8→i9');
    expect(row).not.toHaveTextContent(/Pay|h7|f4/);
  }
});

it('does not charge for a free segment or credit a whole stack on ambiguous evidence', async () => {
  const to = { x: 1, y: 1, z: null };
  const cap = {
    type: 'forced_elimination',
    to,
    eliminationFromStack: { position: to, capHeight: 2, totalHeight: 5 },
  };
  const [free, paid, wrongSeat, wrongCount] = await history('square8', [
    {
      type: 'recovery_slide',
      from: { x: 3, y: 2, z: null },
      to: { x: 2, y: 2, z: null },
      recoveryOption: 2,
      recoveryMode: 'line',
      extractionStacks: [],
    },
    cap,
    { ...cap, eliminatedRings: [{ player: 1, count: 2 }] },
    { ...cap, eliminatedRings: [{ player: 2, count: 5 }] },
  ]);
  expect(free).toHaveTextContent(/d6→c6.*Free segment/);
  expect(free).not.toHaveTextContent(/Pay/);
  expect(paid).toHaveTextContent(/b7.*Forced loss of 2 rings/);
  for (const row of [wrongSeat, wrongCount]) {
    expect(row).toHaveTextContent(/b7.*Forced cap loss/);
    expect(row).not.toHaveTextContent(/\d+ rings/);
  }
});

it('does not infer a payment when malformed details are still available to inspect', async () => {
  const [wrongCount, wrongStack, wrongSeat] = await history('square8', [
    {
      type: 'forced_elimination',
      to: { x: 1, y: 1 },
      eliminatedRings: [{ player: 2, count: '4' }],
    },
    { type: 'recovery_slide', from: { x: 0, y: 6 }, to: { x: 0, y: 7 }, extractionStacks: [42] },
    {
      type: 'forced_elimination',
      player: 5,
      to: { x: 1, y: 1 },
      eliminatedRings: [{ player: 5, count: 4 }],
    },
  ]);
  for (const row of [wrongCount, wrongStack, wrongSeat]) {
    expect(row).not.toHaveTextContent(/4 rings|Pay 1/);
  }
  fireEvent.click(wrongCount);
  expect(screen.getByText(/"eliminatedRings"/)).toHaveTextContent('"count": "4"');
});

it('distinguishes the selected line cells from the representative in raw room history', async () => {
  const positions = [0, 1, 2, 3, 4].map((x) => ({ x, y: 2, z: null }));
  const step = {
    type: 'choose_line_option',
    to: positions[0],
    formedLines: [{ player: 2, length: 5, positions, direction: { x: 1, y: 0 } }],
  };
  const [full, end, missing, malformed] = await history('square8', [
    { ...step, collapsedMarkers: positions },
    { ...step, collapsedMarkers: positions.slice(1) },
    step,
    { ...step, collapsedMarkers: [null] },
  ]);
  expect(full).toHaveAccessibleName(/a6–e6/);
  expect(end).toHaveAccessibleName(/b6–e6/);
  expect(end).not.toHaveTextContent('a6');
  for (const row of [missing, malformed]) {
    expect(row).toHaveTextContent(/Line/);
    expect(row).not.toHaveTextContent(/a6|b6|e6/);
  }
});

it('shows a recorded exact line in room history but never its representative alone', async () => {
  const positions = [0, 1, 2, 3].map((x) => ({ x, y: 2, z: null }));
  const formed = { player: 2, length: 4, positions, direction: { x: 1, y: 0 } };
  const step = { type: 'process_line', to: positions[0] };
  const [valid, ...incomplete] = await history('square8', [
    { ...step, formedLines: [formed] },
    step,
    { ...step, formedLines: [formed, formed] },
    { ...step, formedLines: [{ ...formed, player: 1 }] },
    { ...step, formedLines: [formed], collapsedMarkers: positions.slice(1) },
    {
      ...step,
      formedLines: [{ ...formed, positions: [positions[0], positions[0], ...positions.slice(2)] }],
    },
  ]);
  expect(valid).toHaveAccessibleName(/a6–d6/);
  for (const row of incomplete) {
    expect(row).toHaveTextContent(/Line/);
    expect(row).not.toHaveTextContent(/a6|b6|d6/);
  }
});

it('names a Hex8 area in raw room history only with one consistent recorded region', async () => {
  const first = { x: -2, y: 3, z: -1 };
  const second = { x: -2, y: 2, z: 0 };
  const step = { type: 'choose_territory_option', to: first };
  const region = { spaces: [second, first], isDisconnected: true, controllingPlayer: 1 };
  const [valid, ...unknown] = await history('hex8', [
    { ...step, disconnectedRegions: [region] },
    step,
    { ...step, disconnectedRegions: [region, region] },
    { ...step, disconnectedRegions: [{ ...region, spaces: [second] }] },
    { ...step, disconnectedRegions: [{ ...region, spaces: [first, first] }] },
    { ...step, disconnectedRegions: [{ ...region, isDisconnected: false }] },
    { ...step, disconnectedRegions: [{ ...region, controllingPlayer: 0 }] },
    { type: step.type, disconnectedRegions: [region] },
    { ...step, disconnectedRegions: [{ ...region, spaces: [first, { x: 2, y: 2, z: 2 }] }] },
    { ...step, disconnectedRegions: [{ ...region, spaces: [first, null] }] },
  ]);
  expect(valid).toHaveAccessibleName(/Territory.*h7.*2 spaces/);
  for (const row of unknown) {
    expect(row).toHaveTextContent(/Territory/);
    expect(row).not.toHaveTextContent(/h7|spaces|\bto\b/);
  }
});

it('shows the recovery line independently of the path and payment in room history', async () => {
  const at = (x: number, y: number) => ({ x, y, z: null });
  const slide = {
    type: 'recovery_slide',
    from: at(2, 2),
    to: at(3, 3),
    recoveryMode: 'line',
    recoveryOption: 1,
    extractionStacks: ['7,7'],
  };
  const row = [1, 2, 3, 4].map((x) => at(x, 3));
  const col = [1, 2, 3, 4, 5].map((y) => at(3, y));
  const free = { ...slide, recoveryOption: 2, extractionStacks: [] };
  const [paid, other, first, last, ...unknown] = await history('square8', [
    { ...slide, collapsePositions: row },
    { ...slide, collapsePositions: col },
    { ...free, collapsePositions: col.slice(0, 4) },
    { ...free, collapsePositions: col.slice(1).reverse() },
    slide,
    { ...slide, collapsePositions: [...row, row[0]] },
    { ...slide, collapsePositions: row.filter((p) => p.x !== 3) },
    { ...slide, collapsePositions: [null, ...row] },
    { ...slide, collapsePositions: [at(8, 3), ...row] },
    { ...slide, collapsePositions: row, recoveryMode: 'fallback' },
    { ...slide, collapsePositions: row, recoveryMode: 'stack_strike' },
  ]);
  expect(paid).toHaveAccessibleName(/c6→d5.*Line b5–e5.*Pay 1 from h1/);
  expect(other).toHaveAccessibleName(/c6→d5.*Line d7–d3.*Pay 1 from h1/);
  expect(first).toHaveAccessibleName(/c6→d5.*Free segment d7–d4/);
  expect(last).toHaveAccessibleName(/c6→d5.*Free segment d6–d3/);
  for (const item of unknown) {
    expect(item).toHaveTextContent('Pay 1 from h1');
    expect(item).not.toHaveTextContent(/Line|segment|–/);
  }
});

it('hides conflicting payment labels without changing the original room details', async () => {
  const to = { x: 3, y: 3, z: null };
  const source = { position: to, capHeight: 3, totalHeight: 4 };
  const step = { type: 'eliminate_rings_from_stack', to, eliminationFromStack: source };
  const single = { ...step, eliminatedRings: [{ player: 2, count: 1 }] };
  const triple = { ...step, eliminatedRings: [{ player: 2, count: 3 }] };
  const [line, recovery, cap, legacy, ...conflicts] = await history('square8', [
    { ...single, eliminationContext: 'line' },
    { ...single, eliminationContext: 'recovery' },
    { ...triple, eliminationContext: 'territory' },
    { ...triple, eliminationContext: null, eliminationFromStack: null },
    { ...triple, eliminationContext: 'line' },
    { ...triple, eliminationContext: 'recovery' },
    { ...single, eliminationContext: 'territory' },
    {
      ...single,
      eliminationContext: 'line',
      eliminationFromStack: { ...source, position: { x: 0, y: 0 } },
    },
    {
      ...triple,
      eliminationContext: 'territory',
      eliminationFromStack: { ...source, totalHeight: 2 },
    },
  ]);
  for (const row of conflicts) expect(row).toHaveAccessibleName(/Remove rings/);
  for (const row of [line, recovery]) expect(row).toHaveAccessibleName(/Remove 1 ring\b/);
  for (const row of [cap, legacy]) expect(row).toHaveAccessibleName(/Remove 3 rings/);
  fireEvent.click(conflicts[0]);
  expect(screen.getByText(/"eliminationContext"/)).toHaveTextContent('"count": 3');
});

it('recognizes matching axial and cube cells on a Hex8 cap payment', async () => {
  const entry = {
    type: 'eliminate_rings_from_stack',
    to: { x: -2, y: 3, z: -1 },
    eliminationContext: 'territory',
    eliminatedRings: [{ player: 2, count: 2 }],
  };
  const [match, other] = await history(
    'hex8',
    [3, 2].map((y) => ({
      ...entry,
      eliminationFromStack: { position: { x: -2, y }, capHeight: 2, totalHeight: 3 },
    }))
  );
  expect(match).toHaveAccessibleName(/Remove 2 rings at h7/);
  expect(other).toHaveAccessibleName(/Remove rings at h7/);
});

it('shows legacy room choices inside coarse move rows without changing the stored actions', async () => {
  const cells = [0, 1, 2, 3].map((x) => ({ x, y: 2, z: null }));
  const line = { type: 'choose_line_reward', to: cells[0] };
  const area = { type: 'process_territory_region', to: cells[1] };
  const region = { spaces: cells.slice(1), controllingPlayer: 1, isDisconnected: true };
  const [scored, claimed, missing, conflict] = await history('square8', [
    { ...line, collapsedMarkers: cells },
    { ...area, disconnectedRegions: [region] },
    line,
    { ...area, disconnectedRegions: [{ ...region, spaces: [cells[0]] }] },
  ]);
  expect(scored).toHaveAccessibleName(/Line a6–d6 \(legacy\)/);
  expect(claimed).toHaveAccessibleName(/Territory · b6 \(3 spaces\) \(legacy\)/);
  expect(missing).toHaveAccessibleName(/Line Reward \(legacy\)/);
  expect(conflict).toHaveAccessibleName(/Claim Territory \(legacy\)/);
  for (const row of [missing, conflict]) expect(row).not.toHaveTextContent(/a6|b6|\bto\b/);
  fireEvent.click(claimed);
  expect(screen.getByText(/"process_territory_region"/)).not.toHaveTextContent(
    'choose_territory_option'
  );
});

it('does not present anchors as destinations for legacy room choices from the row type', async () => {
  const to = { x: -2, y: 3, z: -1 };
  const region = { spaces: [to], controllingPlayer: 2, isDisconnected: true };
  const [recorded, incomplete, invalid] = await history(
    'hex8',
    [
      { to, disconnectedRegions: [region] },
      { to },
      { type: null, to, disconnectedRegions: [region] },
    ],
    'process_territory_region'
  );
  expect(recorded).toHaveAccessibleName(/Territory · h7 \(1 space\) \(legacy\)/);
  for (const row of [incomplete, invalid]) {
    expect(row).toHaveAccessibleName(/Claim Territory \(legacy\)/);
    expect(row).not.toHaveTextContent(/h7|\bto\b|space/);
  }
});

it('names a recorded marker run without needing a full line, never stray markers', async () => {
  const positions = [0, 1, 2, 3, 4].map((x) => ({ x, y: 2, z: null }));
  const step = { type: 'choose_line_reward', to: positions[0] };
  const [valid, ...partial] = await history('square8', [
    { ...step, collapsedMarkers: positions.slice(1).reverse() },
    { ...step, collapsedMarkers: positions.slice(0, 1) },
    { ...step, collapsedMarkers: positions.slice(1, 3) },
    { ...step, collapsedMarkers: positions.filter(({ x }) => x !== 2) },
    {
      ...step,
      collapsedMarkers: positions.slice(0, 4),
      formedLines: [
        {
          player: 2,
          length: 5,
          direction: { x: 1, y: 0 },
          positions: [...positions.slice(0, 4), { x: 6, y: 2, z: null }],
        },
      ],
    },
  ]);
  expect(valid).toHaveAccessibleName(/Line b6–e6 \(legacy\)/);
  for (const row of partial) {
    expect(row).toHaveAccessibleName(/Line Reward \(legacy\)/);
    expect(row).not.toHaveTextContent(/\b[a-e]6\b/);
  }
});

it('keeps price and route when the recorded recovery geometry is incomplete', async () => {
  const slide = {
    type: 'recovery_slide',
    from: { x: 2, y: 2, z: null },
    to: { x: 3, y: 3, z: null },
    recoveryMode: 'line',
    recoveryOption: 1,
    extractionStacks: ['7,7'],
  };
  const column = [1, 2, 3, 4, 5].map((y) => ({ x: 3, y, z: null }));
  const free = { ...slide, recoveryOption: 2, extractionStacks: [] };
  const [paid, gap, long, valid] = await history('square8', [
    { ...slide, collapsePositions: column },
    { ...slide, collapsePositions: column.filter(({ y }) => y !== 2) },
    { ...free, collapsePositions: column },
    { ...free, collapsePositions: column.slice(1).reverse() },
  ]);
  expect(paid).toHaveAccessibleName(/Line d7–d3.*Pay 1 from h1/);
  expect(gap).toHaveAccessibleName(/c6→d5.*Pay 1 from h1/);
  expect(gap).not.toHaveTextContent(/Line|d7|d4|d3/);
  expect(long).toHaveAccessibleName(/c6→d5.*Free segment/);
  expect(long).not.toHaveTextContent(/d7|d3|Pay/);
  expect(valid).toHaveAccessibleName(/Free segment d6–d3/);
});

it('keeps both ends in the room row when a jump endpoint was recorded as the target', async () => {
  const from = { x: 0, y: 1 };
  const to = { x: 0, y: 6, z: null };
  const jump = { type: 'overtaking_capture', from, to };
  const chain = { type: 'continue_capture_segment', from: to, to: from };
  const [badStart, badEnd, first, second] = await history('square8', [
    { ...jump, captureTarget: { ...from, z: null } },
    { ...chain, captureTarget: { ...from } },
    { ...jump, captureTarget: { x: 0, y: 3 } },
    { ...chain, captureTarget: { x: 0, y: 3 } },
  ]);
  expect(first).toHaveTextContent('from a7 over a5 to a2');
  expect(second).toHaveTextContent('from a2 over a5 to a7');
  expect(badStart).toHaveTextContent('from a7 to a2');
  expect(badEnd).toHaveTextContent('from a2 to a7');
  fireEvent.click(badStart);
  expect(screen.getByText(/"captureTarget"/)).toBeInTheDocument();
});

it.each([
  ['square8', 'move_stack', 'from f5 to c5'],
  ['square8', 'overtaking_capture', 'from f5 over d5 to c5'],
  ['hex8', 'continue_capture_segment', 'from e3 over e5 to e6'],
] as const)('names which ring stayed on the same %s %s path', async (board, type, path) => {
  const at = (x: number) => (board === 'hex8' ? { x, y: 0, z: -x } : { x: x + 3, y: 3, z: null });
  const step = {
    type,
    from: at(2),
    to: at(-1),
    ...(type !== 'move_stack' && { captureTarget: at(0) }),
  };
  const [top, bottom, ordinary] = await history(board, [
    { ...step, leaves: 'top' },
    { ...step, leaves: 'bottom' },
    step,
  ]);
  expect(top).toHaveAccessibleName(new RegExp(path + '.*Left the top ring behind'));
  expect(bottom).toHaveAccessibleName(new RegExp(path + '.*Left the bottom ring behind'));
  expect(ordinary).not.toHaveTextContent(/ring behind/);
  fireEvent.click(bottom);
  expect(screen.getByText(/"leaves"/)).toHaveTextContent('"leaves": "bottom"');
});

it('omits the recorded ring choice on partial routes, unrelated rows and unknown values', async () => {
  const step = { type: 'move_stack', from: { x: 2, y: 3 }, to: { x: 6, y: 3 }, leaves: 'top' };
  const rows = await history('square8', [
    { ...step, type: 'place_ring' },
    { ...step, type: 'no_line_action' },
    { ...step, leaves: 'all' },
    { ...step, leaves: null },
    { ...step, from: null },
    { ...step, type: 'overtaking_capture', to: { x: 9, y: 3 } },
    { ...step, type: 'continue_capture_segment', to: step.from },
  ]);
  expect(rows).toHaveLength(7);
  for (const row of rows) expect(row).not.toHaveTextContent(/ring behind/);
});

it('shows the recorded joined route in room history without inferring intermediate cells', async () => {
  const step = { type: 'move_stack', from: { x: 0, y: 0 }, to: { x: 4, y: 0 } };
  const west = { x: -1, y: 0, z: null };
  const [left, right, ...other] = await history(
    'square8',
    [
      { ...step, direction: west },
      { ...step, direction: { x: 1, y: 0 } },
      step,
      { ...step, direction: { x: 0, y: 1 } },
      { ...step, direction: { x: '1', y: 0 } },
      { ...step, direction: west, to: { x: 7, y: 0 } },
      { ...step, direction: west, type: 'overtaking_capture', captureTarget: { x: 6, y: 0 } },
    ],
    'move_stack',
    true
  );
  expect(left).toHaveAccessibleName(/from a8 via h8 to e8/);
  expect(right).toHaveAccessibleName(/from a8 via b8 to e8/);
  expect(other).toHaveLength(5);
  for (const row of other) expect(row).not.toHaveTextContent(/via/);
  expect(other[4]).toHaveTextContent('from a8 over g8 to e8');
});

it('does not treat an ordinary move as a recorded joined route', async () => {
  const [row] = await history('square8', [
    { type: 'move_stack', from: { x: 0, y: 0 }, to: { x: 4, y: 0 }, direction: { x: -1, y: 0 } },
  ]);
  expect(row).toHaveTextContent('from a8 to e8');
  expect(row).not.toHaveTextContent('via');
});

it('keeps an axial recorded cell in the room history but rejects a contradictory third coordinate', async () => {
  const from = { x: 0, y: 0 };
  const to = { x: 0, y: 2, z: null };
  const jump = { type: 'overtaking_capture', from, to };
  const [placed, jumped, invalid] = await history('hex8', [
    { type: 'place_ring', to: from },
    { ...jump, captureTarget: { x: 0, y: 1 } },
    { ...jump, captureTarget: { x: 0, y: 1, z: 1 } },
  ]);
  expect(placed).toHaveTextContent('to e5');
  expect(jumped).toHaveAccessibleName(/from e5 over f5 to g5/);
  expect(invalid).toHaveTextContent('from e5 to g5');
  expect(invalid).not.toHaveTextContent('over');
});
