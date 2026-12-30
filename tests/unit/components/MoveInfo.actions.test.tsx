import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';
import type { BoardType } from '../../../src/shared/types/game';

function show(
  moveType: string,
  move: ReplayMoveRecord['move'],
  boardType: BoardType | null = 'square8'
) {
  const record: ReplayMoveRecord = {
    moveNumber: 24,
    turnNumber: 4,
    player: 2,
    phase: 'movement',
    moveType,
    move,
    timestamp: null,
    thinkTimeMs: null,
  };
  render(
    <MoveInfo
      move={record}
      moveNumber={24}
      notationOptions={boardType ? { boardType, squareRankFromBottom: true } : undefined}
    />
  );
}

// The two successive jumps in the four-seat lone-seat fixture both cross a5.
it.each([
  ['overtaking_capture', 1, 6, 'a7', 'a2'],
  ['continue_capture_segment', 6, 0, 'a2', 'a8'],
] as const)('identifies the jumped stack in %s', (type, start, end, from, to) => {
  show(type, {
    from: { x: 0, y: start },
    captureTarget: { x: 0, y: 3, z: null },
    to: { x: 0, y: end },
  });
  expect(screen.getByText(from)).toBeVisible();
  expect(screen.getByText('over a5')).toBeVisible();
  expect(screen.getByText(to)).toBeVisible();
});

it('names the jump using the hex board axes', () => {
  show(
    'overtaking_capture',
    { from: { x: 0, y: 0, z: 0 }, captureTarget: { x: 0, y: 1, z: -1 }, to: { x: 0, y: 2, z: -2 } },
    'hex8'
  );
  expect(screen.getByText('e5')).toBeVisible();
  expect(screen.getByText('over f5')).toBeVisible();
  expect(screen.getByText('g5')).toBeVisible();
});

it.each([2, 3])('shows how many rings were placed together (%i)', (placementCount) => {
  show('place_ring', { to: { x: 3, y: 3 }, placementCount });
  expect(screen.getByText(`P2: Place ${placementCount} rings`)).toBeVisible();
  expect(screen.getByText('d5')).toBeVisible();
});

it.each([undefined, 1, 0, 4, '3'])(
  'keeps the ordinary placement label for %p',
  (placementCount) => {
    show('place_ring', { to: { x: 3, y: 3 }, placementCount });
    expect(screen.getByText('P2: Place Ring')).toBeVisible();
  }
);

it.each([undefined, null, { x: '0', y: 3 }, { x: 8, y: 3 }, { x: 0, y: 1.5 }])(
  'keeps the recorded endpoints without inventing a target for %p',
  (captureTarget) => {
    show('overtaking_capture', { from: { x: 0, y: 1 }, to: { x: 0, y: 6 }, captureTarget });
    expect(screen.queryByText(/^over /)).not.toBeInTheDocument();
    expect(screen.getByText('a2')).toBeVisible();
  }
);

it('ignores unrelated fields on a regular slide', () => {
  show('move_stack', {
    from: { x: 0, y: 1 },
    to: { x: 0, y: 6 },
    placementCount: 3,
    captureTarget: { x: 0, y: 3 },
  });
  expect(screen.getByText('P2: Move')).toBeVisible();
  expect(screen.queryByText(/^over /)).not.toBeInTheDocument();
});

it('retains raw cube coordinates when the card has no board notation', () => {
  show(
    'continue_capture_segment',
    {
      from: { x: 0, y: 0, z: 0 },
      captureTarget: { x: 0, y: 1, z: -1 },
      to: { x: 0, y: 2, z: -2 },
    },
    null
  );
  expect(screen.getByText('over (0,1,-1)')).toBeVisible();
});

it('does not project an invalid cube coordinate onto an occupied hex', () => {
  show(
    'overtaking_capture',
    {
      from: { x: 0, y: 0, z: 0 },
      captureTarget: { x: 0, y: 1, z: 1 },
      to: { x: 0, y: 2, z: -2 },
    },
    'hex8'
  );
  expect(screen.queryByText(/^over /)).not.toBeInTheDocument();
});

it.each([1, 6])('omits a jump endpoint recorded as the target on rank %i', (y) => {
  show('overtaking_capture', {
    from: { x: 0, y: 1 },
    to: { x: 0, y: 6 },
    captureTarget: { x: 0, y, z: null },
  });
  expect(screen.getByText('a7')).toBeVisible();
  expect(screen.getByText('a2')).toBeVisible();
  expect(screen.queryByText(/^over /)).toBeNull();
});

it.each([
  { x: 0, y: 2, z: -2 },
  { x: 0, y: 2 },
])('keeps the Hex8 route when the jumped cell repeats the chain jump endpoint %p', (to) => {
  show(
    'continue_capture_segment',
    {
      from: { x: 0, y: 0, z: 0 },
      to,
      captureTarget: { x: 0, y: 2, z: -2 },
    },
    'hex8'
  );
  expect(screen.getByText('e5')).toBeVisible();
  expect(screen.getByText('g5')).toBeVisible();
  expect(screen.queryByText(/^over /)).toBeNull();
});

it('uses the same unknown recorded cell in the replay card as the move list', () => {
  show('move_stack', { from: { x: 0, y: 0 }, to: { x: 0, y: 1, z: 1 } }, 'hex8');
  expect(screen.getByText('e5')).toBeVisible();
  expect(screen.getByText('?')).toBeVisible();
  expect(screen.queryByText('f5')).toBeNull();
});

it('does not show a square placement beyond the last recorded cell', () => {
  show('place_ring', { to: { x: 8, y: 0 } });
  expect(screen.getByText('?')).toBeVisible();
  expect(screen.queryByText('i8')).toBeNull();
});

it('agrees with the list on a recorded cell using legacy axial coordinates', () => {
  show(
    'continue_capture_segment',
    {
      from: { x: 0, y: 0 },
      captureTarget: { x: 0, y: 1 },
      to: { x: 0, y: 2 },
    },
    'hex8'
  );
  expect(screen.getByText('e5')).toBeVisible();
  expect(screen.getByText('over f5')).toBeVisible();
  expect(screen.getByText('g5')).toBeVisible();
});
