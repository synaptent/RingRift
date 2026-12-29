import '@testing-library/jest-dom';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { BackendGameTools } from '../../../src/client/components/backend/BackendGameTools';
import { gameApi } from '../../../src/client/services/api';
import type { BoardType } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn() },
}));

async function openHistory(boardType: BoardType, moves: Record<string, unknown>[]) {
  const gameState = createTestGameState({ boardType, board: createTestBoard(boardType) });
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: gameState.id,
    totalMoves: moves.length,
    moves: moves.map((moveData, i) => ({
      playerId: 'p2',
      playerName: 'Second',
      moveNumber: i + 1,
      // Older imports group different actions under one category.
      moveType: 'move_stack',
      moveData: { player: 2, ...moveData },
      timestamp: '2026-01-01T00:00:00Z',
    })),
  });
  render(
    <BackendGameTools
      open
      onToggle={jest.fn()}
      gameId={gameState.id}
      gameState={gameState}
      victoryState={null}
      pointsGoal={undefined}
      ringGoal={18}
      territoryGoal={32}
      boardOptions={[]}
      eventLog={{ entries: [], hasContent: false }}
      showTechnicalNotes={false}
      onToggleTechnicalNotes={jest.fn()}
      evaluationHistory={null}
    />
  );
  fireEvent.click(screen.getByRole('button', { name: /every move, with times/i }));
  const list = within(screen.getByRole('region', { name: 'Move history' }));
  await list.findByText('1.');
  return list;
}

it.each([
  ['square8', { x: 3, y: 3, z: null }, 'd5'],
  ['square19', { x: 8, y: 0 }, 'i19'],
  ['hex8', { x: 0, y: 1, z: -1 }, 'f5'],
  ['hexagonal', { x: 0, y: 1, z: -1 }, 'n13'],
] as const)('identifies the board cell and quantity for %s', async (board, to, cell) => {
  const list = await openHistory(board, [{ type: 'place_ring', to, placementCount: 3 }]);
  expect(list.getByText(`to ${cell}`)).toBeVisible();
  expect(list.getByText('Place 3 rings')).toBeVisible();
});

it('shows both jumps over the same stack in opposite directions', async () => {
  const from = { x: 0, y: 1 };
  const to = { x: 0, y: 6 };
  const captureTarget = { x: 0, y: 3 };
  const list = await openHistory('square8', [
    { type: 'overtaking_capture', from, to, captureTarget },
    { type: 'continue_capture_segment', from: to, to: { x: 0, y: 0 }, captureTarget },
  ]);
  expect(list.getByText('from a7 over a5 to a2')).toBeVisible();
  expect(list.getByText('from a2 over a5 to a8')).toBeVisible();
});

it('distinguishes a single ring payment from a whole cap and ignores a different payer', async () => {
  const list = await openHistory('square8', [
    {
      type: 'eliminate_rings_from_stack',
      to: { x: 3, y: 3 },
      eliminatedRings: [{ player: 2, count: 1 }],
    },
    {
      type: 'eliminate_rings_from_stack',
      to: { x: 7, y: 1 },
      eliminatedRings: [{ player: 2, count: 3 }],
    },
    {
      type: 'eliminate_rings_from_stack',
      to: { x: 4, y: 0 },
      eliminatedRings: [{ player: 1, count: 5 }],
    },
  ]);
  expect(list.getByRole('button', { name: /Remove 1 ring at d5/ })).toBeVisible();
  expect(list.getByRole('button', { name: /Remove 3 rings at h7/ })).toBeVisible();
  expect(list.getByRole('button', { name: /Remove rings at e8/ })).toBeVisible();
});

it('keeps a valid row when optional details are malformed and hides pass placeholders', async () => {
  const list = await openHistory('square8', [
    {
      type: 'overtaking_capture',
      from: { x: 0, y: 1 },
      to: { x: 0, y: 6 },
      captureTarget: { x: 10, y: 3 },
    },
    { type: 'place_ring', to: { x: 2, y: 2 }, placementCount: '3' },
    { type: 'skip_placement', to: { x: 0, y: 0 } },
  ]);
  expect(list.getByText('from a7 to a2')).toBeVisible();
  expect(list.getByText('Place Ring')).toBeVisible();
  expect(list.getByText('Pass')).toBeVisible();
  expect(list.queryByText(/a8|over|3 rings/)).toBeNull();
});

it.each(
  [
    [{ player: 2, count: 0 }],
    [{ player: 2, count: 1.5 }],
    [{ player: 2, count: '3' }],
    [
      { player: 2, count: 1 },
      { player: 1, count: 2 },
    ],
  ].map((eliminatedRings) => ({ eliminatedRings }))
)(
  'does not invent a total from ambiguous payment data $eliminatedRings',
  async ({ eliminatedRings }) => {
    const list = await openHistory('hex8', [
      { type: 'eliminate_rings_from_stack', to: { x: 0, y: 0, z: 0 }, eliminatedRings },
    ]);
    expect(list.getByRole('button', { name: /Remove rings at e5/ })).toBeVisible();
  }
);
