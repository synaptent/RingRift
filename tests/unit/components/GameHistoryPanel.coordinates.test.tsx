import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import { gameApi } from '../../../src/client/services/api';
import type { BoardType } from '../../../src/shared/types/game';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

async function openReplay(
  boardType: BoardType,
  moves: (Record<string, unknown> & { type: string; player: number })[]
) {
  const timestamp = '2026-01-01T00:00:00Z';
  const game = {
    id: 'sample',
    boardType,
    status: 'completed' as const,
    maxPlayers: 2,
    moveCount: moves.length,
    createdAt: timestamp,
  };
  const players = [{ id: 'p1', username: 'First', rating: 1500 }];
  if (moves.some((move) => move.player === 2))
    players.push({ id: 'p2', username: 'Second', rating: 1500 });
  jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
    ...game,
    updatedAt: timestamp,
    isRated: false,
    allowSpectators: true,
    players,
  });
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: game.id,
    result: { winner: 1, reason: 'resignation' },
    totalMoves: moves.length,
    moves: moves.map((moveData, index) => ({
      moveNumber: index + 1,
      moveType: moveData.type,
      moveData,
      playerId: 'p' + moveData.player,
      playerName: moveData.player === 1 ? 'First' : 'Second',
      timestamp,
    })),
  });
  render(<GameHistoryPanel gameId={game.id} />);
  const open = await screen.findByTestId('open-replay-button');
  // Flush the resolved details read and first replay render before checking the board.
  await act(async () => {
    fireEvent.click(open);
  });
  return screen.getByLabelText('Move scrubber');
}

// The hosted board counts square ranks from the bottom. Hex files follow the r axis.
it.each([
  ['square8', 'a8', 'b8'],
  ['square19', 'a19', 'b19'],
  ['hex8', 'e5', 'f5'],
  ['hexagonal', 'm13', 'n13'],
] as const)(
  'keeps the hosted %s coordinates when replaying and scrubbing a completed game',
  async (boardType, start, end) => {
    const hex = boardType.startsWith('hex');
    const from = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
    const to = hex ? { x: 0, y: 1, z: -1 } : { x: 1, y: 0 };
    const scrubber = await openReplay(boardType, [
      { type: 'place_ring', player: 1, to: from, placementCount: 1 },
      { type: 'move_stack', player: 1, from, to },
    ]);
    const movement = screen.getByTitle(/^Move 2:/);
    const stackLabel = () =>
      screen.getByLabelText(/Stack height 1, cap 1, player 1/i).getAttribute('aria-label');
    expect(stackLabel()).toContain(end);
    expect(movement).toHaveTextContent(start);
    expect(movement).toHaveTextContent(end);

    expect(screen.getByLabelText(/Move started here/)).toHaveAccessibleName(
      new RegExp('^Cell ' + start + '\\.')
    );
    expect(stackLabel()).toContain('Move ended here');

    const placement = screen.getByTitle(/^Move 1:/);
    fireEvent.click(placement);
    expect(stackLabel()).toContain(start);
    expect(placement).toHaveTextContent(start);
    expect(stackLabel()).toContain('Ring placement');
    expect(screen.queryByLabelText(/Move started here|Move ended here/)).toBeNull();

    fireEvent.change(scrubber, { target: { value: '0' } });
    expect(document.querySelector('[data-decision-highlight]')).toBeNull();
    fireEvent.click(screen.getByLabelText('Jump to end'));
    expect(stackLabel()).toContain('Move ended here');
    expect(document.querySelector('.animate-piece-appear, .animate-capture-bounce')).toBeNull();
  }
);

it.each(['square8', 'hex8'] as const)(
  'marks a removed jump target only on the recorded capture on %s',
  async (boardType) => {
    const at = (i: number) =>
      boardType === 'square8' ? { x: i, y: 0 } : { x: 0, y: i - 2, z: 2 - i };
    const scrubber = await openReplay(boardType, [
      { type: 'place_ring', player: 1, to: at(0), placementCount: 1 },
      { type: 'move_stack', player: 1, from: at(0), to: at(2) },
      { type: 'no_line_action', player: 1 },
      { type: 'no_territory_action', player: 1 },
      { type: 'place_ring', player: 2, to: at(1), placementCount: 1 },
      { type: 'overtaking_capture', player: 2, from: at(1), captureTarget: at(2), to: at(3) },
      { type: 'no_line_action', player: 2 },
    ]);
    expect(document.querySelector('[data-decision-highlight]')).toBeNull();
    fireEvent.change(scrubber, { target: { value: '6' } });
    const target = screen.getByLabelText(/Jumped over this cell/);
    expect(target).toHaveAccessibleName(
      boardType === 'square8' ? /^Cell c8\. Empty cell/ : /^Cell e5\. Empty cell/
    );
    expect(target).toHaveAttribute('data-decision-highlight', 'secondary');
    expect(screen.queryByLabelText(/Capture target stack|valid move target/i)).toBeNull();
    fireEvent.click(screen.getByLabelText('Step forward'));
    expect(document.querySelector('[data-decision-highlight]')).toBeNull();

    const list = screen.getByRole('list', { name: 'Move history' });
    list.scrollTop = 80;
    fireEvent.click(screen.getByLabelText('Jump to start'));
    expect(scrubber).toHaveValue('0');
    expect(list.querySelector('[aria-current]')).toBeNull();
    expect(list.scrollTop).toBe(0);
  }
);

it.each(['square8', 'hex8'] as const)(
  'distinguishes adding one ring to a stack from placing several on %s',
  async (boardType) => {
    const at = (i: number) =>
      boardType === 'square8' ? { x: i, y: 0 } : { x: 0, y: i - 2, z: 2 - i };
    const scrubber = await openReplay(boardType, [
      { type: 'place_ring', player: 1, to: at(0), placementCount: 2 },
      { type: 'move_stack', player: 1, from: at(0), to: at(2) },
      { type: 'no_line_action', player: 1 },
      { type: 'no_territory_action', player: 1 },
      { type: 'place_ring', player: 2, to: at(2), placementCount: 1, placedOnStack: true },
    ]);
    expect(screen.getByLabelText(/Ring placement/)).toHaveAccessibleName(
      /Stack height 3.*1 ring added/
    );
    fireEvent.change(scrubber, { target: { value: '1' } });
    expect(screen.getByLabelText(/Ring placement/)).toHaveAccessibleName(
      /Stack height 2.*2 rings added/
    );
    fireEvent.click(screen.getByLabelText('Step forward'));
    expect(screen.queryByLabelText(/rings? added/)).toBeNull();
  }
);

it('announces all three rings on the first placement', async () => {
  await openReplay('square8', [
    { type: 'place_ring', player: 1, to: { x: 0, y: 0 }, placementCount: 3 },
  ]);
  expect(screen.getByLabelText(/Ring placement/)).toHaveAccessibleName(/3 rings added/);
});
