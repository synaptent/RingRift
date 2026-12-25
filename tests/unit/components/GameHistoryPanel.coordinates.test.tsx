import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import { gameApi } from '../../../src/client/services/api';

jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

// The hosted board counts square ranks from the bottom. Hex files follow the r axis.
it.each([
  ['square8', 'a8', 'b8'],
  ['square19', 'a19', 'b19'],
  ['hex8', 'e5', 'f5'],
  ['hexagonal', 'm13', 'n13'],
] as const)(
  'keeps the hosted %s coordinates when replaying and scrubbing a completed game',
  async (boardType, start, end) => {
    const timestamp = '2026-01-01T00:00:00Z';
    const game = {
      id: 'sample',
      boardType,
      status: 'completed' as const,
      maxPlayers: 2,
      moveCount: 2,
      createdAt: timestamp,
    };
    jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
      ...game,
      updatedAt: timestamp,
      isRated: false,
      allowSpectators: true,
      players: [{ id: 'p1', username: 'First', rating: 1500 }],
    });
    const actor = { playerId: 'p1', playerName: 'First', timestamp };
    const hex = boardType.startsWith('hex');
    const from = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
    const to = hex ? { x: 0, y: 1, z: -1 } : { x: 1, y: 0 };
    jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
      gameId: game.id,
      result: { winner: 1, reason: 'resignation' },
      totalMoves: 2,
      moves: [
        {
          ...actor,
          moveNumber: 1,
          moveType: 'place_ring',
          moveData: { type: 'place_ring', player: 1, to: from, placementCount: 1 },
        },
        {
          ...actor,
          moveNumber: 2,
          moveType: 'move_stack',
          moveData: { type: 'move_stack', player: 1, from, to },
        },
      ],
    });

    render(<GameHistoryPanel gameId={game.id} />);
    fireEvent.click(await screen.findByTestId('open-replay-button'));
    const movement = await screen.findByTitle(/^Move 2:/);
    const stackLabel = () =>
      screen.getByLabelText(/Stack height 1, cap 1, player 1/i).getAttribute('aria-label');
    expect(stackLabel()).toContain(end);
    expect(movement).toHaveTextContent(start);
    expect(movement).toHaveTextContent(end);

    const placement = screen.getByTitle(/^Move 1:/);
    fireEvent.click(placement);
    expect(stackLabel()).toContain(start);
    expect(placement).toHaveTextContent(start);
  }
);
