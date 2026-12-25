import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { gameApi } from '../../../src/client/services/api';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

// The sandbox board counts square ranks from the bottom. Hex files follow the r axis.
it.each([
  ['square8', 'a8', 'b8'],
  ['square19', 'a19', 'b19'],
  ['hex8', 'e5', 'f5'],
  ['hexagonal', 'm13', 'n13'],
] as const)(
  'identifies the same cells on the %s replay board, timeline and move card',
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
    jest.mocked(gameApi.getUserGames).mockResolvedValueOnce({
      games: [{ ...game, playerCount: 2 }],
      pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
    });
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
    render(
      <ReplayPanel
        onStateChange={jest.fn()}
        onReplayModeChange={jest.fn()}
        onForkFromPosition={jest.fn()}
        defaultCollapsed={false}
      />
    );
    fireEvent.click(await screen.findByText(game.id));
    const movement = await screen.findByTitle(/^Move 2:/);
    expect(movement).toHaveTextContent(start);
    expect(movement).toHaveTextContent(end);
    expect(screen.getByText(start)).toBeVisible();
    expect(screen.getByText(end)).toBeVisible();

    const placement = screen.getByTitle(/^Move 1:/);
    fireEvent.click(placement);
    expect(placement).toHaveTextContent(start);
    expect(screen.getByText(start)).toBeVisible();
    expect(screen.queryByText(end)).not.toBeInTheDocument();
  }
);
