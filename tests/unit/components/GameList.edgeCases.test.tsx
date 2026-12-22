import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { GameList } from '../../../src/client/components/ReplayPanel/GameList';
import type { ReplayGameMetadata } from '../../../src/client/types/replay';

const sampleGame: ReplayGameMetadata = {
  gameId: 'abc12345-6789-0123-4567-890abcdef012',
  boardType: 'square8',
  numPlayers: 2,
  winner: 1,
  totalMoves: 30,
  terminationReason: 'ring_elimination',
  createdAt: '2024-12-13T10:30:00Z',
  source: 'self_play',
};

describe('GameList edge cases', () => {
  it('avoids NaN/Infinity pagination when limit <= 0 or offset is negative', () => {
    const onPageChange = jest.fn();
    render(
      <GameList
        games={[sampleGame]}
        selectedGameId={null}
        onSelectGame={jest.fn()}
        total={5}
        offset={-10}
        limit={0}
        hasMore={true}
        onPageChange={onPageChange}
      />
    );

    expect(screen.queryByText(/NaN|Infinity/)).not.toBeInTheDocument();
    expect(screen.getByText('1–1 of 5')).toBeInTheDocument();
    expect(screen.getByText('1 / 5')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Next page/i }));
    expect(onPageChange).toHaveBeenCalledWith(1);
  });
});
