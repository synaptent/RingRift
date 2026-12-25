import { render, screen } from '@testing-library/react';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import type { BoardType, Move, Position } from '../../../src/shared/types/game';
import { createTestMove } from '../../utils/fixtures';

function placement(to: Position): Move {
  return { ...createTestMove(1, { to }), type: 'place_ring' };
}

describe('move list coordinates', () => {
  it.each<[BoardType, Position, string]>([
    ['square8', { x: 0, y: 0 }, 'a8'],
    ['square19', { x: 8, y: 0 }, 'i19'],
    ['square19', { x: 18, y: 18 }, 's1'],
    ['hex8', { x: -4, y: 0, z: 4 }, 'e9'],
    ['hexagonal', { x: 0, y: 0, z: 0 }, 'm13'],
  ])('uses the %s board for %o in both the label and tooltip', (boardType, to, expected) => {
    render(
      <MoveHistory
        boardType={boardType}
        moves={[placement(to)]}
        notationOptions={{
          squareRankFromBottom: boardType === 'square8' || boardType === 'square19',
        }}
      />
    );
    const row = screen.getByTitle(/^Move 1:/);
    expect(row.textContent).toContain(expected);
    expect(row.title.endsWith(' ' + expected)).toBe(true);
  });

  it('respects an explicit notation board', () => {
    render(
      <MoveHistory
        boardType="square8"
        moves={[placement({ x: 0, y: 0 })]}
        notationOptions={{ boardType: 'square19', squareRankFromBottom: true }}
      />
    );
    expect(screen.getByTitle(/^Move 1:/).textContent).toContain('a19');
  });
});
