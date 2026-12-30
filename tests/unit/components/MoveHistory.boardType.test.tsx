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

describe('recorded cell validation', () => {
  it.each(['overtaking_capture', 'continue_capture_segment'] as const)(
    'keeps the endpoints when the %s target only looks like a valid hex',
    (type) => {
      const jump = { ...placement({ x: 0, y: 2, z: -2 }), type, from: { x: 0, y: 0, z: 0 } };
      const targets = [
        { x: 0, y: 1, z: 1 }, // Would read f5 if z were ignored.
        { x: 4, y: 1, z: -5 }, // Within the bounding square, outside the hex.
        { x: 0, y: 1, z: -1 },
        { x: 0, y: 1 }, // Older axial pair.
      ];
      render(
        <MoveHistory
          moves={targets.map((captureTarget) => ({ ...jump, captureTarget }))}
          boardType="hex8"
        />
      );
      const rows = screen.getAllByRole('button');
      expect(rows).toHaveLength(4);
      rows.forEach((row, i) => {
        const path = i < 2 ? 'e5×?→g5' : 'e5×f5→g5';
        expect(row.textContent).toContain(path);
        expect(row.title).toContain(path);
      });
    }
  );

  it.each<[BoardType, Position, string]>([
    ['square8', { x: 8, y: 0 }, 'i8'],
    ['square19', { x: 3.5, y: 1 }, 'd18'],
    ['square8', { x: 2, y: 1, z: -3 }, 'c7'],
    ['hexagonal', { x: 0, y: 1, z: 1 }, 'n13'],
  ])('does not show an impossible placement on %s at %o', (boardType, to, wrong) => {
    render(
      <MoveHistory
        boardType={boardType}
        moves={[{ ...placement(to), placementCount: 2 }]}
        notationOptions={{ squareRankFromBottom: true }}
      />
    );
    const row = screen.getByRole('button');
    expect(row.textContent).toContain('◯?×2');
    expect(row.title).toContain('?');
    expect(row.title).not.toContain(wrong);
  });

  it('bounds both ends by the selected sandbox size and keeps the other endpoint', () => {
    const corner = { x: 5, y: 5 };
    const outside = { x: 6, y: 5 };
    const stack = { ...placement(corner), type: 'move_stack' as const };
    render(
      <MoveHistory
        boardType="square8"
        notationOptions={{ squareRankFromBottom: true, boardSizeOverride: 6 }}
        moves={[
          { ...stack, from: outside },
          { ...stack, from: corner, to: outside },
        ]}
      />
    );
    const rows = screen.getAllByRole('button');
    ['?→f1', 'f1→?'].forEach((path, index) => {
      expect(rows[index].textContent).toContain(path);
      expect(rows[index].title).toContain(path);
      expect(rows[index].title).not.toContain('g1');
    });
  });
});
