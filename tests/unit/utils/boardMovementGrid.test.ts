import { computeBoardMovementGrid } from '../../../src/client/utils/boardMovementGrid';
import type { BoardState, BoardType } from '../../../src/shared/types/game';

function makeBoard(type: BoardType, size: number): BoardState {
  return {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size,
    type,
  };
}

const CASES: Array<{ type: BoardType; size: number; cells: number; edges: number }> = [
  // n x n: orthogonal 2n(n-1) + diagonal 2(n-1)^2
  { type: 'square8', size: 8, cells: 64, edges: 2 * 8 * 7 + 2 * 7 * 7 },
  { type: 'square19', size: 19, cells: 361, edges: 2 * 19 * 18 + 2 * 18 * 18 },
  // hex of radius r: 3r^2+3r+1 cells, 9r^2+3r edges (3 undirected directions per cell, minus border)
  { type: 'hex8', size: 9, cells: 61, edges: 9 * 16 + 3 * 4 },
  { type: 'hexagonal', size: 25, cells: 469, edges: 9 * 144 + 3 * 12 },
];

describe('computeBoardMovementGrid', () => {
  describe.each(CASES)('$type (size $size)', ({ type, size, cells, edges }) => {
    const grid = computeBoardMovementGrid(makeBoard(type, size));

    it('has one centre per cell', () => {
      expect(grid.centers).toHaveLength(cells);
      expect(new Set(grid.centers.map((c) => c.key)).size).toBe(cells);
    });

    it('has the expected number of undirected edges', () => {
      expect(grid.edges).toHaveLength(edges);
    });

    it('joins only existing centres, with no self loops or duplicates', () => {
      const keys = new Set(grid.centers.map((c) => c.key));
      const seen = new Set<string>();
      for (const e of grid.edges) {
        expect(keys.has(e.fromKey)).toBe(true);
        expect(keys.has(e.toKey)).toBe(true);
        expect(e.fromKey).not.toBe(e.toKey);
        const undirected = [e.fromKey, e.toKey].sort().join('|');
        expect(seen.has(undirected)).toBe(false);
        seen.add(undirected);
      }
    });

    it('keeps every coordinate within [0, 1]', () => {
      for (const c of grid.centers) {
        expect(c.cx).toBeGreaterThanOrEqual(0);
        expect(c.cx).toBeLessThanOrEqual(1);
        expect(c.cy).toBeGreaterThanOrEqual(0);
        expect(c.cy).toBeLessThanOrEqual(1);
      }
    });
  });

  describe('square boards', () => {
    it('places centres at (x + 0.5) / size, row-major from the top-left', () => {
      const { centers } = computeBoardMovementGrid(makeBoard('square8', 8));
      expect(centers[0]).toMatchObject({ key: '0,0', position: { x: 0, y: 0 }, cx: 0.5 / 8, cy: 0.5 / 8 });
      expect(centers[1].position).toEqual({ x: 1, y: 0 });
      expect(centers[8].position).toEqual({ x: 0, y: 1 });
      const last = centers[63];
      expect(last.key).toBe('7,7');
      expect(last.cx).toBeCloseTo(7.5 / 8, 10);
      expect(last.cy).toBeCloseTo(7.5 / 8, 10);
    });

    it('includes diagonal edges and counts a corner as 3 neighbours, an inner cell as 8', () => {
      const { edges } = computeBoardMovementGrid(makeBoard('square8', 8));
      const degree = (key: string) =>
        edges.filter((e) => e.fromKey === key || e.toKey === key).length;
      expect(degree('0,0')).toBe(3);
      expect(degree('3,0')).toBe(5);
      expect(degree('3,3')).toBe(8);
      expect(edges).toContainEqual({ fromKey: '0,0', toKey: '1,1' });
    });

    it('orders each edge by string comparison of the keys', () => {
      const { edges } = computeBoardMovementGrid(makeBoard('square8', 8));
      for (const e of edges) expect(e.fromKey < e.toKey).toBe(true);
    });

    // NOTE: src/client/utils/boardMovementGrid.ts:42-51 dispatches on board.type but the geometry
    // comes only from board.size, so a 'square8' board of size 3 yields a 3x3 grid.
    it('builds the grid from board.size, not from the cell count of board.type', () => {
      const grid = computeBoardMovementGrid(makeBoard('square8', 3));
      expect(grid.centers).toHaveLength(9);
      expect(grid.edges).toHaveLength(2 * 3 * 2 + 2 * 2 * 2);
    });

    it('yields an empty grid for size 0', () => {
      expect(computeBoardMovementGrid(makeBoard('square8', 0))).toEqual({ centers: [], edges: [] });
    });
  });

  describe('hex boards', () => {
    const grid = computeBoardMovementGrid(makeBoard('hex8', 9));
    const byKey = new Map(grid.centers.map((c) => [c.key, c]));

    it('uses cube coordinates with x + y + z = 0', () => {
      for (const c of grid.centers) {
        expect(c.position.z).toBeDefined();
        expect(c.position.x + c.position.y + (c.position.z as number)).toBe(0);
        expect(Math.max(Math.abs(c.position.x), Math.abs(c.position.y), Math.abs(c.position.z as number))).toBeLessThanOrEqual(4);
      }
    });

    it('puts the origin in the middle of the board', () => {
      const origin = byKey.get('0,0,0');
      expect(origin).toBeDefined();
      expect(origin?.cx).toBeCloseTo(0.5, 10);
      expect(origin?.cy).toBeCloseTo(0.5, 10);
    });

    it('stretches the lattice to touch all four sides of the unit square', () => {
      const xs = grid.centers.map((c) => c.cx);
      const ys = grid.centers.map((c) => c.cy);
      expect(Math.min(...xs)).toBe(0);
      expect(Math.max(...xs)).toBe(1);
      expect(Math.min(...ys)).toBe(0);
      expect(Math.max(...ys)).toBe(1);
    });

    it('gives the origin six neighbours and a corner three', () => {
      const degree = (key: string) =>
        grid.edges.filter((e) => e.fromKey === key || e.toKey === key).length;
      expect(degree('0,0,0')).toBe(6);
      expect(degree('4,-4,0')).toBe(3);
      expect(degree('4,-2,-2')).toBe(4);
    });

    // NOTE: boardMovementGrid.ts:47-49 sends both hex types to the same function; size alone decides.
    it('treats hex8 and hexagonal alike, only the size differs', () => {
      const small = computeBoardMovementGrid(makeBoard('hexagonal', 9));
      expect(small).toEqual(grid);
    });

    // NOTE: boardMovementGrid.ts:177 uses `|| 1` for a zero span, so a one-cell hex board sits at (0, 0), not (0.5, 0.5).
    it('handles the one-cell board (size 1) without dividing by zero', () => {
      const one = computeBoardMovementGrid(makeBoard('hex8', 1));
      expect(one.centers).toHaveLength(1);
      expect(one.edges).toHaveLength(0);
      expect(one.centers[0].cx).toBe(0);
      expect(one.centers[0].cy).toBe(0);
    });
  });

  describe('unknown board type', () => {
    it('returns an empty grid rather than throwing', () => {
      const board = makeBoard('square8', 8);
      (board as { type: string }).type = 'triangle';
      expect(computeBoardMovementGrid(board)).toEqual({ centers: [], edges: [] });
    });
  });
});
