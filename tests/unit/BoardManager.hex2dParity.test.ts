import { BoardManager } from '../../src/server/game/BoardManager';

describe('BoardManager 2D/3D hex coordinate parity', () => {
  it('validates and computes neighbors for 2D axial hex positions on hex8', () => {
    const bm = new BoardManager('hex8');

    expect(bm.isValidPosition({ x: 1, y: 0 })).toBe(true);
    expect(bm.isValidPosition({ x: 2, y: 2 })).toBe(true);
    expect(bm.isValidPosition({ x: 3, y: 2 })).toBe(false); // z = -5 exceeds radius 4

    const neighbors2d = bm.getNeighbors({ x: 1, y: 0 });
    const neighbors3d = bm.getNeighbors({ x: 1, y: 0, z: -1 });
    expect(neighbors2d).toEqual(neighbors3d);
    expect(neighbors2d).toHaveLength(6);

    const adj2d = bm.getAdjacentPositions({ x: 1, y: 0 }, 'hexagonal');
    const adj3d = bm.getAdjacentPositions({ x: 1, y: 0, z: -1 }, 'hexagonal');
    expect(adj2d).toEqual(adj3d);
    expect(adj2d).toHaveLength(6);
  });

  it('computes cube distance, edge, center, and findPath accurately for 2D axial hex positions', () => {
    const bm = new BoardManager('hex8');

    // (2, 2, -4) is on the outer edge (distance 4 from origin), NOT in center
    expect(bm.calculateDistance({ x: 0, y: 0 }, { x: 2, y: 2 })).toBe(4);
    expect(bm.isOnEdge({ x: 2, y: 2 })).toBe(true);
    expect(bm.isInCenter({ x: 2, y: 2 })).toBe(false);

    // findPath works with 2D axial endpoints on hex8 and rejects out-of-bounds endpoints
    const path = bm.findPath({ x: 0, y: 0 }, { x: 2, y: 0 }, new Set());
    expect(path).not.toBeNull();
    expect(path).toHaveLength(3);
    expect(path?.[0]).toEqual({ x: 0, y: 0, z: 0 });
    expect(path?.[2]).toEqual({ x: 2, y: 0, z: -2 });

    expect(bm.findPath({ x: 0, y: 0 }, { x: 99, y: 0 }, new Set())).toBeNull();
    expect(bm.findPath({ x: 0, y: 0 }, { x: 2, y: 0 }, new Set(['2,0,-2']))).toBeNull();
  });
});
