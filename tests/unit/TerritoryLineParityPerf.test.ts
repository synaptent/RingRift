import { getBorderMarkerPositionsForRegion } from '../../src/shared/engine/territoryBorders';
import {
  canProcessTerritoryRegion,
  applyTerritoryRegion,
} from '../../src/shared/engine/territoryProcessing';
import { findAllLines, findLinesForPlayer } from '../../src/shared/engine/lineDetection';
import type { BoardState, BoardType, Position, Territory } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

function makeBoard(type: BoardType, size?: number): BoardState {
  const defaultSize =
    type === 'square19' ? 19 : type === 'hexagonal' ? 25 : type === 'hex8' ? 9 : 8;
  return {
    type,
    size: size ?? defaultSize,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    formedLines: [],
    territories: new Map(),
    eliminatedRings: { 1: 0, 2: 0 },
  };
}

describe('Territory borders, territory processing & line detection hex 2D/3D parity', () => {
  it('territoryBorders: finds hex border markers for 2D hex region space with non-zero x+y (z undefined)', () => {
    const board = makeBoard('hex8');
    // Border markers stored in canonical 3D format around (1,0,-1)
    const expectedBorder: Position[] = [
      { x: 2, y: 0, z: -2 },
      { x: 2, y: -1, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: 0, z: 0 },
      { x: 0, y: 1, z: -1 },
      { x: 1, y: 1, z: -2 },
    ];
    for (const p of expectedBorder) {
      board.markers.set(positionToString(p), { player: 1, position: p, type: 'regular' });
    }

    // Region passed with 2D hex position (z omitted, implied z = -1)
    const border = getBorderMarkerPositionsForRegion(board, [{ x: 1, y: 0 }]);
    expect(border).toHaveLength(6);
    expect(border.map(positionToString)).toEqual(
      expectedBorder
        .map((p) => ({ ...p }))
        .sort((a, b) => a.x - b.x || a.y - b.y || (a.z ?? 0) - (b.z ?? 0))
        .map(positionToString)
    );
  });

  it('territoryBorders: resolves 2D-keyed hex border markers and excludes 3D-keyed interior markers', () => {
    const board = makeBoard('hex8');
    // Interior marker stored under 3D key while region space is 2D
    board.markers.set('1,0,-1', { player: 1, position: { x: 1, y: 0, z: -1 }, type: 'regular' });
    // Border marker stored under 2D key
    board.markers.set('2,0', { player: 1, position: { x: 2, y: 0 }, type: 'regular' });

    const border = getBorderMarkerPositionsForRegion(board, [{ x: 1, y: 0 }]);
    expect(border).toHaveLength(1);
    expect(border[0]).toEqual({ x: 2, y: 0, z: -2 });
  });

  it('lineDetection: detects hex lines when markers are stored under 2D "x,y" keys', () => {
    const board = makeBoard('hex8');
    // 4-marker line along east axis (1,0) -> (4,0), stored under 2D keys
    for (let x = 1; x <= 4; x++) {
      board.markers.set(`${x},0`, { player: 1, position: { x, y: 0 }, type: 'regular' });
    }

    const lines = findAllLines(board, 2);
    expect(lines).toHaveLength(1);
    expect(lines[0].player).toBe(1);
    expect(lines[0].length).toBe(4);
    expect(lines[0].positions).toEqual([
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
      { x: 4, y: 0, z: -4 },
    ]);

    const p1Lines = findLinesForPlayer(board, 1, 2);
    expect(p1Lines).toHaveLength(1);
    expect(findLinesForPlayer(board, 2, 2)).toHaveLength(0);
  });

  it('lineDetection: deduplicates mixed 2D/3D hex keys without emitting duplicate lines', () => {
    const board = makeBoard('hex8');
    // Start marker stored as 2D "0,0", remaining markers stored as 3D "x,y,z"
    board.markers.set('0,0', { player: 1, position: { x: 0, y: 0 }, type: 'regular' });
    board.markers.set('1,0,-1', { player: 1, position: { x: 1, y: 0, z: -1 }, type: 'regular' });
    board.markers.set('2,0,-2', { player: 1, position: { x: 2, y: 0, z: -2 }, type: 'regular' });
    board.markers.set('3,0,-3', { player: 1, position: { x: 3, y: 0, z: -3 }, type: 'regular' });

    const lines = findAllLines(board, 2);
    expect(lines).toHaveLength(1);
    expect(lines[0].positions).toEqual([
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ]);
  });

  it('territoryProcessing: canProcessTerritoryRegion treats 2D-keyed hex stack inside 3D region as inside (not outside)', () => {
    const board = makeBoard('hex8');
    // Player 1's ONLY stack is at (1,0,-1) stored under 2D key "1,0"
    board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    const region: Territory = {
      spaces: [{ x: 1, y: 0, z: -1 }],
      controllingPlayer: 1,
      isDisconnected: true,
    };

    expect(canProcessTerritoryRegion(board, region, { player: 1 })).toBe(false);
  });

  it('territoryProcessing: applyTerritoryRegion eliminates 2D-keyed hex interior stacks and clears 2D-keyed markers', () => {
    const board = makeBoard('hex8');
    board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [2, 2],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 2,
    });
    board.markers.set('2,0', { player: 1, position: { x: 2, y: 0 }, type: 'regular' });

    const region: Territory = {
      spaces: [{ x: 1, y: 0, z: -1 }],
      controllingPlayer: 1,
      isDisconnected: true,
    };

    const outcome = applyTerritoryRegion(board, region, { player: 1 });
    expect(outcome.eliminatedRingsByPlayer[1]).toBe(2);
    expect(outcome.board.eliminatedRings[1]).toBe(2);
    expect(outcome.board.stacks.size).toBe(0);
    expect(outcome.board.markers.size).toBe(0);
    expect(outcome.territoryGainedByPlayer[1]).toBe(2);
    expect(outcome.board.collapsedSpaces.get('1,0,-1')).toBe(1);
    expect(outcome.board.collapsedSpaces.get('2,0,-2')).toBe(1);
  });

  it('territoryProcessing: applyTerritoryRegion does not double-count duplicate or already-collapsed spaces', () => {
    const board = makeBoard('square8');
    board.collapsedSpaces.set('2,2', 1);
    board.markers.set('3,2', { player: 1, position: { x: 3, y: 2 }, type: 'regular' });

    const region: Territory = {
      spaces: [
        { x: 2, y: 2 },
        { x: 2, y: 2 }, // duplicate
        { x: 2, y: 3 },
      ],
      controllingPlayer: 1,
      isDisconnected: true,
    };

    const outcome = applyTerritoryRegion(board, region, { player: 1 });
    // Newly collapsed: (2,3) + border marker (3,2) = 2; (2,2) was already collapsed
    expect(outcome.territoryGainedByPlayer[1]).toBe(2);
  });
});
