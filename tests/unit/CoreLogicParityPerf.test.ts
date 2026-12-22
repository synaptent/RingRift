/**
 * RED->GREEN correctness and parity tests for shared TS core logic:
 * - core.ts: calculateDistance 2D hex z-inference bug
 * - core.ts: getPathPositions asymmetric from.z vs to.z off-plane bug
 * - core.ts: hasAnyLegalMoveOrCaptureFromOnBoard 2D hex z-inference bug (movement & capture)
 * - movementLogic.ts: enumerateSimpleMoveTargetsFromStack 2D hex z-inference bug & O(L) exact parity
 */

import {
  calculateDistance,
  getPathPositions,
  hasAnyLegalMoveOrCaptureFromOnBoard,
  validateCaptureSegmentOnBoard,
  type MovementBoardView,
} from '../../src/shared/engine/core';
import { enumerateSimpleMoveTargetsFromStack } from '../../src/shared/engine/movementLogic';
import { positionToString, type BoardType, type Position } from '../../src/shared/types/game';

function makeHex8View(
  stacksMap: Map<string, { controllingPlayer: number; capHeight: number; stackHeight: number }>,
  collapsed = new Set<string>()
): MovementBoardView {
  return {
    isValidPosition: (pos: Position) => {
      const z = pos.z ?? -pos.x - pos.y;
      return (
        Math.abs(pos.x) <= 4 && Math.abs(pos.y) <= 4 && Math.abs(z) <= 4 && pos.x + pos.y + z === 0
      );
    },
    isCollapsedSpace: (pos: Position) => {
      const z = pos.z ?? -pos.x - pos.y;
      return collapsed.has(`${pos.x},${pos.y},${z}`) || collapsed.has(`${pos.x},${pos.y}`);
    },
    getStackAt: (pos: Position) => {
      const z = pos.z ?? -pos.x - pos.y;
      return stacksMap.get(`${pos.x},${pos.y},${z}`) ?? stacksMap.get(`${pos.x},${pos.y}`);
    },
    getMarkerOwner: () => undefined,
  };
}

describe('core.ts hex 2D/3D coordinate parity', () => {
  it('calculateDistance infers z = -x - y when z is omitted on hex boards', () => {
    // (0,0,0) -> (2,0,-2) has exact cube distance 2 (not 1!)
    expect(calculateDistance('hex8', { x: 0, y: 0 }, { x: 2, y: 0 })).toBe(2);
    expect(calculateDistance('hexagonal', { x: 1, y: 0 }, { x: 3, y: -1 })).toBe(2);
    // Mixed 2D/3D endpoints must agree with full 3D cube distance
    expect(calculateDistance('hex8', { x: 1, y: 0 }, { x: 3, y: 0, z: -3 })).toBe(2);
    expect(calculateDistance('hex8', { x: 1, y: 0, z: -1 }, { x: 3, y: 0 })).toBe(2);
  });

  it('getPathPositions infers missing z = -x - y when one endpoint has numeric z', () => {
    // (1,0) [implied z=-1] -> (3,0,-3) is 2 steps with midpoint (2,0,-2)
    const path1 = getPathPositions({ x: 1, y: 0 }, { x: 3, y: 0, z: -3 });
    expect(path1).toEqual([
      { x: 1, y: 0 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ]);

    // Reverse: (1,0,-1) -> (3,0) [implied z=-3] must also preserve z on intermediate cells
    const path2 = getPathPositions({ x: 1, y: 0, z: -1 }, { x: 3, y: 0 });
    expect(path2).toEqual([
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
    ]);

    // Square board (neither endpoint has z) must NOT add z
    const sqPath = getPathPositions({ x: 0, y: 0 }, { x: 2, y: 2 });
    expect(sqPath).toEqual([
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 2 },
    ]);
    expect('z' in sqPath[1]).toBe(false);
  });

  it('hasAnyLegalMoveOrCaptureFromOnBoard handles 2D hex origin for both movement and capture', () => {
    // Case A: non-capture movement from 2D hex origin { x: 1, y: 0 } (z=-1)
    const stacksMove = new Map([
      ['1,0,-1', { controllingPlayer: 1, capHeight: 1, stackHeight: 1 }],
    ]);
    const viewMove = makeHex8View(stacksMove);
    expect(hasAnyLegalMoveOrCaptureFromOnBoard('hex8', { x: 1, y: 0 }, 1, viewMove)).toBe(true);

    // Case B: surrounded by stacks on all 6 neighbors (no non-capture move), only capture over (2,0,-2) to (3,0,-3)
    const stacksCap = new Map([
      ['1,0,-1', { controllingPlayer: 1, capHeight: 2, stackHeight: 2 }],
      ['2,0,-2', { controllingPlayer: 2, capHeight: 1, stackHeight: 1 }], // capturable
      ['1,1,-2', { controllingPlayer: 2, capHeight: 3, stackHeight: 3 }], // too tall
      ['0,1,-1', { controllingPlayer: 2, capHeight: 3, stackHeight: 3 }],
      ['0,0,0', { controllingPlayer: 2, capHeight: 3, stackHeight: 3 }],
      ['1,-1,0', { controllingPlayer: 2, capHeight: 3, stackHeight: 3 }],
      ['2,-1,-1', { controllingPlayer: 2, capHeight: 3, stackHeight: 3 }],
    ]);
    const viewCap = makeHex8View(stacksCap);
    expect(hasAnyLegalMoveOrCaptureFromOnBoard('hex8', { x: 1, y: 0 }, 1, viewCap)).toBe(true);
  });
});

describe('movementLogic.ts hex 2D z-inference and O(L) exact ray parity', () => {
  it('enumerateSimpleMoveTargetsFromStack infers z = -x - y for 2D hex origin', () => {
    const stacks = new Map([['1,0,-1', { controllingPlayer: 1, capHeight: 1, stackHeight: 1 }]]);
    const view = makeHex8View(stacks);

    const targets2D = enumerateSimpleMoveTargetsFromStack('hex8', { x: 1, y: 0 }, 1, view);
    const targets3D = enumerateSimpleMoveTargetsFromStack('hex8', { x: 1, y: 0, z: -1 }, 1, view);

    expect(targets2D.length).toBeGreaterThan(0);
    expect(targets2D.map((t) => t.to)).toEqual(targets3D.map((t) => t.to));
  });

  it.each<BoardType>(['square8', 'hex8', 'square19', 'hexagonal'])(
    'O(L) ray walk matches exact obstructions and minimum distance on %s',
    (boardType) => {
      const size =
        boardType === 'square8' ? 8 : boardType === 'hex8' ? 9 : boardType === 'square19' ? 19 : 25;
      const isHex = boardType === 'hex8' || boardType === 'hexagonal';
      const radius = (size - 1) / 2;
      const origin: Position = isHex ? { x: 0, y: 0, z: 0 } : { x: 4, y: 4 };
      const blocker: Position = isHex ? { x: 2, y: 0, z: -2 } : { x: 6, y: 4 };
      const collapsedPos: Position = isHex ? { x: 0, y: 1, z: -1 } : { x: 4, y: 5 };

      const stacks = new Map([
        [positionToString(origin), { controllingPlayer: 1, capHeight: 2, stackHeight: 2 }],
        [positionToString(blocker), { controllingPlayer: 2, capHeight: 1, stackHeight: 1 }],
      ]);
      const collapsed = new Set([positionToString(collapsedPos)]);

      const view: MovementBoardView = {
        isValidPosition: (pos: Position) => {
          if (isHex) {
            const z = pos.z ?? -pos.x - pos.y;
            return (
              Math.abs(pos.x) <= radius &&
              Math.abs(pos.y) <= radius &&
              Math.abs(z) <= radius &&
              pos.x + pos.y + z === 0
            );
          }
          return pos.x >= 0 && pos.x < size && pos.y >= 0 && pos.y < size;
        },
        isCollapsedSpace: (pos: Position) => collapsed.has(positionToString(pos)),
        getStackAt: (pos: Position) => stacks.get(positionToString(pos)),
        getMarkerOwner: () => undefined,
      };

      const targets = enumerateSimpleMoveTargetsFromStack(boardType, origin, 1, view);
      expect(targets.length).toBeGreaterThan(0);

      // No target may be closer than stackHeight=2, nor at/beyond blocker or collapsedPos
      for (const t of targets) {
        expect(calculateDistance(boardType, origin, t.to)).toBeGreaterThanOrEqual(2);
        expect(positionToString(t.to)).not.toBe(positionToString(blocker));
        expect(positionToString(t.to)).not.toBe(positionToString(collapsedPos));
      }
      // East ray beyond blocker (3,0,-3) / (7,4) must be excluded
      const beyondBlocker = isHex ? { x: 3, y: 0, z: -3 } : { x: 7, y: 4 };
      expect(targets.some((t) => positionToString(t.to) === positionToString(beyondBlocker))).toBe(
        false
      );
      // South/SE ray beyond collapsedPos must be excluded
      const beyondCollapsed = isHex ? { x: 0, y: 2, z: -2 } : { x: 4, y: 6 };
      expect(
        targets.some((t) => positionToString(t.to) === positionToString(beyondCollapsed))
      ).toBe(false);

      // Capture over blocker to beyondBlocker must validate true
      expect(
        validateCaptureSegmentOnBoard(boardType, origin, blocker, beyondBlocker, 1, view)
      ).toBe(true);
    }
  );
});
