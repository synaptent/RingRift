import type { BoardState, Position } from './types';
import type { AdjacencyType } from '../types/game';
import { positionToString } from '../types/game';
import { coordinateOn, territoryAdjacencyOf } from './joinedEdges';

/****************************************************************************
 * Shared border-marker helper (RR-CANON-R145 step 2)
 *
 * This module is the single definition of which markers collapse when a
 * disconnected territory region R is processed. The backend BoardManager,
 * the shared aggregates/mutators and the client sandbox all delegate here.
 *
 * Canonical rule (RULES_CANONICAL_SPEC.md RR-CANON-R145 step 2, §12.2):
 *   collapse only the markers of the single border colour B that lie on the
 *   border of R. The border of R is the set of cells adjacent to R under the
 *   board's `territoryAdjacency` (Von Neumann on square boards, hex
 *   adjacency on both hex boards) that are not in R (Compact §6.1).
 *
 * Because regions are discovered as maximal `territoryAdjacency`-connected
 * components of cells that are neither collapsed nor B markers
 * (territoryDetection.ts), every non-collapsed border cell of a disconnected
 * region is a B marker, so "markers territory-adjacent to R" is exactly the
 * B-coloured border. Markers that only touch the border diagonally, markers
 * further along a chain, and markers of any other colour are NOT collapsed.
 *
 * (Before Dec 2026 the helper flood-filled from these seeds across every
 * Moore-adjacent marker of any colour on square and hex8 boards; that
 * over-collapsed far beyond the border and made hex8 and hexagonal disagree.)
 *
 * The returned list is de-duplicated and sorted in a stable
 * (row-major / cube-lexicographic) order to make tests deterministic.
 ****************************************************************************/

const HEX_DIRECTIONS: readonly { readonly x: number; readonly y: number; readonly z: number }[] = [
  { x: 1, y: 0, z: -1 },
  { x: 1, y: -1, z: 0 },
  { x: 0, y: -1, z: 1 },
  { x: -1, y: 0, z: 1 },
  { x: -1, y: 1, z: 0 },
  { x: 0, y: 1, z: -1 },
];

const VON_NEUMANN_DIRECTIONS: readonly { readonly x: number; readonly y: number }[] = [
  { x: 0, y: 1 },
  { x: 1, y: 0 },
  { x: 0, y: -1 },
  { x: -1, y: 0 },
];

export function getBorderMarkerPositionsForRegion(
  board: BoardState,
  regionSpaces: Position[]
): Position[] {
  if (regionSpaces.length === 0) {
    return [];
  }

  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  const regionSet = new Set<string>();
  for (const p of regionSpaces) {
    if (isHex) {
      const z = p.z ?? (-p.x - p.y || 0);
      regionSet.add(`${p.x},${p.y},${z}`);
    } else {
      regionSet.add(positionToString(p));
    }
  }

  const territoryAdjacency: AdjacencyType = territoryAdjacencyOf(board);
  const borderMarkers = new Map<string, Position>();
  const size = board.size;
  const on = coordinateOn(board);

  if (territoryAdjacency === 'hexagonal') {
    const radius = (size - 1) / 2;
    for (const space of regionSpaces) {
      const baseZ = space.z ?? (-space.x - space.y || 0);
      for (let i = 0; i < HEX_DIRECTIONS.length; i++) {
        const dir = HEX_DIRECTIONS[i];
        const nx = space.x + dir.x;
        const ny = space.y + dir.y;
        const nz = baseZ + dir.z;
        if (
          Math.abs(nx) > radius ||
          Math.abs(ny) > radius ||
          Math.abs(nz) > radius ||
          nx + ny + nz !== 0
        ) {
          continue;
        }
        const key = `${nx},${ny},${nz}`;
        if (regionSet.has(key) || borderMarkers.has(key)) continue;
        if (board.markers.has(key) || board.markers.has(`${nx},${ny}`)) {
          borderMarkers.set(key, { x: nx, y: ny, z: nz });
        }
      }
    }
  } else if (territoryAdjacency === 'von_neumann') {
    for (const space of regionSpaces) {
      for (let i = 0; i < VON_NEUMANN_DIRECTIONS.length; i++) {
        const dir = VON_NEUMANN_DIRECTIONS[i];
        const nx = on(space.x + dir.x);
        const ny = on(space.y + dir.y);
        if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
        const key = `${nx},${ny}`;
        if (regionSet.has(key) || borderMarkers.has(key)) continue;
        if (board.markers.has(key)) {
          borderMarkers.set(key, { x: nx, y: ny });
        }
      }
    }
  } else {
    // Moore adjacency on square boards: joined edges with territory joining
    // over corners.
    for (const space of regionSpaces) {
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          if (dx === 0 && dy === 0) continue;
          const nx = on(space.x + dx);
          const ny = on(space.y + dy);
          if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
          const key = `${nx},${ny}`;
          if (regionSet.has(key) || borderMarkers.has(key)) continue;
          if (board.markers.has(key)) {
            borderMarkers.set(key, { x: nx, y: ny });
          }
        }
      }
    }
  }

  const result = Array.from(borderMarkers.values());
  result.sort(comparePositionsStable);
  return result;
}

function comparePositionsStable(a: Position, b: Position): number {
  // For pure square boards, sort row-major (y, then x).
  if (a.z === undefined && b.z === undefined) {
    return a.y - b.y || a.x - b.x;
  }

  // Cube-lexicographic ordering for hex coordinates (x, then y, then z).
  const az = a.z ?? -a.x - a.y;
  const bz = b.z ?? -b.x - b.y;
  return a.x - b.x || a.y - b.y || az - bz;
}
