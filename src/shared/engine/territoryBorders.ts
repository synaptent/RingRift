import type { BoardState, Position } from './types';
import type { AdjacencyType } from '../types/game';
import { BOARD_CONFIGS, positionToString } from '../types/game';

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

export function getBorderMarkerPositionsForRegion(
  board: BoardState,
  regionSpaces: Position[]
): Position[] {
  if (regionSpaces.length === 0) {
    return [];
  }

  const regionSet = new Set(regionSpaces.map((p) => positionToString(p)));
  const territoryAdjacency: AdjacencyType = BOARD_CONFIGS[board.type].territoryAdjacency;
  const borderMarkers = new Map<string, Position>();

  for (const space of regionSpaces) {
    for (const neighbor of getTerritoryNeighbors(board, space, territoryAdjacency)) {
      const key = positionToString(neighbor);
      if (regionSet.has(key) || borderMarkers.has(key)) continue;
      if (board.markers.has(key)) {
        borderMarkers.set(key, neighbor);
      }
    }
  }

  const result = Array.from(borderMarkers.values());
  result.sort(comparePositionsStable);
  return result;
}

function getTerritoryNeighbors(
  board: BoardState,
  position: Position,
  adjacencyType: AdjacencyType
): Position[] {
  const neighbors: Position[] = [];
  const { x, y, z } = position;

  if (adjacencyType === 'hexagonal') {
    const directions = [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
      { x: -1, y: 0, z: 1 },
      { x: -1, y: 1, z: 0 },
      { x: 0, y: 1, z: -1 },
    ];
    for (const dir of directions) {
      const neighbor: Position = {
        x: x + dir.x,
        y: y + dir.y,
        z: (z ?? 0) + dir.z,
      };
      if (isValidPositionOnBoard(board, neighbor)) {
        neighbors.push(neighbor);
      }
    }
    return neighbors;
  }

  if (adjacencyType === 'von_neumann') {
    const directions = [
      { x: 0, y: 1 },
      { x: 1, y: 0 },
      { x: 0, y: -1 },
      { x: -1, y: 0 },
    ];
    for (const dir of directions) {
      const neighbor: Position = { x: x + dir.x, y: y + dir.y };
      if (isValidPositionOnBoard(board, neighbor)) {
        neighbors.push(neighbor);
      }
    }
    return neighbors;
  }

  // Fallback: Moore adjacency on square boards (used only for any legacy
  // callers that configure territoryAdjacency as 'moore').
  for (let dx = -1; dx <= 1; dx++) {
    for (let dy = -1; dy <= 1; dy++) {
      if (dx === 0 && dy === 0) continue;
      const neighbor: Position = { x: x + dx, y: y + dy };
      if (isValidPositionOnBoard(board, neighbor)) {
        neighbors.push(neighbor);
      }
    }
  }

  return neighbors;
}

function isValidPositionOnBoard(board: BoardState, position: Position): boolean {
  const size = board.size;

  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    const q = position.x;
    const r = position.y;
    const s = position.z ?? -q - r;
    return (
      Math.abs(q) <= radius && Math.abs(r) <= radius && Math.abs(s) <= radius && q + r + s === 0
    );
  }

  return position.x >= 0 && position.x < size && position.y >= 0 && position.y < size;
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
