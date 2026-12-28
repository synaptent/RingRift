import {
  BoardState,
  BoardType,
  LineInfo,
  MarkerInfo,
  Position,
  RingStack,
  stringToPosition,
} from '../types/game';
import { coordinateOn } from './joinedEdges';
import { getEffectiveLineLengthThreshold } from './rulesConfig';

const HEX_LINE_DIRECTIONS: readonly Position[] = [
  { x: 1, y: 0, z: -1 }, // East
  { x: 1, y: -1, z: 0 }, // Northeast
  { x: 0, y: -1, z: 1 }, // Northwest
];

const SQUARE_LINE_DIRECTIONS: readonly Position[] = [
  { x: 1, y: 0 }, // East
  { x: 1, y: 1 }, // Southeast
  { x: 0, y: 1 }, // South
  { x: 1, y: -1 }, // Northeast
];

/**
 * Detect all marker lines on the board according to the canonical
 * RingRift line rules (Section 11.1).
 *
 * Line length thresholds per RR-CANON-R120:
 * - square8 2-player: 4
 * - square8 3-4 player: 3
 * - square19 and hexagonal: 4 (all player counts)
 *
 * This helper is the single source of truth for line geometry used by:
 * - the shared GameEngine (advanced phases),
 * - the backend BoardManager / RuleEngine, and
 * - the client sandbox line engines.
 *
 * CRITICAL: Lines are formed by MARKERS, not stacks.
 *
 * @param board The current board state
 * @param numPlayers Number of players in the game. Required for determining
 *   the correct line length threshold. Defaults to 3 (uses base threshold)
 *   for backward compatibility, but callers should pass the actual value.
 */
export function findAllLines(board: BoardState, numPlayers: number = 3): LineInfo[] {
  return findLinesInternal(board, numPlayers);
}

/**
 * Detect all marker lines on the board that belong to a specific player.
 * Thin convenience wrapper over {@link findAllLines} used by hosts that
 * want a player-filtered view without re-implementing geometry.
 *
 * @param board The current board state
 * @param playerNumber The player to find lines for
 * @param numPlayers Number of players in the game. Required for determining
 *   the correct line length threshold. Defaults to 3 (uses base threshold)
 *   for backward compatibility, but callers should pass the actual value.
 */
export function findLinesForPlayer(
  board: BoardState,
  playerNumber: number,
  numPlayers: number = 3
): LineInfo[] {
  return findLinesInternal(board, numPlayers, playerNumber);
}

function findLinesInternal(
  board: BoardState,
  numPlayers: number,
  filterPlayer?: number
): LineInfo[] {
  const lines: LineInfo[] = [];
  const requiredLength = getEffectiveLineLengthThreshold(board.type as BoardType, numPlayers);
  const isHex = board.type === 'hexagonal' || board.type === 'hex8';
  const directions = isHex ? HEX_LINE_DIRECTIONS : SQUARE_LINE_DIRECTIONS;
  const visitedPerDir: Set<string>[] = directions.map(() => new Set<string>());

  const size = board.size;
  const radius = isHex ? (size - 1) / 2 : 0;
  const on = coordinateOn(board);

  const markers = board.markers as Map<string, MarkerInfo> | Record<string, MarkerInfo>;
  const stacks = board.stacks as Map<string, RingStack> | Record<string, RingStack>;
  const collapsedSpaces = board.collapsedSpaces as Map<string, number> | Record<string, number>;
  const markersIsMap = markers instanceof Map;
  const stacksIsMap = stacks instanceof Map;
  const collapsedIsMap = collapsedSpaces instanceof Map;

  const isBlockedSquare = (key: string): boolean => {
    if (collapsedIsMap ? collapsedSpaces.has(key) : key in collapsedSpaces) {
      return true;
    }
    return (stacksIsMap ? stacks.get(key) : stacks[key]) !== undefined;
  };

  const isBlockedHex = (key3: string, key2: string): boolean => {
    if (
      collapsedIsMap
        ? collapsedSpaces.has(key3) || collapsedSpaces.has(key2)
        : key3 in collapsedSpaces || key2 in collapsedSpaces
    ) {
      return true;
    }
    if (stacksIsMap) {
      return stacks.get(key3) !== undefined || stacks.get(key2) !== undefined;
    }
    return stacks[key3] !== undefined || stacks[key2] !== undefined;
  };

  const getMarkerPlayerSquare = (key: string): number | undefined => {
    const m = markersIsMap ? markers.get(key) : markers[key];
    return m !== undefined ? m.player : undefined;
  };

  const getMarkerPlayerHex = (key3: string, key2: string): number | undefined => {
    if (markersIsMap) {
      const m3 = markers.get(key3);
      if (m3 !== undefined) return m3.player;
      const m2 = markers.get(key2);
      return m2 !== undefined ? m2.player : undefined;
    }
    const m3 = markers[key3];
    if (m3 !== undefined) return m3.player;
    const m2 = markers[key2];
    return m2 !== undefined ? m2.player : undefined;
  };

  const markerIterable: Iterable<[string, MarkerInfo]> = markersIsMap
    ? markers.entries()
    : Object.entries(markers);

  for (const [posStr, marker] of markerIterable) {
    if (filterPlayer !== undefined && marker.player !== filterPlayer) {
      continue;
    }

    const parsed = stringToPosition(posStr);
    const playerId = marker.player;

    if (isHex) {
      const sx = parsed.x;
      const sy = parsed.y;
      const sz = parsed.z ?? (-sx - sy || 0);
      if (
        Math.abs(sx) > radius ||
        Math.abs(sy) > radius ||
        Math.abs(sz) > radius ||
        sx + sy + sz !== 0
      ) {
        continue;
      }
      const startKey3 = `${sx},${sy},${sz}`;
      const startKey2 = `${sx},${sy}`;
      if (isBlockedHex(startKey3, startKey2)) {
        continue;
      }

      const startPos: Position = parsed.z !== undefined ? parsed : { x: sx, y: sy, z: sz };

      for (let d = 0; d < directions.length; d++) {
        const visited = visitedPerDir[d];
        if (visited.has(startKey3)) {
          continue;
        }
        visited.add(startKey3);

        const direction = directions[d];
        const dx = direction.x;
        const dy = direction.y;
        const dz = direction.z ?? 0;

        // Walk forward
        const forward: Position[] = [];
        let cx = sx + dx;
        let cy = sy + dy;
        let cz = sz + dz;
        while (Math.abs(cx) <= radius && Math.abs(cy) <= radius && Math.abs(cz) <= radius) {
          const k3 = `${cx},${cy},${cz}`;
          const k2 = `${cx},${cy}`;
          if (getMarkerPlayerHex(k3, k2) !== playerId || isBlockedHex(k3, k2)) {
            break;
          }
          visited.add(k3);
          forward.push({ x: cx, y: cy, z: cz });
          cx += dx;
          cy += dy;
          cz += dz;
        }

        // Walk backward
        const backward: Position[] = [];
        cx = sx - dx;
        cy = sy - dy;
        cz = sz - dz;
        while (Math.abs(cx) <= radius && Math.abs(cy) <= radius && Math.abs(cz) <= radius) {
          const k3 = `${cx},${cy},${cz}`;
          const k2 = `${cx},${cy}`;
          if (getMarkerPlayerHex(k3, k2) !== playerId || isBlockedHex(k3, k2)) {
            break;
          }
          visited.add(k3);
          backward.push({ x: cx, y: cy, z: cz });
          cx -= dx;
          cy -= dy;
          cz -= dz;
        }

        const totalLen = backward.length + 1 + forward.length;
        if (totalLen >= requiredLength) {
          const line: Position[] = new Array<Position>(totalLen);
          let idx = 0;
          for (let i = backward.length - 1; i >= 0; i--) {
            line[idx++] = backward[i];
          }
          line[idx++] = startPos;
          for (let i = 0; i < forward.length; i++) {
            line[idx++] = forward[i];
          }
          lines.push({
            positions: line,
            player: playerId,
            length: totalLen,
            direction,
          });
        }
      }
    } else {
      const sx = parsed.x;
      const sy = parsed.y;
      if (sx < 0 || sx >= size || sy < 0 || sy >= size) {
        continue;
      }
      const startKey = `${sx},${sy}`;
      if (isBlockedSquare(startKey)) {
        continue;
      }

      for (let d = 0; d < directions.length; d++) {
        const visited = visitedPerDir[d];
        if (visited.has(startKey)) {
          continue;
        }
        visited.add(startKey);

        const direction = directions[d];
        const dx = direction.x;
        const dy = direction.y;

        // Walk forward
        const forward: Position[] = [];
        let cx = on(sx + dx);
        let cy = on(sy + dy);
        while (cx >= 0 && cx < size && cy >= 0 && cy < size && forward.length + 1 < size) {
          const k = `${cx},${cy}`;
          if (getMarkerPlayerSquare(k) !== playerId || isBlockedSquare(k)) {
            break;
          }
          visited.add(k);
          forward.push({ x: cx, y: cy });
          cx = on(cx + dx);
          cy = on(cy + dy);
        }

        // Walk backward
        const backward: Position[] = [];
        cx = on(sx - dx);
        cy = on(sy - dy);
        while (cx >= 0 && cx < size && cy >= 0 && cy < size && forward.length + 1 < size) {
          const k = `${cx},${cy}`;
          if (getMarkerPlayerSquare(k) !== playerId || isBlockedSquare(k)) {
            break;
          }
          visited.add(k);
          backward.push({ x: cx, y: cy });
          cx = on(cx - dx);
          cy = on(cy - dy);
        }

        const totalLen = backward.length + 1 + forward.length;
        if (totalLen >= requiredLength) {
          const line: Position[] = new Array<Position>(totalLen);
          let idx = 0;
          for (let i = backward.length - 1; i >= 0; i--) {
            line[idx++] = backward[i];
          }
          line[idx++] = parsed;
          for (let i = 0; i < forward.length; i++) {
            line[idx++] = forward[i];
          }
          lines.push({
            positions: line,
            player: playerId,
            length: totalLen,
            direction,
          });
        }
      }
    }
  }

  return lines;
}
