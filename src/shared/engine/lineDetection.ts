import { BoardState, BoardType, LineInfo, Position, stringToPosition } from '../types/game';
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

/** A board read from JSON can hold plain objects instead of maps. */
function mapOf<T>(entries: Map<string, T> | Record<string, T>): Map<string, T> {
  return entries instanceof Map ? entries : new Map(Object.entries(entries));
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
  const radius = (size - 1) / 2;
  const on = coordinateOn(board);

  const markers = mapOf(board.markers);
  const stacks = mapOf(board.stacks);
  const collapsedSpaces = mapOf(board.collapsedSpaces);

  const inside = isHex
    ? (x: number, y: number) =>
        Math.abs(x) <= radius && Math.abs(y) <= radius && Math.abs(x + y) <= radius
    : (x: number, y: number) => x >= 0 && x < size && y >= 0 && y < size;

  // A hex space can also be stored under its first two coordinates.
  const isBlocked = (key: string, short: string): boolean =>
    collapsedSpaces.has(key) ||
    stacks.get(key) !== undefined ||
    (isHex && (collapsedSpaces.has(short) || stacks.get(short) !== undefined));

  /** The player's markers from (x, y) on, without that space, up to the first gap. */
  const walk = (
    x: number,
    y: number,
    dx: number,
    dy: number,
    player: number,
    limit: number,
    visited: Set<string>
  ): Position[] => {
    const found: Position[] = [];
    while (found.length < limit) {
      x = on(x + dx);
      y = on(y + dy);
      if (!inside(x, y)) break;
      const short = `${x},${y}`;
      const z = 0 - x - y;
      const key = isHex ? `${short},${z}` : short;
      const marker = markers.get(key) ?? (isHex ? markers.get(short) : undefined);
      if (marker?.player !== player || isBlocked(key, short)) break;
      visited.add(key);
      found.push(isHex ? { x, y, z } : { x, y });
    }
    return found;
  };

  for (const [posStr, { player }] of markers) {
    if (filterPlayer !== undefined && player !== filterPlayer) {
      continue;
    }

    const parsed = stringToPosition(posStr);
    const { x, y } = parsed;
    if (!inside(x, y) || (isHex && parsed.z !== undefined && x + y + parsed.z !== 0)) {
      continue;
    }
    const start = isHex && parsed.z === undefined ? { x, y, z: 0 - x - y } : parsed;
    const short = `${x},${y}`;
    const startKey = isHex ? `${short},${start.z}` : short;
    if (isBlocked(startKey, short)) {
      continue;
    }

    for (let d = 0; d < directions.length; d++) {
      const visited = visitedPerDir[d];
      if (visited.has(startKey)) {
        continue;
      }
      visited.add(startKey);

      // On a joined board a full row must not be counted around the board twice.
      const direction = directions[d];
      const { x: dx, y: dy } = direction;
      const forward = walk(x, y, dx, dy, player, size - 1, visited);
      const backward = walk(x, y, 0 - dx, 0 - dy, player, size - 1 - forward.length, visited);

      const length = backward.length + 1 + forward.length;
      if (length >= requiredLength) {
        lines.push({
          positions: [...backward.reverse(), start, ...forward],
          player,
          length,
          direction,
        });
      }
    }
  }

  return lines;
}
