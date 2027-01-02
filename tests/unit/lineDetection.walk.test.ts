/**
 * Lines on many random boards, against the plain definition: along each axis,
 * every longest run of one player's markers that is long enough, with no stack
 * and no collapsed space in it.
 */
import { findAllLines, findLinesForPlayer } from '../../src/shared/engine/lineDetection';
import { getEffectiveLineLengthThreshold } from '../../src/shared/engine/rulesConfig';
import { positionToString } from '../../src/shared/types/game';
import type { BoardState, BoardType, Position } from '../../src/shared/types/game';

const AXES = [
  [1, 0],
  [1, 1],
  [0, 1],
  [1, -1],
];
const HEX_AXES = [
  [1, 0],
  [1, -1],
  [0, -1],
];
const SIZES = { square8: 8, square10: 10, square19: 19, hex8: 9, hexagonal: 25 };

/** The same numbers on every run. */
function numbers(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff;
    return state / 0x80000000;
  };
}

function spacesOf(type: BoardType, size: number): Position[] {
  const hex = type === 'hex8' || type === 'hexagonal';
  const low = hex ? -(size - 1) / 2 : 0;
  const all: Position[] = [];
  for (let x = low; x < low + size; x++) {
    for (let y = low; y < low + size; y++) {
      if (!hex) all.push({ x, y });
      else if (Math.abs(x + y) <= -low) all.push({ x, y, z: -x - y || 0 });
    }
  }
  return all;
}

function randomBoard(type: BoardType, seed: number, joined: boolean) {
  const next = numbers(seed);
  const board = {
    type,
    size: SIZES[type as keyof typeof SIZES],
    markers: new Map(),
    stacks: new Map(),
    collapsedSpaces: new Map(),
    formedLines: [],
    eliminatedRings: {},
    ...(joined && { edges: 'joined' }),
  } as unknown as BoardState;
  const second = 0.5 + next() / 2;
  // Markers in random order: a line can be found from any of its spaces.
  const spaces = spacesOf(type, board.size).map((space) => ({ space, at: next() }));
  for (const { space } of spaces.sort((a, b) => a.at - b.at)) {
    const key = positionToString(space);
    const kind = next();
    if (kind < 0.85) {
      const player = next() < second ? 1 : 2;
      board.markers.set(key, { player, position: space, type: 'regular' });
    }
    if (kind > 0.82 && kind < 0.9) board.stacks.set(key, { rings: [1] } as never);
    if (kind < 0.02 || kind > 0.97) board.collapsedSpaces.set(key, 1);
  }
  return board;
}

/** Each line as its player, axis and spaces, with the spaces sorted. */
function expected(board: BoardState, players: number): string[] {
  const hex = board.type === 'hex8' || board.type === 'hexagonal';
  const on = (n: number) => (board.edges ? (n + board.size) % board.size : n);
  const owner = (x: number, y: number) => {
    const key = hex ? `${x},${y},${-x - y || 0}` : `${x},${y}`;
    if (board.stacks.has(key) || board.collapsedSpaces.has(key)) return undefined;
    return board.markers.get(key)?.player;
  };
  const long = getEffectiveLineLengthThreshold(board.type, players);
  const lines = new Set<string>();
  for (const { x, y } of spacesOf(board.type, board.size)) {
    const player = owner(x, y);
    if (player === undefined) continue;
    for (const [dx, dy] of hex ? HEX_AXES : AXES) {
      const run = new Set([`${x},${y}`]);
      for (const sign of [1, -1]) {
        for (let n = 1; n < board.size; n++) {
          const at = [on(x + sign * n * dx), on(y + sign * n * dy)] as const;
          if (owner(...at) !== player) break;
          run.add(at.join());
        }
      }
      if (run.size >= long) lines.add(`${player} ${dx},${dy}: ${[...run].sort().join(' ')}`);
    }
  }
  return [...lines].sort();
}

const found = (lines: ReturnType<typeof findAllLines>) =>
  lines
    .map(({ player, direction, positions }) => {
      const spaces = positions.map(({ x, y }) => `${x},${y}`).sort();
      return `${player} ${direction.x},${direction.y}: ${spaces.join(' ')}`;
    })
    .sort();

const asObjects = (board: BoardState) =>
  ({
    ...board,
    markers: Object.fromEntries(board.markers),
    stacks: Object.fromEntries(board.stacks),
    collapsedSpaces: Object.fromEntries(board.collapsedSpaces),
  }) as unknown as BoardState;

describe.each([
  ['square8', false],
  ['square8', true],
  ['square10', false],
  ['square19', false],
  ['hex8', false],
  ['hexagonal', false],
] as const)('lines on %s, joined sides: %s', (type, joined) => {
  const boards = Array.from(
    { length: type === 'hexagonal' || type === 'square19' ? 8 : 40 },
    (_, n) => randomBoard(type as BoardType, n + 1, joined)
  );

  it.each([2, 3, 4])('finds every line once with %i players', (players) => {
    let total = 0;
    for (const board of boards) {
      const lines = findAllLines(board, players);
      expect(found(lines)).toEqual(expected(board, players));
      total += lines.length;
      for (const { length, positions, direction } of lines) {
        expect(positions).toHaveLength(length);
        positions.slice(1).forEach((to, i) => {
          const wrap = (n: number) => (joined ? (n + board.size) % board.size : n);
          const from = positions[i];
          expect([to.x, to.y]).toEqual([wrap(from.x + direction.x), wrap(from.y + direction.y)]);
        });
      }
    }
    expect(total).toBeGreaterThan(20);
  });

  it('gives the same lines for a board of plain objects and for one player', () => {
    for (const board of boards) {
      const lines = findAllLines(board, 2);
      expect(findAllLines(asObjects(board), 2)).toEqual(lines);
      for (const player of [1, 2]) {
        expect(findLinesForPlayer(board, player, 2)).toEqual(
          lines.filter((line) => line.player === player)
        );
      }
    }
  });
});

it('counts a full row of a joined board once', () => {
  const board = randomBoard('square8', 1, true);
  board.markers.clear();
  board.stacks.clear();
  board.collapsedSpaces.clear();
  for (let x = 0; x < 8; x++) {
    board.markers.set(`${x},3`, { player: 1, position: { x, y: 3 }, type: 'regular' });
  }
  const lines = findAllLines(board, 2);
  expect(lines.map((line) => line.length)).toEqual([8]);
});

it('reads hex spaces stored under two coordinates', () => {
  const board = randomBoard('hex8', 1, false);
  board.markers.clear();
  board.stacks.clear();
  board.collapsedSpaces.clear();
  for (let x = -2; x <= 2; x++) {
    board.markers.set(`${x},1`, { player: 2, position: { x, y: 1 }, type: 'regular' });
  }
  const spaces = [-2, -1, 0, 1, 2].map((x) => ({ x, y: 1, z: -x - 1 || 0 }));
  expect(findAllLines(board, 2).map((line) => line.positions)).toEqual([spaces]);
  board.collapsedSpaces.set('0,1', 1);
  expect(findAllLines(board, 2)).toEqual([]);
});
