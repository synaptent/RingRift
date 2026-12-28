import {
  BoardState,
  Territory,
  Position,
  RingStack,
  BOARD_CONFIGS,
  positionToString,
  stringToPosition,
} from '../types/game';
import { edgesOf, squareOn, territoryAdjacencyOf } from './joinedEdges';

/** Minimal board shape needed for adjacency/position generation. */
type MinimalBoardConfig = Pick<BoardState, 'type' | 'size'>;

/** Boards of one type share a graph, unless their edges are joined. */
const graphKey = (board: BoardState): string =>
  board.edges ? `${board.type}|${board.edges}|${board.territoryJoins ?? 'sides'}` : board.type;

const adjacencyCache = new Map<string, Map<string, string[]>>();

function getAdjacencyGraph(board: BoardState): Map<string, string[]> {
  const boardType = board.type;
  const cached = adjacencyCache.get(graphKey(board));
  if (cached) return cached;

  const graph = new Map<string, string[]>();
  const config = BOARD_CONFIGS[boardType];
  const adjType = territoryAdjacencyOf(board);

  // Generate valid positions based on config
  const minimalBoard: MinimalBoardConfig = {
    type: boardType,
    size: config.size,
    ...edgesOf(board),
  };
  const positions = generateValidPositions(minimalBoard as BoardState);

  for (const posStr of positions) {
    const pos = stringToPosition(posStr);
    const neighbors = getNeighbors(pos, adjType, minimalBoard as BoardState);
    graph.set(posStr, neighbors.map(positionToString));
  }

  adjacencyCache.set(graphKey(board), graph);
  return graph;
}

/**
 * Index-based view of the cached adjacency graph: cell i is keys[i] (same
 * order as generateValidPositions), adj[i] lists neighbour indices in the same
 * order as the string graph.
 */
interface Topology {
  keys: string[];
  index: Map<string, number>;
  adj: number[][];
  coords: Position[];
}

const topologyCache = new Map<string, Topology>();

/**
 * Returns null when the board's size differs from the configured size the
 * cached graph is built for; callers then use the string-based legacy path.
 */
function getTopology(board: BoardState): Topology | null {
  const config = BOARD_CONFIGS[board.type as keyof typeof BOARD_CONFIGS];
  if (!config || config.size !== board.size) return null;
  const cached = topologyCache.get(graphKey(board));
  if (cached) return cached;

  const graph = getAdjacencyGraph(board);
  const keys = [...graph.keys()];
  const index = new Map<string, number>();
  keys.forEach((k, i) => index.set(k, i));
  const adj = keys.map((k) => (graph.get(k) as string[]).map((n) => index.get(n) as number));
  const coords = keys.map(stringToPosition);
  const topo: Topology = { keys, index, adj, coords };
  topologyCache.set(graphKey(board), topo);
  return topo;
}

function freshPosition(p: Position): Position {
  return p.z === undefined ? { x: p.x, y: p.y } : { x: p.x, y: p.y, z: p.z };
}

/** Per-call lookup tables over the topology. */
interface BoardMasks {
  collapsed: Uint8Array;
  /** Marker owner per cell, or -1 when the cell has no marker. */
  marker: Int32Array;
  /** Last flood that reached the cell (per-flood visited marks). */
  seen: Int32Array;
  floodId: number;
}

function buildMasks(topo: Topology, board: BoardState): BoardMasks {
  const n = topo.keys.length;
  const collapsed = new Uint8Array(n);
  const marker = new Int32Array(n).fill(-1);
  if (board.collapsedSpaces.size > 0 || board.markers.size > 0) {
    for (let i = 0; i < n; i++) {
      const key = topo.keys[i];
      if (board.collapsedSpaces.has(key)) collapsed[i] = 1;
      const m = board.markers.get(key);
      if (m) marker[i] = m.player;
    }
  }
  return { collapsed, marker, seen: new Int32Array(n), floodId: 0 };
}

/**
 * Flood fill from start over the cached graph. Pops (and marks visited) every
 * reachable cell, including border cells, in the same order as the legacy
 * queue-based fill, and returns the non-border cells in pop order.
 */
function floodFast(
  topo: Topology,
  masks: BoardMasks,
  start: number,
  borderColor: number | null,
  visited: Uint8Array
): number[] {
  const region: number[] = [];
  const id = ++masks.floodId;
  const { seen, collapsed, marker } = masks;
  const adj = topo.adj;
  const queue: number[] = [start];
  for (let head = 0; head < queue.length; head++) {
    const cur = queue[head];
    if (seen[cur] === id) continue;
    seen[cur] = id;
    visited[cur] = 1;
    if (collapsed[cur] === 1) continue;
    if (borderColor !== null && marker[cur] === borderColor) continue;
    region.push(cur);
    const neighbors = adj[cur];
    for (let j = 0; j < neighbors.length; j++) {
      const nb = neighbors[j];
      if (seen[nb] !== id) queue.push(nb);
    }
  }
  return region;
}

function representedPlayersFast(topo: Topology, board: BoardState, region: number[]): Set<number> {
  const represented = new Set<number>();
  for (const i of region) {
    const stack = board.stacks.get(topo.keys[i]);
    if (stack) represented.add(stack.controllingPlayer);
  }
  return represented;
}

function regionPositions(topo: Topology, region: number[]): Position[] {
  const out: Position[] = new Array(region.length);
  for (let i = 0; i < region.length; i++) out[i] = freshPosition(topo.coords[region[i]]);
  return out;
}

function findRegionsWithBorderColorFast(
  topo: Topology,
  masks: BoardMasks,
  board: BoardState,
  borderColor: number,
  activePlayers: Set<number>
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const n = topo.keys.length;
  const visited = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (visited[i] === 1) continue;
    if (masks.collapsed[i] === 1 || masks.marker[i] === borderColor) {
      visited[i] = 1;
      continue;
    }
    const region = floodFast(topo, masks, i, borderColor, visited);
    if (region.length === 0) continue;
    if (representedPlayersFast(topo, board, region).size < activePlayers.size) {
      disconnectedRegions.push({
        spaces: regionPositions(topo, region),
        controllingPlayer: borderColor,
        isDisconnected: true,
      });
    }
  }
  return disconnectedRegions;
}

function findRegionsWithoutMarkerBorderFast(
  topo: Topology,
  masks: BoardMasks,
  board: BoardState,
  activePlayers: Set<number>,
  movingPlayer: number
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const n = topo.keys.length;
  const visited = new Uint8Array(n);
  const inRegion = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (visited[i] === 1) continue;
    if (masks.collapsed[i] === 1) {
      visited[i] = 1;
      continue;
    }
    const region = floodFast(topo, masks, i, null, visited);
    if (region.length === 0) continue;
    for (const c of region) inRegion[c] = 1;
    const bordered = isBorderedByCollapsedOnlyFast(topo, masks, region, inRegion);
    for (const c of region) inRegion[c] = 0;
    if (!bordered) continue;
    const representedPlayers = representedPlayersFast(topo, board, region);
    if (representedPlayers.size < activePlayers.size) {
      const [solePlayer] = representedPlayers;
      disconnectedRegions.push({
        spaces: regionPositions(topo, region),
        controllingPlayer: representedPlayers.size === 1 ? solePlayer : movingPlayer,
        isDisconnected: true,
      });
    }
  }
  return disconnectedRegions;
}

function isBorderedByCollapsedOnlyFast(
  topo: Topology,
  masks: BoardMasks,
  region: number[],
  inRegion: Uint8Array
): boolean {
  for (const c of region) {
    const neighbors = topo.adj[c];
    for (let j = 0; j < neighbors.length; j++) {
      const nb = neighbors[j];
      if (inRegion[nb] === 1) continue;
      if (masks.collapsed[nb] === 1) continue;
      return false;
    }
  }
  return true;
}

/**
 * Find all disconnected regions on the board. Pass the moving player
 * when constructing decisions. A board-only scan can return an unattributed
 * (0) island until the actor is known. Never record that placeholder.
 * Rule Reference: Section 12.2 - Territory Disconnection
 */
export function findDisconnectedRegions(board: BoardState, movingPlayer = 0): Territory[] {
  const disconnectedRegions: Territory[] = [];

  // RR-CANON-R142: ActiveColors = ALL players with ANY ring on board (including buried)
  // This is different from controllingPlayer which only tracks the top ring
  const activePlayers = new Set<number>();
  for (const [, stack] of board.stacks) {
    if (stack?.rings) {
      // Add ALL ring owners in the stack, not just the controlling player
      for (const ringOwner of stack.rings) {
        activePlayers.add(ringOwner);
      }
    }
  }

  // RR-CANON-R142: Only exit if no rings exist on board at all
  // NOTE: We do NOT exit when only 1 active player - empty regions can still be
  // color-disconnected (RegionColors = {} is a strict subset of any non-empty ActiveColors)
  if (activePlayers.size === 0) {
    return [];
  }

  // Get all marker colors present on board
  const markerColors = new Set<number>();
  for (const [, marker] of board.markers) {
    markerColors.add(marker.player);
  }

  const topo = getTopology(board);
  const masks = topo ? buildMasks(topo, board) : null;

  // Check for disconnection with respect to each marker color
  for (const borderColor of markerColors) {
    const regions =
      topo && masks
        ? findRegionsWithBorderColorFast(topo, masks, board, borderColor, activePlayers)
        : findRegionsWithBorderColor(board, borderColor, activePlayers);
    disconnectedRegions.push(...regions);
  }

  // Also check for regions surrounded by only collapsed spaces and edges (no marker borders)
  const regionsWithoutMarkerBorder =
    topo && masks
      ? findRegionsWithoutMarkerBorderFast(topo, masks, board, activePlayers, movingPlayer)
      : findRegionsWithoutMarkerBorder(board, activePlayers, movingPlayer);
  disconnectedRegions.push(...regionsWithoutMarkerBorder);

  // An island behind collapsed cells is discovered once for every unrelated
  // marker color, then again without a marker border. R144 offers one choice
  // per set of cells. Keep discovery order and distinct overlapping regions.
  if (disconnectedRegions.length < 2) return disconnectedRegions;
  // Keep the first cell order, but prefer the final collapsed-only
  // attribution. Unrelated markers elsewhere cannot own this island.
  const distinct = new Map<string, Territory>();
  for (const region of disconnectedRegions) {
    const key = region.spaces.map(positionToString).sort().join('|');
    const prior = distinct.get(key);
    if (prior) prior.controllingPlayer = region.controllingPlayer;
    else distinct.set(key, region);
  }
  return [...distinct.values()];
}

function findRegionsWithBorderColor(
  board: BoardState,
  borderColor: number,
  activePlayers: Set<number>
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const visited = new Set<string>();
  const validPositions = generateValidPositions(board);

  for (const posStr of validPositions) {
    if (visited.has(posStr)) continue;

    const position = stringToPosition(posStr);

    // Skip if this is a border (collapsed or borderColor marker)
    if (isCollapsedSpace(position, board)) {
      visited.add(posStr);
      continue;
    }

    const marker = getMarker(position, board);
    if (marker === borderColor) {
      visited.add(posStr);
      continue;
    }

    // Find connected region using flood fill
    const region = exploreRegionWithBorderColor(position, board, borderColor, visited);

    if (region.length === 0) continue;

    // Check representation
    const representedPlayers = getRepresentedPlayers(region, board);

    if (representedPlayers.size < activePlayers.size) {
      // Region is bounded by borderColor markers; attribute control to that player.
      disconnectedRegions.push({
        spaces: region,
        controllingPlayer: borderColor,
        isDisconnected: true,
      });
    }
  }

  return disconnectedRegions;
}

function findRegionsWithoutMarkerBorder(
  board: BoardState,
  activePlayers: Set<number>,
  movingPlayer: number
): Territory[] {
  const disconnectedRegions: Territory[] = [];
  const visited = new Set<string>();
  const validPositions = generateValidPositions(board);

  for (const posStr of validPositions) {
    if (visited.has(posStr)) continue;

    const position = stringToPosition(posStr);

    if (isCollapsedSpace(position, board)) {
      visited.add(posStr);
      continue;
    }

    const region = exploreRegionWithoutMarkerBorder(position, board, visited);

    if (region.length === 0) continue;

    if (!isRegionBorderedByCollapsedOnly(region, board)) {
      continue;
    }

    const representedPlayers = getRepresentedPlayers(region, board);

    if (representedPlayers.size < activePlayers.size) {
      // R142 uses a strict subset, including zero or multiple represented
      // players. With no marker border, tag the claim with the moving
      // player unless there is a single represented color. R143 separately
      // checks that the actor can pay from outside this region.
      const [solePlayer] = representedPlayers;
      disconnectedRegions.push({
        spaces: region,
        controllingPlayer: representedPlayers.size === 1 ? solePlayer : movingPlayer,
        isDisconnected: true,
      });
    }
  }

  return disconnectedRegions;
}

function exploreRegionWithBorderColor(
  startPosition: Position,
  board: BoardState,
  borderColor: number,
  visited: Set<string>
): Position[] {
  const region: Position[] = [];
  const startKey = positionToString(startPosition);
  const queue: string[] = [startKey];
  const localVisited = new Set<string>();
  const adjacencyGraph = getAdjacencyGraph(board);

  while (queue.length > 0) {
    const currentKey = queue.shift();
    if (!currentKey) continue;

    if (localVisited.has(currentKey)) continue;
    localVisited.add(currentKey);
    visited.add(currentKey);

    // Check if this is a border
    // Optimization: check directly against board maps using string key
    if (board.collapsedSpaces.has(currentKey)) continue;

    const marker = board.markers.get(currentKey);
    if (marker?.player === borderColor) continue;

    // This space is part of the region
    region.push(stringToPosition(currentKey));

    // Explore neighbors using cached graph
    const neighbors = adjacencyGraph.get(currentKey);
    if (neighbors) {
      for (const neighborKey of neighbors) {
        if (!localVisited.has(neighborKey)) {
          queue.push(neighborKey);
        }
      }
    }
  }

  return region;
}

function exploreRegionWithoutMarkerBorder(
  startPosition: Position,
  board: BoardState,
  visited: Set<string>
): Position[] {
  const region: Position[] = [];
  const startKey = positionToString(startPosition);
  const queue: string[] = [startKey];
  const localVisited = new Set<string>();
  const adjacencyGraph = getAdjacencyGraph(board);

  while (queue.length > 0) {
    const currentKey = queue.shift();
    if (!currentKey) continue;

    if (localVisited.has(currentKey)) continue;
    localVisited.add(currentKey);
    visited.add(currentKey);

    // Check if this is a border (only collapsed spaces)
    if (board.collapsedSpaces.has(currentKey)) continue;

    // This space is part of the region
    region.push(stringToPosition(currentKey));

    // Explore neighbors using cached graph
    const neighbors = adjacencyGraph.get(currentKey);
    if (neighbors) {
      for (const neighborKey of neighbors) {
        if (!localVisited.has(neighborKey)) {
          queue.push(neighborKey);
        }
      }
    }
  }

  return region;
}

/**
 * Before deduplication a collapsed-only component was also returned by a
 * flood fill for each marker colour elsewhere on the board. That fill
 * could only have returned these exact cells if none contained its colour.
 * Caller first checks that the region is a legal, payable R143 option.
 */
export function matchesLegacyIslandLabel(
  board: BoardState,
  cells: Position[],
  label: number
): boolean {
  return (
    label > 0 &&
    [...board.markers.values()].some((m) => m.player === label) &&
    !cells.some((p) => getMarker(p, board) === label) &&
    isRegionBorderedByCollapsedOnly(cells, board)
  );
}

function isRegionBorderedByCollapsedOnly(regionSpaces: Position[], board: BoardState): boolean {
  const topo = getTopology(board);
  if (topo) {
    const cells: number[] = [];
    for (const space of regionSpaces) {
      const idx = topo.index.get(positionToString(space));
      if (idx === undefined) {
        cells.length = 0;
        break;
      }
      cells.push(idx);
    }
    if (cells.length === regionSpaces.length) {
      const inRegion = new Set<number>(cells);
      for (const c of cells) {
        for (const nb of topo.adj[c]) {
          if (inRegion.has(nb)) continue;
          if (board.collapsedSpaces.has(topo.keys[nb])) continue;
          return false;
        }
      }
      return true;
    }
  }
  return isRegionBorderedByCollapsedOnlyLegacy(regionSpaces, board);
}

function isRegionBorderedByCollapsedOnlyLegacy(
  regionSpaces: Position[],
  board: BoardState
): boolean {
  const regionSet = new Set(regionSpaces.map(positionToString));
  const adjacencyType = territoryAdjacencyOf(board);

  for (const space of regionSpaces) {
    const neighbors = getNeighbors(space, adjacencyType, board);
    for (const neighbor of neighbors) {
      const neighborKey = positionToString(neighbor);

      if (regionSet.has(neighborKey)) continue;

      if (!isValidPosition(neighbor, board)) continue; // Edge is OK

      if (isCollapsedSpace(neighbor, board)) continue; // Collapsed is OK

      if (getMarker(neighbor, board) !== undefined) {
        return false;
      }

      return false;
    }
  }

  return true;
}

function getRepresentedPlayers(regionSpaces: Position[], board: BoardState): Set<number> {
  const represented = new Set<number>();

  for (const space of regionSpaces) {
    const stack = getStack(space, board);
    if (stack) {
      represented.add(stack.controllingPlayer);
    }
  }

  return represented;
}

// Helpers

function generateValidPositions(board: BoardState): Set<string> {
  const positions = new Set<string>();
  const size = board.size;

  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      const r1 = Math.max(-radius, -q - radius);
      const r2 = Math.min(radius, -q + radius);
      for (let r = r1; r <= r2; r++) {
        const s = -q - r;
        positions.add(positionToString({ x: q, y: r, z: s }));
      }
    }
  } else {
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        positions.add(positionToString({ x, y }));
      }
    }
  }
  return positions;
}

function isValidPosition(position: Position, board: BoardState): boolean {
  const size = board.size;
  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    const q = position.x;
    const r = position.y;
    const s = position.z || -q - r;
    return (
      Math.abs(q) <= radius && Math.abs(r) <= radius && Math.abs(s) <= radius && q + r + s === 0
    );
  } else {
    return position.x >= 0 && position.x < size && position.y >= 0 && position.y < size;
  }
}

function getNeighbors(position: Position, adjacencyType: string, board: BoardState): Position[] {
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
      const neighbor = { x: x + dir.x, y: y + dir.y, z: (z || 0) + dir.z };
      if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
    }
  } else if (adjacencyType === 'von_neumann') {
    const directions = [
      { x: 0, y: 1 },
      { x: 1, y: 0 },
      { x: 0, y: -1 },
      { x: -1, y: 0 },
    ];
    for (const dir of directions) {
      const neighbor = squareOn(board, { x: x + dir.x, y: y + dir.y });
      if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
    }
  } else if (adjacencyType === 'moore') {
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        const neighbor = squareOn(board, { x: x + dx, y: y + dy });
        if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
      }
    }
  }
  return neighbors;
}

function getMarker(position: Position, board: BoardState): number | undefined {
  const posKey = positionToString(position);
  const marker = board.markers.get(posKey);
  return marker?.player;
}

function isCollapsedSpace(position: Position, board: BoardState): boolean {
  const posKey = positionToString(position);
  return board.collapsedSpaces.has(posKey);
}

function getStack(position: Position, board: BoardState): RingStack | undefined {
  const posKey = positionToString(position);
  return board.stacks.get(posKey);
}
