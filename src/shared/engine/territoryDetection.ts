import {
  BoardState,
  Territory,
  Position,
  RingStack,
  BOARD_CONFIGS,
  positionToString,
  stringToPosition,
} from '../types/game';

/** Minimal board shape needed for adjacency/position generation. */
type MinimalBoardConfig = Pick<BoardState, 'type' | 'size'>;

const adjacencyCache = new Map<string, Map<string, string[]>>();

function getAdjacencyGraph(boardType: string): Map<string, string[]> {
  const cached = adjacencyCache.get(boardType);
  if (cached) return cached;

  const graph = new Map<string, string[]>();
  const config = BOARD_CONFIGS[boardType as keyof typeof BOARD_CONFIGS];
  const adjType = config.territoryAdjacency;

  // Generate valid positions based on config
  const minimalBoard: MinimalBoardConfig = {
    type: boardType as BoardState['type'],
    size: config.size,
  };
  const positions = generateValidPositions(minimalBoard as BoardState);

  for (const posStr of positions) {
    const pos = stringToPosition(posStr);
    const neighbors = getNeighbors(pos, adjType, minimalBoard as BoardState);
    graph.set(posStr, neighbors.map(positionToString));
  }

  adjacencyCache.set(boardType, graph);
  return graph;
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

  // Check for disconnection with respect to each marker color
  for (const borderColor of markerColors) {
    const regions = findRegionsWithBorderColor(board, borderColor, activePlayers);
    disconnectedRegions.push(...regions);
  }

  // Also check for regions surrounded by only collapsed spaces and edges (no marker borders)
  const regionsWithoutMarkerBorder = findRegionsWithoutMarkerBorder(
    board,
    activePlayers,
    movingPlayer
  );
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
  const adjacencyGraph = getAdjacencyGraph(board.type);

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
  const adjacencyGraph = getAdjacencyGraph(board.type);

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
  const regionSet = new Set(regionSpaces.map(positionToString));
  const adjacencyType = BOARD_CONFIGS[board.type].territoryAdjacency;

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
      const neighbor = { x: x + dir.x, y: y + dir.y };
      if (isValidPosition(neighbor, board)) neighbors.push(neighbor);
    }
  } else if (adjacencyType === 'moore') {
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        const neighbor = { x: x + dx, y: y + dy };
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
