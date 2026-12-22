import { GameState, Move, Position } from '../types/game';

/**
 * Shared local move-selection policy used by both the backend AI fallback
 * and the sandbox AI. Given a set of already-legal candidate moves for a
 * player, choose between placements, captures, and simple movements using
 * simple proportional weighting rather than hard preferences.
 *
 * Key behaviours:
 * - In movement / capture phases: randomly choose between capture moves
 *   and simple non-capturing moves in proportion to how many of each
 *   exist. Captures are *more likely* when plentiful, but not forced.
 * - In ring_placement: when both place_ring and non-placement moves
 *   (e.g. skip_placement) exist, randomly decide whether to place based
 *   on the ratio between the number of placement options and the number
 *   of non-placement moves.
 * - For swap_sides moves: evaluates the opening position strength and
 *   decides whether to swap based on P1's opening advantage.
 *
 * This helper is intentionally side-effect free so it can be used from
 * both server and client bundles without pulling in server-only logging
 * or services.
 */
export type LocalAIRng = () => number;

/**
 * Evaluate whether P2 should swap sides based on P1's opening position.
 * Returns a score where positive values favor swapping.
 */
function evaluateSwapOpportunity(
  gameState: GameState,
  randomness: number = 0,
  rng: LocalAIRng = Math.random
): number {
  // Only applies to 2-player games
  if (gameState.players.length !== 2) {
    return 0;
  }

  // Find P1's stacks (the opponent's position at time of swap).
  // Support both canonical Map<string, RingStack> and legacy plain-object test fixtures.
  const rawStacks = gameState.board.stacks;
  const allStacks =
    rawStacks instanceof Map
      ? Array.from(rawStacks.values())
      : Object.values(
          (rawStacks ?? {}) as Record<
            string,
            { controllingPlayer: number; position: Position; stackHeight: number }
          >
        );
  const p1Stacks = allStacks.filter((s) => s.controllingPlayer === 1);

  if (p1Stacks.length === 0) {
    return 0;
  }

  // Calculate center positions based on board type
  const centerPositions = getCenterPositions(gameState);
  let swapValue = 0;

  for (const stack of p1Stacks) {
    const posKey = `${stack.position.x},${stack.position.y}`;

    // High bonus for center stacks
    if (centerPositions.has(posKey)) {
      swapValue += 15.0;
    }

    // Adjacency bonus - check if near center
    const isNearCenter = isAdjacentToCenter(stack.position, centerPositions, gameState);
    if (isNearCenter) {
      swapValue += 3.0;
    }

    // Height bonus
    swapValue += stack.stackHeight * 2.0;
  }

  // Add optional randomness for training diversity using the injected RNG
  if (randomness > 0) {
    const noise = (rng() - 0.5) * randomness * 20;
    swapValue += noise;
  }

  return swapValue;
}

/**
 * Get center position keys for the board
 */
function getCenterPositions(gameState: GameState): Set<string> {
  const size = gameState.board.size;
  const centers = new Set<string>();

  if (gameState.board.type === 'square8' || gameState.board.type === 'square19') {
    // For square boards, center is the middle positions
    const mid = Math.floor(size / 2);
    if (size % 2 === 0) {
      // Even size: 4 center positions
      centers.add(`${mid - 1},${mid - 1}`);
      centers.add(`${mid - 1},${mid}`);
      centers.add(`${mid},${mid - 1}`);
      centers.add(`${mid},${mid}`);
    } else {
      // Odd size: 1 center position
      centers.add(`${mid},${mid}`);
    }
  } else if (gameState.board.type === 'hex8' || gameState.board.type === 'hexagonal') {
    // For hex boards in cube/axial coordinates, (0, 0, 0) is the center
    centers.add('0,0');
  }

  return centers;
}

/**
 * Check if a position is adjacent to any center position
 */
function isAdjacentToCenter(
  pos: Position,
  centerPositions: Set<string>,
  gameState: GameState
): boolean {
  const isHex = gameState.board.type === 'hex8' || gameState.board.type === 'hexagonal';
  const adjacentOffsets: ReadonlyArray<readonly [number, number]> = isHex
    ? [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
        [1, -1],
        [-1, 1],
      ]
    : [
        [-1, -1],
        [0, -1],
        [1, -1],
        [-1, 0],
        [1, 0],
        [-1, 1],
        [0, 1],
        [1, 1],
      ];

  for (const [dx, dy] of adjacentOffsets) {
    const adjX = pos.x + dx;
    const adjY = pos.y + dy;
    const adjKey = `${adjX},${adjY}`;
    if (centerPositions.has(adjKey)) {
      return true;
    }
  }

  return false;
}

export function chooseLocalMoveFromCandidates(
  playerNumber: number,
  gameState: GameState,
  candidates: Move[],
  rng: LocalAIRng,
  randomness: number = 0
): Move | null {
  if (!candidates.length) {
    return null;
  }

  // Handle swap_sides moves with strategic evaluation
  const swapMoves = candidates.filter((m) => m.type === 'swap_sides');
  const nonSwapMoves = candidates.filter((m) => m.type !== 'swap_sides');

  let workingCandidates = candidates;
  if (swapMoves.length > 0 && playerNumber === 2) {
    // Evaluate swap opportunity
    const swapValue = evaluateSwapOpportunity(gameState, randomness, rng);

    // Threshold: swap if opening is advantageous (positive value)
    // With randomness, this creates diversity in swap decisions
    if (swapValue > 0) {
      const swapMove = swapMoves[0];
      if (swapMove) return swapMove;
    }
    // Otherwise, continue with non-swap moves
    workingCandidates = nonSwapMoves;
  }

  if (!workingCandidates.length) {
    return null;
  }

  // Sort a shallow copy deterministically to ensure RNG parity between engines
  // without mutating the caller's candidates array.
  const sortedCandidates = [...workingCandidates].sort((a, b) => {
    if (a.type !== b.type) return a.type.localeCompare(b.type);

    // Compare 'from'
    if (a.from && b.from) {
      if (a.from.x !== b.from.x) return a.from.x - b.from.x;
      if (a.from.y !== b.from.y) return a.from.y - b.from.y;
      const az = a.from.z ?? 0;
      const bz = b.from.z ?? 0;
      if (az !== bz) return az - bz;
    } else if (a.from) return 1;
    else if (b.from) return -1;

    // Compare 'to'
    if (a.to && b.to) {
      if (a.to.x !== b.to.x) return a.to.x - b.to.x;
      if (a.to.y !== b.to.y) return a.to.y - b.to.y;
      const az = a.to.z ?? 0;
      const bz = b.to.z ?? 0;
      if (az !== bz) return az - bz;
    } else if (a.to) return 1;
    else if (b.to) return -1;

    // Compare 'captureTarget'
    if (a.captureTarget && b.captureTarget) {
      if (a.captureTarget.x !== b.captureTarget.x) return a.captureTarget.x - b.captureTarget.x;
      if (a.captureTarget.y !== b.captureTarget.y) return a.captureTarget.y - b.captureTarget.y;
      const az = a.captureTarget.z ?? 0;
      const bz = b.captureTarget.z ?? 0;
      if (az !== bz) return az - bz;
    } else if (a.captureTarget) return 1;
    else if (b.captureTarget) return -1;

    // Tie-break multi-ring placements on the same square
    const aCount = a.placementCount ?? 1;
    const bCount = b.placementCount ?? 1;
    if (aCount !== bCount) return aCount - bCount;

    return 0;
  });

  // Pre-bucket placement vs non-placement so we can reason about
  // placement decisions explicitly.
  const placementMoves = sortedCandidates.filter((m) => m.type === 'place_ring');
  const nonPlacementMoves = sortedCandidates.filter((m) => m.type !== 'place_ring');

  // === Ring placement weighting (place vs "do something else") ===
  //
  // When both placement and non-placement moves exist (e.g. optional
  // placement with skip_placement), decide probabilistically whether to
  // place a ring based on the ratio between the number of placement
  // options and the number of non-placement moves. Fewer placements vs
  // valid moves => lower chance of actually placing.
  if (
    gameState.currentPhase === 'ring_placement' &&
    placementMoves.length > 0 &&
    nonPlacementMoves.length > 0
  ) {
    const placementCount = placementMoves.length;
    const moveCount = nonPlacementMoves.length;
    const total = placementCount + moveCount;
    const r = rng() * total;

    const pool = r < placementCount ? placementMoves : nonPlacementMoves;
    const idx = Math.floor(rng() * pool.length);
    return pool[idx] ?? null;
  }

  // === Movement / capture weighting ===
  //
  // Separate movement/capture candidates so we can choose between
  // them explicitly. In earlier versions this was proportional to
  // counts; we now prioritise captures whenever they are available
  // so fallback play is tactically less blunder-prone.
  const captureMoves = nonPlacementMoves.filter(
    (m) => m.type === 'overtaking_capture' || m.type === 'continue_capture_segment'
  );

  const simpleMovementMoves = nonPlacementMoves.filter((m) => m.type === 'move_stack');

  let pool: Move[] = [];

  // Movement / capture / chain_capture phases: always prefer captures
  // when at least one capture is available, otherwise fall back to
  // simple non-capturing moves. This keeps the policy deterministic
  // (up to RNG tie-breaking within a bucket) while strongly
  // prioritising immediate material gain.
  if (
    gameState.currentPhase === 'movement' ||
    gameState.currentPhase === 'capture' ||
    gameState.currentPhase === 'chain_capture'
  ) {
    if (captureMoves.length > 0) {
      pool = captureMoves;
    } else if (simpleMovementMoves.length > 0) {
      pool = simpleMovementMoves;
    }
  }

  // Ring placement phase fallback: if we have only placements (no
  // non-placement alternative), always place. This covers mandatory
  // placement cases where skip_placement is not legal.
  if (!pool.length && gameState.currentPhase === 'ring_placement' && placementMoves.length > 0) {
    pool = placementMoves;
  }

  // Global fallback: if we still have not selected a bucket (e.g. phases
  // with only skips or other special moves), use the full candidate set so
  // we always return a legal move.
  if (!pool.length) {
    pool = sortedCandidates;
  }

  const randomIndex = Math.floor(rng() * pool.length);
  return pool[randomIndex] ?? null;
}
