/**
 * ═══════════════════════════════════════════════════════════════════════════
 * VictoryAggregate - Consolidated Victory Domain
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This aggregate consolidates all victory condition evaluation and tie-breaker
 * logic. It provides stateless evaluation of immediate victory conditions that
 * can be checked after any move.
 *
 * Rule Reference: Section 13 - Victory Conditions
 *
 * Key Rules:
 * - RR-CANON-R170: Points (multiplierScoring.ts), or enough eliminated rings in a classic game
 * - RR-CANON-R171: Territory control (minimum share and more than all opponents together,
 *   or the land target alone, R064)
 * - RR-CANON-R172: Last player standing (three full rounds, see below)
 * - RR-CANON-R173: Global stalemate and its tie-break
 * - RR-CANON-R174: Round without a real move (optional, counted in quietTurns.ts)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * ARCHITECTURAL NOTE: LPS Tracking Separation
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * The evaluateVictory() function in this module does NOT include round-based
 * LPS (Last-Player-Standing) detection (R172's full-round requirement).
 * This is intentional.
 *
 * Why LPS tracking is separate (in lpsTracking.ts):
 * 1. **State persistence**: LPS detection requires tracking state across turns
 *    (round index, exclusive player, consecutive round counts). This state
 *    persists across multiple moves and must be managed by the host engine.
 *
 * 2. **Stateless evaluation**: evaluateVictory() is a pure function that takes
 *    a snapshot of GameState and returns a verdict. It has no side effects and
 *    doesn't track turn-to-turn state. This makes it safe to call speculatively.
 *
 * 3. **Different timing**: evaluateVictory() checks immediate conditions (ring
 *    elimination, territory threshold, bare-board stalemate) that can trigger
 *    after any move. LPS evaluation requires updating tracking at each turn
 *    start, then checking victory conditions.
 *
 * To check both victory types, use the helper pattern:
 * ```typescript
 * import { evaluateVictory } from './aggregates/VictoryAggregate';
 * import { evaluateLpsVictory, updateLpsTracking } from './lpsTracking';
 *
 * // After each move:
 * const baseVerdict = evaluateVictory(state);
 * if (baseVerdict.isGameOver) { ... }
 *
 * // At turn start (interactive phases):
 * updateLpsTracking(lpsState, { currentPlayer, activePlayers, hasRealAction });
 * const lpsVerdict = evaluateLpsVictory({ gameState, lps, hasAnyRealAction, hasMaterial });
 * if (lpsVerdict.isVictory) { ... }
 * ```
 *
 * See: lpsTracking.ts for round-based LPS victory detection
 * See: scripts/selfplay-db-ts-replay.ts for evaluateVictoryWithLps() helper
 *
 * Design principles:
 * - Pure functions: No side effects, return new state
 * - Type safety: Full TypeScript typing
 * - Stateless: All state comes from GameState parameter
 */

import type { GameState, BoardState, BoardType, Position, Player } from '../../types/game';
import { positionToString, BOARD_CONFIGS } from '../../types/game';
import type { MovementBoardView } from '../core';
import { hasAnyLegalMoveOrCaptureFromOnBoard, computeTerritoryVictoryMinimum } from '../core';
import { departedSeats } from '../departures';
import { winningRingCount } from '../multiplierScoring';
import { rankPlayers } from '../rankPlayers';

// ═══════════════════════════════════════════════════════════════════════════
// Helper Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Count total rings for a player (rings on board + rings in hand).
 * This matches Python's _count_rings_for_player semantics.
 *
 * A player's rings on board includes ALL their rings, even if buried
 * in stacks controlled by other players.
 */
function countTotalRingsForPlayer(
  state: Pick<GameState, 'board' | 'players'>,
  playerNumber: number
): number {
  const player = state.players.find((p) => p.playerNumber === playerNumber);
  const ringsInHand = player?.ringsInHand ?? 0;

  let ringsOnBoard = 0;
  for (const stack of state.board.stacks.values()) {
    for (const ringOwner of stack.rings) {
      if (ringOwner === playerNumber) {
        ringsOnBoard++;
      }
    }
  }

  return ringsOnBoard + ringsInHand;
}

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Reason for game ending.
 */
export type VictoryReason =
  | 'ring_elimination'
  | 'territory_control'
  | 'last_player_standing'
  | 'game_completed'
  | 'tiebreaker_by_player_number';

/**
 * Result of evaluating victory conditions.
 */
export interface VictoryResult {
  /** True if the game has ended */
  isGameOver: boolean;
  /** Player number of the winner (undefined if draw or no winner) */
  winner?: number;
  /** Reason for the victory (undefined if game not over) */
  reason?: VictoryReason;
  /**
   * True when the result arises from a bare-board global stalemate where
   * rings remaining in hand are conceptually treated as eliminated for
   * tie-breaking purposes (FAQ Q11, §13.4).
   *
   * Hosts that persist elimination statistics (e.g. sandbox UI) may use
   * this flag to apply a hand→eliminated conversion before building a
   * final GameResult while keeping evaluateVictory itself side-effect free.
   */
  handCountsAsEliminated?: boolean;
  /** A full round without a real move ended the game (RR-CANON-R174). Stacks may be left. */
  quietRound?: true;
}

/**
 * Victory evaluation context (for extended queries).
 */
export interface VictoryEvaluationContext {
  /** Whether to include tie-breaker details */
  includeTieBreakers?: boolean;
  /** Whether to check for stalemate conditions */
  checkStalemate?: boolean;
}

/**
 * Detailed victory evaluation result with standings.
 */
export interface DetailedVictoryResult extends VictoryResult {
  /** Player standings in order (winner first) */
  standings?: Player[];
  /** Score breakdown by player */
  scores?: {
    [playerNumber: number]: {
      eliminatedRings: number;
      territorySpaces: number;
      markerCount: number;
    };
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Internal Helpers
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Check whether the specified player has at least one legal ring placement
 * on a bare board (no stacks present) that satisfies the no-dead-placement
 * rule. This is used only for structural terminality detection; it is not
 * a general-purpose placement enumerator.
 */
function hasAnyLegalPlacementOnBareBoard(state: GameState, playerNumber: number): boolean {
  const player = state.players.find((p) => p.playerNumber === playerNumber);
  if (!player || player.ringsInHand <= 0) {
    return false;
  }

  const board = state.board;
  const boardType: BoardType = board.type;
  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  const hexAltKey = (p: Position): string =>
    typeof p.z === 'number' ? `${p.x},${p.y}` : `${p.x},${p.y},${-p.x - p.y || 0}`;
  const isCollapsedAt = (p: Position): boolean => {
    const k = positionToString(p);
    return board.collapsedSpaces.has(k) || (isHex && board.collapsedSpaces.has(hexAltKey(p)));
  };
  const hasMarkerAt = (p: Position): boolean => {
    const k = positionToString(p);
    return board.markers.has(k) || (isHex && board.markers.has(hexAltKey(p)));
  };
  const getMarkerOwnerAt = (p: Position): number | undefined => {
    const k = positionToString(p);
    const m = board.markers.get(k) ?? (isHex ? board.markers.get(hexAltKey(p)) : undefined);
    return m?.player;
  };
  const getStackRecordAt = (p: Position) => {
    const k = positionToString(p);
    return board.stacks.get(k) ?? (isHex ? board.stacks.get(hexAltKey(p)) : undefined);
  };

  // Precondition: callers only invoke this when there are no stacks on the
  // board. Defensively handle unexpected stacks by delegating to the shared
  // movement helper anyway.
  const hasStacks = board.stacks.size > 0;

  let found = false;
  forEachBoardPosition(board, (pos) => {
    if (found) {
      return;
    }

    // Do not allow placement on collapsed territory or markers; stacks and
    // markers are mutually exclusive with territory under the board
    // invariants.
    if (isCollapsedAt(pos)) {
      return;
    }

    if (hasMarkerAt(pos)) {
      return;
    }

    // Build a minimal MovementBoardView over a hypothetical board that has
    // a single new stack at `pos` for the given player. When the board
    // unexpectedly contains stacks, we also expose them to the view so
    // no-dead-placement remains conservative.
    const hypotheticalKey = positionToString(pos);
    const hypotheticalAltKey = isHex ? hexAltKey(pos) : undefined;

    const view: MovementBoardView = {
      edges: board.edges,
      isValidPosition: (p) => isValidBoardPosition(boardType, board.size, p),
      isCollapsedSpace: isCollapsedAt,
      getStackAt: (p) => {
        const k = positionToString(p);
        if (
          k === hypotheticalKey ||
          (hypotheticalAltKey !== undefined && k === hypotheticalAltKey)
        ) {
          return {
            controllingPlayer: playerNumber,
            capHeight: 1,
            stackHeight: 1,
          };
        }
        if (!hasStacks) {
          return undefined;
        }
        const existing = getStackRecordAt(p);
        if (!existing) {
          return undefined;
        }
        return {
          controllingPlayer: existing.controllingPlayer,
          capHeight: existing.capHeight,
          stackHeight: existing.stackHeight,
        };
      },
      getMarkerOwner: getMarkerOwnerAt,
    };

    if (hasAnyLegalMoveOrCaptureFromOnBoard(boardType, pos, playerNumber, view)) {
      found = true;
    }
  });

  return found;
}

/**
 * Iterate over all valid positions on the board.
 */
function forEachBoardPosition(board: BoardState, fn: (pos: Position) => void): void {
  const size = board.size;

  if (board.type === 'hexagonal' || board.type === 'hex8') {
    // boardSize is the bounding box (2*radius + 1)
    const radius = (size - 1) / 2;
    for (let q = -radius; q <= radius; q++) {
      const r1 = Math.max(-radius, -q - radius);
      const r2 = Math.min(radius, -q + radius);
      for (let r = r1; r <= r2; r++) {
        const s = -q - r || 0;
        fn({ x: q, y: r, z: s });
      }
    }
  } else {
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        fn({ x, y });
      }
    }
  }
}

/**
 * Check if a position is valid for the given board type and size.
 */
function isValidBoardPosition(boardType: BoardType, size: number, position: Position): boolean {
  if (boardType === 'hexagonal' || boardType === 'hex8') {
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

/**
 * Count markers on the board for each player.
 */
function countMarkersByPlayer(state: GameState): Map<number, number> {
  const markerCounts = new Map<number, number>();

  for (const player of state.players) {
    markerCounts.set(player.playerNumber, 0);
  }

  for (const marker of state.board.markers.values()) {
    const owner = marker.player;
    const current = markerCounts.get(owner) ?? 0;
    markerCounts.set(owner, current + 1);
  }

  return markerCounts;
}

/**
 * Count collapsed territory spaces on the board for each player.
 *
 * Collapsed spaces are the authoritative territory source; ignore any
 * non-player owners (<= 0).
 */
function countTerritoryByPlayer(state: GameState): Map<number, number> {
  const territoryCounts = new Map<number, number>();

  for (const player of state.players) {
    territoryCounts.set(player.playerNumber, 0);
  }

  for (const owner of state.board.collapsedSpaces.values()) {
    if (typeof owner !== 'number' || owner <= 0) {
      continue;
    }
    const current = territoryCounts.get(owner) ?? 0;
    territoryCounts.set(owner, current + 1);
  }

  return territoryCounts;
}

// ═══════════════════════════════════════════════════════════════════════════
// Query Functions
// ═══════════════════════════════════════════════════════════════════════════

function eligiblePlayers(state: GameState): Player[] {
  // R185 keeps all territory and original thresholds but never awards
  // a threshold or stalemate victory to a player who left.
  const left = departedSeats(state);
  return left.length ? state.players.filter((p) => !left.includes(p.playerNumber)) : state.players;
}

/**
 * Territory minimum for an existing state (RR-CANON-R062-v2), matching Python's
 * get_state_territory_victory_minimum. Old states without the field must not
 * fall back to the legacy 2-player threshold, which in 3-4 player games is far
 * above floor(totalSpaces / numPlayers) + 1. Taking the smaller of the two
 * keeps deliberately lowered thresholds.
 */
function getTerritoryVictoryMinimum(state: GameState): number {
  const totalSpaces = BOARD_CONFIGS[state.boardType]?.totalSpaces ?? 64;
  const derived = computeTerritoryVictoryMinimum(
    totalSpaces,
    state.players.length,
    state.rulesOptions
  );
  return (
    state.territoryVictoryMinimum ?? Math.min(derived, state.territoryVictoryThreshold ?? derived)
  );
}

/**
 * The player who has won by territory. RR-CANON-R062-v2 needs both:
 *   a) Territory >= floor(totalSpaces / numPlayers) + 1 (territoryVictoryMinimum)
 *   b) Territory > sum of all opponent territories
 * With the land target alone (RR-CANON-R064) only a) counts, with its own number.
 *
 * Use board.collapsedSpaces as the authoritative source of territory counts.
 * This avoids relying on potentially stale territorySpaces counters and
 * matches the Python engine's victory check.
 */
function territoryWinner(state: GameState, players: Player[]): VictoryResult | null {
  const territoryCounts = countTerritoryByPlayer(state);
  const territoryMinimum = getTerritoryVictoryMinimum(state);
  const minimumAlone = state.rulesOptions?.landTarget === 'alone';

  for (const player of players) {
    const playerTerritory = territoryCounts.get(player.playerNumber) ?? 0;
    if (playerTerritory < territoryMinimum) {
      continue;
    }
    const opponentTerritory = state.players
      .filter((p) => p.playerNumber !== player.playerNumber)
      .reduce((sum, p) => sum + (territoryCounts.get(p.playerNumber) ?? 0), 0);
    if (minimumAlone || playerTerritory > opponentTerritory) {
      return {
        isGameOver: true,
        winner: player.playerNumber,
        reason: 'territory_control',
        handCountsAsEliminated: false,
      };
    }
  }
  return null;
}

/**
 * Canonical, side-effect-free victory evaluator for RingRift.
 *
 * Responsibilities:
 * - Primary victories:
 *   - Ring-elimination (Section 13.1) via GameState.victoryThreshold, in classic games only.
 *     Standard games are won by points: see `pointsWinner` in multiplierScoring.ts.
 *   - Territory-control (Section 13.2) via GameState.territoryVictoryMinimum and more
 *     territory than all opponents together (RR-CANON-R062).
 * - Structural terminality on a bare board:
 *   - If any player still has a legal ring placement (respecting the
 *     no-dead-placement rule via hasAnyLegalMoveOrCaptureFromOnBoard),
 *     the game is *not* over.
 *   - Otherwise apply the stalemate ladder (Section 13.4):
 *     territory → eliminated rings (including hand when appropriate) →
 *     markers → last actor → game_completed.
 *
 * This helper is shared by the backend RuleEngine, the shared GameEngine,
 * and the client sandbox so that victory semantics are defined in a single
 * place.
 *
 * Rule Reference: Section 13 - Victory Conditions
 *
 * @param state The current game state to evaluate
 * @returns Victory result indicating if game is over and why
 */
export function evaluateVictory(state: GameState): VictoryResult {
  const players = eligiblePlayers(state);
  if (!players || players.length === 0) {
    return { isGameOver: false };
  }

  // 1) Ring-elimination victory: a player reaches GameState.victoryThreshold
  // (RR-CANON-R061, classic games only). In 2-player games this equals the player's starting ring
  // supply; in 3–4 player games it scales with player count.
  const ringWinner = players.find((p) => p.eliminatedRings >= winningRingCount(state));
  if (ringWinner) {
    return {
      isGameOver: true,
      winner: ringWinner.playerNumber,
      reason: 'ring_elimination',
      handCountsAsEliminated: false,
    };
  }

  // 2) Territory-control victory per RR-CANON-R062-v2 or R064.
  const landWinner = territoryWinner(state, players);
  if (landWinner) return landWinner;

  // A finished game may have ended by a round without a real move (R174), with stacks
  // still on the board. During a game only the end of a turn decides that: until then
  // the count does not know the turn being played (see quietTurnsVictory).
  if (state.gameStatus !== 'active') {
    const quiet = evaluateQuietRound(state);
    if (quiet.isGameOver) return quiet;
  }

  // 3) The last player with rings still needs three rounds (R172), which the
  // hosts count (lpsTracking.ts). Only the optional explicit-v2 recording rules
  // end the game at once. A player's rings include those buried in stacks that
  // other players control.
  const playersWithStacks = new Set<number>();
  for (const stack of state.board.stacks.values()) {
    playersWithStacks.add(stack.controllingPlayer);
  }

  // The stack owner must be eligible (R185)
  if (state.rulesOptions?.turnProtocol === 'explicit-v2' && playersWithStacks.size === 1) {
    const stackOwner = Array.from(playersWithStacks)[0];
    const ownerIsEligible = players.some((p) => p.playerNumber === stackOwner);
    // Check if ALL other players have no material (total rings = 0)
    // This includes rings in hand AND rings on board (even if buried in opponent stacks)
    const othersHaveMaterial = players.some(
      (p) => p.playerNumber !== stackOwner && countTotalRingsForPlayer(state, p.playerNumber) > 0
    );
    if (ownerIsEligible && !othersHaveMaterial) {
      return {
        isGameOver: true,
        winner: stackOwner,
        reason: 'last_player_standing',
        handCountsAsEliminated: false,
      };
    }
  }

  // 4) Bare-board structural terminality & global stalemate.
  //
  // At this point no primary thresholds (rings/territory) or
  // last-player conditions have fired. Python's GameEngine._check_victory only applies
  // structural stalemate once there are **no stacks on the board**; trapped
  // positions with stacks are resolved canonically via ANM + forced
  // elimination (R200–R205), not by declaring an immediate stalemate.
  //
  // To keep TS aligned with Python, evaluateVictory must not end the game
  // while stacks remain on the board solely because all players are
  // currently blocked. Those positions are still non-terminal and must
  // be handled by the ANM/FE machinery in the turn orchestrator.
  if (state.board.stacks.size > 0) {
    return { isGameOver: false };
  }

  const anyRingsInHand = players.some((p) => p.ringsInHand > 0);
  let handCountsAsEliminated = false;

  if (anyRingsInHand) {
    // Check whether any player with rings in hand still has at least one
    // legal placement under the full no-dead-placement rule. If so, the
    // game is not yet structurally terminal: they may be able to re-enter
    // play once phases advance.
    const anyLegalPlacementForAnyPlayer = players.some(
      (p) => p.ringsInHand > 0 && hasAnyLegalPlacementOnBareBoard(state, p.playerNumber)
    );

    if (anyLegalPlacementForAnyPlayer) {
      return { isGameOver: false };
    }

    // Global stalemate on a bare board: some players hold rings in hand but
    // none of them has a legal placement. For tie-break purposes we
    // conceptually treat those rings as eliminated (hand → E) without
    // mutating the underlying GameState; hosts that care about persistent
    // elimination totals can mirror this via a separate helper.
    handCountsAsEliminated = true;
  }

  // At this point the board has no stacks and either nobody holds rings in
  // hand or no legal placements exist for any player. Apply the stalemate
  // ladder.
  return stalemateLadder(state, players, handCountsAsEliminated);
}

/**
 * RR-CANON-R173: who wins a game that ended without points, land or a last
 * player standing. `players` are those who did not leave.
 */
function stalemateLadder(
  state: GameState,
  players: Player[],
  handCountsAsEliminated: boolean
): VictoryResult {
  // First tie-breaker: territory spaces.
  const stalemateTerritoryCounts = countTerritoryByPlayer(state);
  const maxTerritory = Math.max(
    ...players.map((p) => stalemateTerritoryCounts.get(p.playerNumber) ?? 0)
  );
  const territoryLeaders = players.filter(
    (p) => (stalemateTerritoryCounts.get(p.playerNumber) ?? 0) === maxTerritory
  );

  if (territoryLeaders.length === 1 && maxTerritory > 0) {
    return {
      isGameOver: true,
      winner: territoryLeaders[0].playerNumber,
      reason: 'territory_control',
      handCountsAsEliminated,
    };
  }

  // Each later tie-breaker only compares the players still tied after the
  // earlier ones (a lexicographic ranking, as in the Python engine). It used
  // to rank all players at every step, so a player who lost the territory
  // comparison could still win on eliminated rings, markers or as last actor.

  // Second tie-breaker: eliminated rings, including rings remaining in hand
  // when we are in a global-stalemate case.
  const eliminationScore = (p: (typeof players)[number]) =>
    p.eliminatedRings + (handCountsAsEliminated ? p.ringsInHand : 0);
  const maxEliminated = Math.max(...territoryLeaders.map(eliminationScore));
  const eliminationLeaders = territoryLeaders.filter((p) => eliminationScore(p) === maxEliminated);

  if (eliminationLeaders.length === 1) {
    return {
      isGameOver: true,
      winner: eliminationLeaders[0].playerNumber,
      reason: 'ring_elimination',
      handCountsAsEliminated,
    };
  }

  // Third tie-breaker: remaining markers on the board.
  const markerCountsByPlayer: { [player: number]: number } = {};
  for (const p of players) {
    markerCountsByPlayer[p.playerNumber] = 0;
  }
  for (const marker of state.board.markers.values()) {
    const owner = marker.player;
    if (markerCountsByPlayer[owner] !== undefined) {
      markerCountsByPlayer[owner] += 1;
    }
  }

  const maxMarkers = Math.max(
    ...eliminationLeaders.map((p) => markerCountsByPlayer[p.playerNumber] ?? 0)
  );
  const markerLeaders = eliminationLeaders.filter(
    (p) => (markerCountsByPlayer[p.playerNumber] ?? 0) === maxMarkers
  );

  if (markerLeaders.length === 1) {
    return {
      isGameOver: true,
      winner: markerLeaders[0].playerNumber,
      reason: 'last_player_standing',
      handCountsAsEliminated,
    };
  }

  // Final tie-breaker (RR-CANON-R173): the tied player who most recently
  // completed a turn action. There is no seat-number fallback.
  const tiedPlayers = markerLeaders.map((p) => p.playerNumber);
  const lastTurnActor = getLastTurnActor(state, tiedPlayers);
  if (lastTurnActor === undefined) {
    // Unreachable from a standard start (every seat places a ring on its first
    // turn); only truncated or hand-built states get here. Never pick a seat.
    throw new Error(
      `Unresolved stalemate tie between players ${tiedPlayers.join(', ')}: ` +
        'no turn action by any tied player (RR-CANON-R173)'
    );
  }

  return {
    isGameOver: true,
    winner: lastTurnActor,
    reason: 'last_player_standing',
    handCountsAsEliminated,
  };
}

/** RR-CANON-R174: every player still in turn rotation had a turn without a real move. */
export function isQuietRound(
  state: Pick<GameState, 'board' | 'players' | 'rulesOptions' | 'quietTurns'>
): boolean {
  const idle = state.quietTurns?.idle ?? [];
  return (
    state.rulesOptions?.quietRound === 'ends-game' &&
    idle.length > 0 &&
    state.players.every(
      ({ playerNumber }) =>
        idle.includes(playerNumber) || countTotalRingsForPlayer(state, playerNumber) === 0
    )
  );
}

/** The end of the game by a full round without a real move (RR-CANON-R174). */
export function evaluateQuietRound(state: GameState): VictoryResult {
  const players = eligiblePlayers(state);
  if (!players.length || !isQuietRound(state)) return { isGameOver: false };
  return { ...stalemateLadder(state, players, true), quietRound: true };
}

/**
 * Move types that are turn actions for the RR-CANON-R173 final tie-break: the
 * RR-CANON-R074 turn actions plus recovery_slide. Bookkeeping no_*_action
 * moves, skips, swap_sides, departures, resignations and timeouts are not.
 * Mirrored by STALEMATE_TURN_ACTIONS in ai-service/app/utils/victory_type.py.
 */
const STALEMATE_TURN_ACTIONS: ReadonlySet<string> = new Set([
  'place_ring',
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
  'recovery_slide',
  'process_line',
  'choose_line_option',
  'choose_territory_option',
  'process_territory_region', // legacy alias of choose_territory_option
  'eliminate_rings_from_stack',
  'forced_elimination',
]);

/** The player among `candidates` whose turn action is latest in moveHistory. */
function getLastTurnActor(state: GameState, candidates: number[]): number | undefined {
  const moves = state.moveHistory ?? [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const { type, player } = moves[i];
    if (STALEMATE_TURN_ACTIONS.has(type) && candidates.includes(player)) {
      return player;
    }
  }
  return undefined;
}

/**
 * Check if the game has ended due to last player standing condition.
 *
 * @param state Current game state
 * @returns Victory result if last player standing condition met, null otherwise
 */
export function checkLastPlayerStanding(state: GameState): VictoryResult | null {
  const players = eligiblePlayers(state);
  if (!players || players.length < 2) {
    return null;
  }

  // Count players who still have stacks on the board
  const playersWithStacks = new Set<number>();
  for (const stack of state.board.stacks.values()) {
    playersWithStacks.add(stack.controllingPlayer);
  }

  // Count players who still have rings (on board or in hand)
  const playersWithRings = players.filter(
    (p) => p.ringsInHand > 0 || playersWithStacks.has(p.playerNumber)
  );

  // Only one player controls a stack or has rings in hand. This helper is a
  // material check. It is not RR-CANON-R172, which needs three full rounds
  // (lpsTracking.ts), and the rules give no immediate win for it.
  if (playersWithRings.length === 1) {
    return {
      isGameOver: true,
      winner: playersWithRings[0].playerNumber,
      reason: 'last_player_standing',
      handCountsAsEliminated: false,
    };
  }

  return null;
}

/**
 * Check if any player has reached the score threshold for victory.
 *
 * @param state Current game state
 * @returns Victory result if score threshold met, null otherwise
 */
export function checkScoreThreshold(state: GameState): VictoryResult | null {
  const players = eligiblePlayers(state);
  if (!players || players.length === 0) {
    return null;
  }

  // Check ring elimination threshold
  const ringWinner = players.find((p) => p.eliminatedRings >= winningRingCount(state));
  if (ringWinner) {
    return {
      isGameOver: true,
      winner: ringWinner.playerNumber,
      reason: 'ring_elimination',
      handCountsAsEliminated: false,
    };
  }

  return territoryWinner(state, players);
}

/**
 * A player's eliminated rings. The points of a standard game are in multiplierScoring.ts.
 *
 * @param state Current game state
 * @param playerNumber Player to calculate score for
 * @returns Player's score (eliminated rings count)
 */
export function getPlayerScore(state: GameState, playerNumber: number): number {
  const player = state.players.find((p) => p.playerNumber === playerNumber);
  if (!player) {
    return 0;
  }

  return player.eliminatedRings;
}

/**
 * Get the list of players still active in the game.
 *
 * @param state Current game state
 * @returns Array of players who still have rings in play
 */
export function getRemainingPlayers(state: GameState): Player[] {
  const players = state.players;
  if (!players || players.length === 0) {
    return [];
  }

  // Get players who have stacks on board
  const playersWithStacks = new Set<number>();
  for (const stack of state.board.stacks.values()) {
    playersWithStacks.add(stack.controllingPlayer);
  }

  // Return players who have any rings total (board + hand)
  // This includes rings buried in stacks controlled by other players
  return players.filter((p) => countTotalRingsForPlayer(state, p.playerNumber) > 0);
}

/**
 * Check if a specific player has been eliminated.
 *
 * A player is eliminated when they have 0 total rings (on board + in hand).
 * This matches Python's _is_player_eliminated semantics.
 *
 * IMPORTANT: A player's rings on board include ALL their rings, even if
 * buried in stacks controlled by other players.
 *
 * @param state Current game state
 * @param playerNumber Player to check
 * @returns True if player has no rings remaining (total rings = 0)
 */
export function isPlayerEliminated(state: GameState, playerNumber: number): boolean {
  const player = state.players.find((p) => p.playerNumber === playerNumber);
  if (!player) {
    return true; // Unknown player is treated as eliminated
  }

  // A player is eliminated when total rings (board + hand) = 0
  return countTotalRingsForPlayer(state, playerNumber) === 0;
}

/**
 * Determine the actor of the latest record of any kind. The stalemate ladder
 * does not use this (see getLastTurnActor). Preference order:
 *
 * 1. The actor of the last structured history entry, when available.
 * 2. The player of the last legacy moveHistory entry.
 * 3. The player immediately preceding currentPlayer in turn order.
 *
 * @param state Current game state
 * @returns Player number of last actor, or undefined if cannot be determined
 */
export function getLastActor(state: GameState): number | undefined {
  if (state.history && state.history.length > 0) {
    const lastEntry = state.history[state.history.length - 1];
    if (lastEntry && typeof lastEntry.actor === 'number') {
      return lastEntry.actor;
    }
  }

  if (state.moveHistory && state.moveHistory.length > 0) {
    const lastMove = state.moveHistory[state.moveHistory.length - 1];
    if (lastMove && typeof lastMove.player === 'number') {
      return lastMove.player;
    }
  }

  const players = state.players;
  if (!players || players.length === 0) {
    return undefined;
  }

  const currentIdx = players.findIndex((p) => p.playerNumber === state.currentPlayer);
  if (currentIdx === -1) {
    return players[0].playerNumber;
  }

  const lastIdx = (currentIdx - 1 + players.length) % players.length;
  return players[lastIdx].playerNumber;
}

/**
 * Evaluate victory with detailed standings and score breakdown.
 *
 * @param state Current game state
 * @param _ctx Optional context for detailed evaluation (reserved for future use)
 * @returns Detailed victory result with standings
 */
export function evaluateVictoryDetailed(
  state: GameState,
  _ctx?: VictoryEvaluationContext
): DetailedVictoryResult {
  const baseResult = evaluateVictory(state);
  const players = state.players;

  if (!players || players.length === 0) {
    return baseResult;
  }

  // Calculate marker counts
  const markerCounts = countMarkersByPlayer(state);
  const territoryCounts = countTerritoryByPlayer(state);

  // Build score breakdown
  const scores: DetailedVictoryResult['scores'] = {};
  for (const player of players) {
    const territorySpaces = territoryCounts.get(player.playerNumber) ?? 0;
    scores[player.playerNumber] = {
      eliminatedRings: player.eliminatedRings,
      territorySpaces,
      markerCount: markerCounts.get(player.playerNumber) ?? 0,
    };
  }

  // Standings follow the final-ranking cascade (RR-CANON-R177). Elimination
  // turns need the move list (see finalRanking.ts), so players level on the
  // first three steps stay together here in seat order.
  const handCounts = !!baseResult.handCountsAsEliminated;
  const { ranks } = rankPlayers(
    baseResult.winner,
    players.map((p) => ({
      playerNumber: p.playerNumber,
      territorySpaces: territoryCounts.get(p.playerNumber) ?? 0,
      eliminatedRings: p.eliminatedRings + (handCounts ? p.ringsInHand : 0),
      markersOnBoard: markerCounts.get(p.playerNumber) ?? 0,
      eliminationTurn: undefined,
    }))
  );
  const standings = [...players].sort((a, b) => ranks[a.playerNumber] - ranks[b.playerNumber]);

  return {
    ...baseResult,
    standings,
    scores,
  };
}

/**
 * True when a finished position is a global stalemate that turns rings in hand
 * into eliminated rings (RR-CANON-R173), or the end of a round without a real
 * move, which does the same (RR-CANON-R174). The state itself keeps them in hand,
 * so anything that reads final scores has to ask.
 */
export function handRingsCountAsEliminated(state: GameState): boolean {
  if (!state.players.some((p) => p.ringsInHand > 0)) return false;
  if (isQuietRound(state)) return true;
  if (state.board.stacks.size > 0) return false;
  if (checkScoreThreshold(state)) return false;
  return !eligiblePlayers(state).some(
    (p) => p.ringsInHand > 0 && hasAnyLegalPlacementOnBareBoard(state, p.playerNumber)
  );
}

/**
 * Get the count of eliminated rings for a specific player.
 *
 * @param state Current game state
 * @param playerNumber Player to get elimination count for
 * @returns Number of eliminated rings
 */
export function getEliminatedRingCount(state: GameState, playerNumber: number): number {
  const player = state.players.find((p) => p.playerNumber === playerNumber);
  return player?.eliminatedRings ?? 0;
}

/**
 * Get the count of territory spaces controlled by a specific player.
 *
 * @param state Current game state
 * @param playerNumber Player to get territory count for
 * @returns Number of territory spaces controlled
 */
export function getTerritoryCount(state: GameState, playerNumber: number): number {
  const counts = countTerritoryByPlayer(state);
  return counts.get(playerNumber) ?? 0;
}

/**
 * Get the count of markers on the board for a specific player.
 *
 * @param state Current game state
 * @param playerNumber Player to get marker count for
 * @returns Number of markers on board
 */
export function getMarkerCount(state: GameState, playerNumber: number): number {
  let count = 0;
  for (const marker of state.board.markers.values()) {
    if (marker.player === playerNumber) {
      count++;
    }
  }
  return count;
}

/**
 * Check if the victory threshold has been reached by any player.
 *
 * @param state Current game state
 * @returns True if any victory condition is met
 */
export function isVictoryThresholdReached(state: GameState): boolean {
  const result = evaluateVictory(state);
  return result.isGameOver;
}
