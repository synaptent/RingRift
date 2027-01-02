/**
 * Shared Last-Player-Standing (LPS) tracking helpers for RingRift engine.
 *
 * The LPS victory condition (R172) fires when exactly one player has any real
 * actions available for THREE CONSECUTIVE full rounds while all other players
 * with material are blocked. After the third round completes, the exclusive
 * player wins by LPS at the start of their next turn, if they can still act.
 *
 * Real actions are: ring placement, non-capture movement, and overtaking capture.
 * Non-real actions (do not count for LPS): recovery_slide, forced_elimination,
 * and bookkeeping/post-processing decisions (no_*, line/territory processing).
 *
 * Distinction between voluntary skips and forced no-ops (per RR-CANON-R073):
 * - **Forced no-ops (NO_*_ACTION)**: Player entered a phase with no options.
 *   These are bookkeeping moves indicating "player had no choice". Do NOT count
 *   as having "real actions available" for LPS purposes.
 * - **Voluntary skips (SKIP_*)**: Player chose to forgo an available action.
 *   These indicate "player had a choice but declined". For LPS purposes, having
 *   a voluntary skip available means the player has agency.
 *
 * For FORCED ELIMINATION gating (per RR-CANON-R072/R100), the criterion is
 * different: did the player make any BOARD STATE CHANGE during their turn?
 * Voluntary skips do NOT change the board and thus do NOT prevent forced
 * elimination from triggering.
 *
 * @module lpsTracking
 *
 * Rule Reference: RR-CANON R172 (Last Player Standing Victory)
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * ARCHITECTURAL NOTE: Separation from VictoryAggregate
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * LPS tracking is intentionally separate from VictoryAggregate.evaluateVictory()
 * because it requires **stateful round tracking** that persists across turns:
 *
 * - evaluateVictory() is stateless: takes GameState, returns verdict
 * - LPS tracking is stateful: maintains round counters, exclusive player history
 *
 * The LpsTrackingState must be stored and managed by the host engine (GameEngine,
 * ClientSandboxEngine) since it's not part of the wire-serializable GameState.
 *
 * Usage pattern:
 * 1. Host engine maintains LpsTrackingState instance
 * 2. At each interactive turn start, call updateLpsTracking()
 * 3. After updating, call evaluateLpsVictory() to check for LPS win
 * 4. Combine with evaluateVictory() for complete victory detection
 *
 * See: VictoryAggregate.ts for immediate (stateless) victory detection
 * See: scripts/selfplay-db-ts-replay.ts for evaluateVictoryWithLps() helper
 */

import type { GameState, GamePhase, GameResult } from '../types/game';
import { departedSeats } from './departures';

/**
 * Phases where LPS tracking is active (interactive phases only).
 */
const LPS_ACTIVE_PHASES: GamePhase[] = ['ring_placement', 'movement', 'capture', 'chain_capture'];

/**
 * The rounds that start at one seat (RR-CANON-R172).
 */
export interface LpsCount {
  /** Player -> had a real action, for each turn of the open round. Empty once the seat is out. */
  turns: Map<number, boolean>;
  /** Completed rounds in a row in which only `player` had a real action. */
  rounds: number;
  player: number | null;
  /** The seat is out, and its completed rounds have had their one turn of `player` to win. */
  spent: boolean;
}

/**
 * Internal state for tracking last-player-standing rounds.
 *
 * A full round is any contiguous cycle in which each player still in rotation
 * takes one turn, whichever seat it starts at. So one count runs from each
 * starting seat. The single-value fields report one of them: the one that can
 * win on this turn, or else the longest.
 *
 * This is kept separate from GameState so it can be managed internally by
 * host engines without affecting wire formats or snapshots.
 */
export interface LpsTrackingState {
  /** One count of rounds per starting seat. */
  counts: Map<number, LpsCount>;

  /**
   * Current round index. Incremented when a new round begins.
   */
  roundIndex: number;

  /**
   * Map from player number to whether they had any real actions
   * available at the start of their most recent turn in this round.
   */
  currentRoundActorMask: Map<number, boolean>;

  /**
   * The first active player seen in the current round.
   * Used to detect when we've cycled back to start a new round.
   */
  currentRoundFirstPlayer: number | null;

  /**
   * If exactly one player had real actions in the most recently completed
   * round, their player number is stored here. Otherwise null.
   */
  exclusivePlayerForCompletedRound: number | null;

  /**
   * Number of consecutive completed rounds where the same player was the
   * exclusive real-action holder. LPS victory requires 3 consecutive rounds.
   */
  consecutiveExclusiveRounds: number;

  /**
   * The player who has been exclusive for consecutive rounds. Tracked
   * separately to detect when the exclusive player changes (resetting count).
   */
  consecutiveExclusivePlayer: number | null;
}

/**
 * Create a fresh LPS tracking state.
 */
export function createLpsTrackingState(): LpsTrackingState {
  return {
    counts: new Map(),
    roundIndex: 0,
    currentRoundActorMask: new Map(),
    currentRoundFirstPlayer: null,
    exclusivePlayerForCompletedRound: null,
    consecutiveExclusiveRounds: 0,
    consecutiveExclusivePlayer: null,
  };
}

/**
 * Reset LPS tracking state (e.g., after game ends).
 */
export function resetLpsTrackingState(state: LpsTrackingState): void {
  state.counts.clear();
  state.roundIndex = 0;
  state.currentRoundActorMask.clear();
  state.currentRoundFirstPlayer = null;
  state.exclusivePlayerForCompletedRound = null;
  state.consecutiveExclusiveRounds = 0;
  state.consecutiveExclusivePlayer = null;
}

/**
 * Options for updating LPS tracking.
 */
export interface LpsUpdateOptions {
  /**
   * Current player taking their turn.
   */
  currentPlayer: number;

  /**
   * List of player numbers who still have material (rings on board or in hand).
   * Players without material are excluded from LPS round tracking.
   */
  activePlayers: number[];

  /**
   * Whether the current player has any real actions available.
   * Real actions: placement, non-capture movement, overtaking capture.
   */
  hasRealAction: boolean;
}

/**
 * Update LPS round tracking for the current player's turn.
 *
 * This should be called at the start of each interactive turn (after the
 * shared turn engine has selected the next active player and phase).
 *
 * The turn completes the round that started at the current player's previous
 * turn, starts a new one there, and joins the open round of every other seat.
 * Mirrored in Python by `ai-service/app/rules/lps_counts.py`.
 *
 * @param lps - Current LPS tracking state (mutated in place)
 * @param options - Update options including current player and action availability
 *
 * @example
 * ```typescript
 * const activePlayers = state.players
 *   .filter(p => playerHasMaterial(p.playerNumber))
 *   .map(p => p.playerNumber);
 *
 * updateLpsTracking(lpsState, {
 *   currentPlayer: state.currentPlayer,
 *   activePlayers,
 *   hasRealAction: hasAnyRealActionForPlayer(state.currentPlayer),
 * });
 * ```
 */
export function updateLpsTracking(lps: LpsTrackingState, options: LpsUpdateOptions): void {
  const { currentPlayer, activePlayers, hasRealAction } = options;

  if (activePlayers.length === 0) {
    return;
  }

  const active = new Set(activePlayers);
  if (!active.has(currentPlayer)) {
    // Current player has no material; they're not part of LPS tracking
    return;
  }

  for (const [seat, count] of lps.counts) {
    if (count.spent) {
      lps.counts.delete(seat);
      continue;
    }
    if (seat === currentPlayer) {
      const sole = finalizeCompletedLpsRound([...count.turns.keys()], count.turns);
      count.rounds = sole === null ? 0 : sole === count.player ? count.rounds + 1 : 1;
      count.player = sole;
      count.turns = new Map();
    }
    if (!active.has(seat)) {
      // The next seat's count covers later turns. Rounds this seat has completed
      // still count at the start of `player`'s next turn.
      if (count.player === null || !active.has(count.player) || count.turns.has(count.player)) {
        lps.counts.delete(seat);
        continue;
      }
      count.turns = new Map();
      count.spent = count.player === currentPlayer;
      continue;
    }
    if (count.player !== null && !active.has(count.player)) {
      count.rounds = 0;
      count.player = null;
    }
    count.turns.set(currentPlayer, hasRealAction);
  }
  if (!lps.counts.has(currentPlayer)) {
    lps.counts.set(currentPlayer, {
      turns: new Map([[currentPlayer, hasRealAction]]),
      rounds: 0,
      player: null,
      spent: false,
    });
  }

  reportLpsCount(lps, currentPlayer);
}

/**
 * Report one count in the single-value fields: one for the player to move,
 * else the longest, else the seat reported before.
 */
function reportLpsCount(lps: LpsTrackingState, currentPlayer: number): void {
  const previous = lps.currentRoundFirstPlayer;
  const [seat, count] = [...lps.counts].reduce((best, next) => {
    const order =
      Number(next[1].player === currentPlayer) - Number(best[1].player === currentPlayer) ||
      next[1].rounds - best[1].rounds ||
      Number(next[0] === previous) - Number(best[0] === previous);
    return order > 0 ? next : best;
  });
  if (seat !== previous || seat === currentPlayer) lps.roundIndex += 1;
  lps.currentRoundFirstPlayer = seat;
  lps.currentRoundActorMask = new Map(count.turns);
  lps.exclusivePlayerForCompletedRound = count.player;
  lps.consecutiveExclusiveRounds = count.rounds;
  lps.consecutiveExclusivePlayer = count.player;
}

/**
 * Finalize a completed round by determining if exactly one player had real actions.
 *
 * @param activePlayers - List of players who have material
 * @param actorMask - Map of player number to whether they had real actions
 * @returns The exclusive player number, or null if 0 or 2+ players had actions
 */
export function finalizeCompletedLpsRound(
  activePlayers: number[],
  actorMask: Map<number, boolean>
): number | null {
  let exclusivePlayer: number | null = null;
  const seen = new Set<number>();

  for (const pid of activePlayers) {
    if (seen.has(pid)) continue;
    seen.add(pid);
    if (actorMask.get(pid)) {
      if (exclusivePlayer !== null) {
        return null;
      }
      exclusivePlayer = pid;
    }
  }

  return exclusivePlayer;
}

/**
 * Options for evaluating LPS victory condition.
 */
export interface LpsEvaluationOptions {
  /**
   * Current game state.
   */
  gameState: GameState;

  /**
   * Current LPS tracking state.
   */
  lps: LpsTrackingState;

  /**
   * Callback to check if a player has any real actions.
   * Called for the candidate and potentially other players.
   */
  hasAnyRealAction: (playerNumber: number) => boolean;

  /**
   * Callback to check if a player has any material (rings on board or in hand).
   */
  hasMaterial: (playerNumber: number) => boolean;
}

/**
 * Result of LPS victory evaluation.
 */
export interface LpsEvaluationResult {
  /**
   * Whether LPS victory condition is satisfied.
   */
  isVictory: boolean;

  /**
   * The winning player number, if isVictory is true.
   */
  winner?: number;

  /**
   * Reason for non-victory (for debugging).
   */
  reason?: string;
}

/**
 * Default number of consecutive exclusive rounds required for LPS victory.
 * Per RR-CANON-R172, a player must be the exclusive real-action holder
 * for this many consecutive full rounds before winning by LPS.
 */
export const LPS_DEFAULT_REQUIRED_ROUNDS = 3;

/**
 * Evaluate whether the Last-Player-Standing victory condition (R172) is satisfied.
 *
 * This should be called at the start of each interactive turn after updating
 * LPS tracking. The condition is satisfied when:
 * 1. The same player has been the exclusive real-action holder for 3 consecutive rounds
 * 2. It's that player's turn (after completing round 3)
 * 3. They still have real actions
 * 4. All other players with material have no real actions
 *
 * @param options - Evaluation options with callbacks for action/material checks
 * @returns Evaluation result indicating whether LPS victory is achieved
 *
 * @example
 * ```typescript
 * const result = evaluateLpsVictory({
 *   gameState: state,
 *   lps: lpsState,
 *   hasAnyRealAction: (pn) => hasAnyRealActionForPlayer(state, pn),
 *   hasMaterial: (pn) => playerHasMaterial(pn),
 * });
 *
 * if (result.isVictory) {
 *   endGame(result.winner, 'last_player_standing');
 * }
 * ```
 */
export function evaluateLpsVictory(options: LpsEvaluationOptions): LpsEvaluationResult {
  const { gameState, lps, hasAnyRealAction, hasMaterial } = options;

  // In explicit-v2 only the completed-turn adjudicator can end the game.
  if (gameState.rulesOptions?.turnProtocol === 'explicit-v2')
    return { isVictory: false, reason: 'completed_turn_protocol' };
  // realMoves.ts counts these games.
  if (gameState.rulesOptions?.realMoves) return { isVictory: false, reason: 'real_moves_played' };
  // Only evaluate in active games during interactive phases
  if (gameState.gameStatus !== 'active') {
    return { isVictory: false, reason: 'game_not_active' };
  }

  if (!LPS_ACTIVE_PHASES.includes(gameState.currentPhase)) {
    return { isVictory: false, reason: 'not_interactive_phase' };
  }

  const requiredRounds =
    gameState.lpsRoundsRequired ??
    gameState.rulesOptions?.lpsRoundsRequired ??
    LPS_DEFAULT_REQUIRED_ROUNDS;

  // Must have completed at least N consecutive rounds with the same exclusive player
  if (lps.consecutiveExclusiveRounds < requiredRounds) {
    return {
      isVictory: false,
      reason: `insufficient_consecutive_rounds_${lps.consecutiveExclusiveRounds}_of_${requiredRounds}`,
    };
  }

  // Must have a candidate who has been exclusive for consecutive rounds
  const candidate = lps.consecutiveExclusivePlayer;
  if (candidate === null || candidate === undefined) {
    return { isVictory: false, reason: 'no_exclusive_candidate' };
  }

  // R185: never award LPS victory to a player who resigned or timed out
  if (departedSeats(gameState).includes(candidate)) {
    return { isVictory: false, reason: 'candidate_departed' };
  }

  // Must be the candidate's turn (start of the round after the 3 qualifying rounds)
  if (gameState.currentPlayer !== candidate) {
    return { isVictory: false, reason: 'not_candidate_turn' };
  }

  // Candidate must still have real actions at the start of this turn
  if (!hasAnyRealAction(candidate)) {
    return { isVictory: false, reason: 'candidate_no_actions' };
  }

  // All other players with material must have no real actions
  for (const player of gameState.players) {
    if (player.playerNumber === candidate) {
      continue;
    }
    if (!hasMaterial(player.playerNumber)) {
      continue;
    }
    if (hasAnyRealAction(player.playerNumber)) {
      return { isVictory: false, reason: 'other_player_has_actions' };
    }
  }

  return { isVictory: true, winner: candidate };
}

/**
 * Check if a phase is an interactive phase for LPS tracking.
 */
export function isLpsActivePhase(phase: GamePhase): boolean {
  return LPS_ACTIVE_PHASES.includes(phase);
}

/**
 * Build a GameResult for an LPS victory.
 *
 * This creates a standard GameResult with 'last_player_standing' reason
 * and computed final scores.
 *
 * @param gameState - Current game state
 * @param winner - The winning player number
 * @returns GameResult with LPS victory details
 */
export function buildLpsVictoryResult(gameState: GameState, winner: number): GameResult {
  const board = gameState.board;

  // Compute per-player ring counts
  const perPlayer: Map<
    number,
    { ringsRemaining: number; territorySpaces: number; ringsEliminated: number }
  > = new Map();

  for (const p of gameState.players) {
    perPlayer.set(p.playerNumber, {
      ringsRemaining: 0,
      territorySpaces: p.territorySpaces ?? 0,
      ringsEliminated: p.eliminatedRings ?? 0,
    });
  }

  for (const stack of board.stacks.values()) {
    const entry = perPlayer.get(stack.controllingPlayer);
    if (entry) {
      entry.ringsRemaining += stack.stackHeight;
    }
  }

  // Build final score objects
  const ringsRemaining: { [playerNumber: number]: number } = {};
  const territorySpaces: { [playerNumber: number]: number } = {};
  const ringsEliminated: { [playerNumber: number]: number } = {};

  for (const p of gameState.players) {
    const entry = perPlayer.get(p.playerNumber);
    ringsRemaining[p.playerNumber] = entry?.ringsRemaining ?? 0;
    territorySpaces[p.playerNumber] = entry?.territorySpaces ?? 0;
    ringsEliminated[p.playerNumber] = entry?.ringsEliminated ?? 0;
  }

  return {
    winner,
    reason: 'last_player_standing',
    finalScore: {
      ringsEliminated,
      territorySpaces,
      ringsRemaining,
    },
  };
}

/**
 * How far a player is on the way to winning as the last one standing, for display.
 *
 * @param lpsState - The internal LPS tracking state
 * @param played - The count of a game that goes by the real moves played (RR-CANON-R174)
 */
export function lpsProgress(
  lpsState: LpsTrackingState,
  played?: GameState['realMoves']
): {
  roundIndex: number;
  consecutiveExclusiveRounds: number;
  consecutiveExclusivePlayer: number | null;
  exclusivePlayerForCompletedRound: number | null;
} {
  if (played) {
    // Every real move starts the count of its player, so one turn says nothing yet.
    const alone = played.soloTurns > 1 ? played.solo : null;
    return {
      roundIndex: lpsState.roundIndex,
      consecutiveExclusiveRounds: alone ? played.soloTurns : 0,
      consecutiveExclusivePlayer: alone,
      exclusivePlayerForCompletedRound: alone,
    };
  }
  return {
    roundIndex: lpsState.roundIndex,
    consecutiveExclusiveRounds: lpsState.consecutiveExclusiveRounds,
    consecutiveExclusivePlayer: lpsState.consecutiveExclusivePlayer,
    exclusivePlayerForCompletedRound: lpsState.exclusivePlayerForCompletedRound,
  };
}
