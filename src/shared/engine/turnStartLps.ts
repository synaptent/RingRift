import type { GameState, Move } from '../types/game';
import {
  isLpsActivePhase,
  updateLpsTracking,
  evaluateLpsVictory,
  type LpsTrackingState,
} from './lpsTracking';
import { playerHasMaterial, hasAnyRealAction } from './playerStateHelpers';
import { enumerateAllCaptureMoves } from './aggregates/CaptureAggregate';
import { enumerateSimpleMovesForPlayer } from './aggregates/MovementAggregate';
import { enumeratePlacementPositions } from './aggregates/PlacementAggregate';

/** Real actions under R172 exclude recovery slides and forced eliminations. */
export function hasRealActionAtTurnStart(state: GameState, player: number): boolean {
  return hasAnyRealAction(state, player, {
    hasPlacement: (pn) => enumeratePlacementPositions(state, pn).length > 0,
    hasMovement: (pn) => enumerateSimpleMovesForPlayer(state, pn).length > 0,
    hasCapture: (pn) => enumerateAllCaptureMoves(state, pn).length > 0,
  });
}

/**
 * R172. Once every other seat is out of material, a full turn may
 * return to its actor. The pie decision and off-turn host events do
 * not create turns even if the resulting phase is ring placement.
 */
export function startsNextTurn(state: GameState, move: Pick<Move, 'type' | 'player'>): boolean {
  if (state.gameStatus !== 'active' || move.type === 'swap_sides') return false;
  if (move.type === 'resign' || move.type === 'timeout') return false;
  return state.currentPlayer !== move.player || state.currentPhase === 'ring_placement';
}

/** The live host and both replay readers must use the same round boundaries.
 * Call once after startsNextTurn, including an explicit no-action turn.
 * Never count a capture segment, continuation or choice as another turn. */
export function trackTurnStartLps(
  state: GameState,
  lps: LpsTrackingState,
  hasRealAction: (player: number) => boolean = (pn) => hasRealActionAtTurnStart(state, pn)
): number | undefined {
  if (state.gameStatus !== 'active' || !isLpsActivePhase(state.currentPhase)) return undefined;
  const hasMaterial = (pn: number) => playerHasMaterial(state, pn);
  const activePlayers = state.players.map((p) => p.playerNumber).filter(hasMaterial);
  const realActionCache = new Map<number, boolean>();
  const cachedHasRealAction = (pn: number): boolean => {
    const cached = realActionCache.get(pn);
    if (cached !== undefined) return cached;
    const computed = hasRealAction(pn);
    realActionCache.set(pn, computed);
    return computed;
  };
  updateLpsTracking(lps, {
    currentPlayer: state.currentPlayer,
    activePlayers,
    hasRealAction: cachedHasRealAction(state.currentPlayer),
  });
  const result = evaluateLpsVictory({
    gameState: state,
    lps,
    hasAnyRealAction: cachedHasRealAction,
    hasMaterial,
  });
  return result.isVictory ? result.winner : undefined;
}

/**
 * Older recordings may end by last player standing at another point than R172
 * does now. Their three rounds were counted from one seat only, so a win could
 * come a round later, and the last player with rings won at once.
 *
 * Readers therefore play on past a win while recorded actions remain, and
 * accept the recorded winner after the last action if this returns true.
 */
export function isLastPlayerWithRings(
  state: GameState,
  player: number | null | undefined
): boolean {
  return (
    state.gameStatus === 'active' &&
    state.currentPhase === 'ring_placement' &&
    state.players.every(
      (p) => playerHasMaterial(state, p.playerNumber) === (p.playerNumber === player)
    )
  );
}

/** The finished position an older host saved for such a win, or `state` itself. */
export function asOlderLastPlayerWin(
  state: GameState,
  result: { reason: string; winner?: number | undefined } | null | undefined
): GameState {
  if (result?.reason !== 'last_player_standing' || !isLastPlayerWithRings(state, result.winner))
    return state;
  return { ...state, gameStatus: 'completed', currentPhase: 'game_over', winner: result.winner };
}
