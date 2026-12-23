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
