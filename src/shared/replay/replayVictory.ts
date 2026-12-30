import type { GameState } from '../types/game';
import { recordedDeparture } from '../engine/recordedDeparture';
import { startsNextTurn, trackTurnStartLps } from '../engine/turnStartLps';
import { evaluateVictory, hasAnyRealAction, playerHasMaterial } from '../engine';
import {
  evaluateLpsVictory,
  updateLpsTracking,
  type LpsTrackingState,
} from '../engine/lpsTracking';
import {
  hasAnyPlacementForPlayer,
  hasAnyMovementForPlayer,
  hasAnyCaptureForPlayer,
} from '../engine/turnDelegateHelpers';
import type { PerTurnState } from '../engine/turnLogic';

export const buildActionDelegates = (state: GameState) => {
  const turnForPlayer = (pn: number): PerTurnState => ({
    hasPlacedThisTurn: pn === state.currentPlayer && Boolean(state.mustMoveFromStackKey),
    mustMoveFromStackKey:
      pn === state.currentPlayer ? (state.mustMoveFromStackKey ?? undefined) : undefined,
  });

  return {
    hasPlacement: (pn: number) => hasAnyPlacementForPlayer(state, pn),
    hasMovement: (pn: number) => hasAnyMovementForPlayer(state, pn, turnForPlayer(pn)),
    hasCapture: (pn: number) => hasAnyCaptureForPlayer(state, pn, turnForPlayer(pn)),
  };
};

/** Match the parity harness, including a victory reached before the next turn.
 * A last-player win counts only after the last recorded action: see isLastPlayerWithRings. */
export function checkReplayVictory(
  state: GameState,
  before: GameState,
  lps: LpsTrackingState,
  lastAction = true
): GameState {
  // R170–173 require finishing a chain, processing lines and territory, and
  // recording any forced elimination before a victory is decided.
  if (state.gameStatus !== 'active' || state.currentPhase !== 'ring_placement') return state;
  const last = state.moveHistory?.at(-1);
  if (last && recordedDeparture(state, last.type)) {
    // R185. processTurn already settled any departure victory or stalemate.
    // Play-on starts fresh rounds even when the same seat is still to move.
    if (startsNextTurn(state, last)) trackTurnStartLps(state, lps);
    return state;
  }
  if (before.currentPhase === 'ring_placement') return state;
  const verdict = evaluateVictory(state);
  let winner = verdict.isGameOver ? verdict.winner : undefined;
  if (!verdict.isGameOver) {
    const delegates = buildActionDelegates(state);
    const hasAction = (pn: number) => hasAnyRealAction(state, pn, delegates);
    const hasMaterial = (pn: number) => playerHasMaterial(state, pn);
    updateLpsTracking(lps, {
      currentPlayer: state.currentPlayer,
      activePlayers: state.players.map((p) => p.playerNumber).filter(hasMaterial),
      hasRealAction: hasAction(state.currentPlayer),
    });
    const result = evaluateLpsVictory({
      gameState: state,
      lps,
      hasAnyRealAction: hasAction,
      hasMaterial,
    });
    if (result.isVictory && lastAction) winner = result.winner;
  }
  if (!verdict.isGameOver && winner === undefined) return state;
  return {
    ...state,
    gameStatus: 'completed',
    currentPhase: 'game_over',
    winner,
    currentPlayer: winner ?? state.currentPlayer,
  };
}
