import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import type { GameResult, GameState, RulesOptions } from '../../shared/types/game';

type ScoreState = Pick<GameState, 'board' | 'players' | 'rulesOptions' | 'turnPoints'>;

export type ScoreEnding = 'points' | 'ring_tiebreak' | 'unconfirmed';

function recordedTarget(rules: RulesOptions | undefined) {
  const value = rules?.pointsTarget;
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

// History includes the scoring mode, but finalScore has no turn points.
// Don't infer the decider from the mode or supply a new game's default target.
export function scoreEndingLabel(
  reason: string | undefined,
  rules: RulesOptions | undefined,
  ending?: ScoreEnding
): string | undefined {
  if (reason !== 'ring_elimination' || !usesMultiplierScoring({ rulesOptions: rules })) {
    return undefined;
  }
  if (ending === 'ring_tiebreak') return 'Ring elimination tiebreak';
  const target = recordedTarget(rules);
  const label = ending === 'points' ? 'Points' : 'Points or ring tiebreak';
  return target === undefined ? label : `${label} (target ${target})`;
}

// Both a points win and an R173 tiebreak on eliminated rings are stored
// as ring_elimination. Only the winner's recorded total can prove a points win.
export function scoreEnding(
  result: Pick<GameResult, 'reason' | 'winner'> | null | undefined,
  state: ScoreState | null | undefined
): ScoreEnding | undefined {
  if (result?.reason !== 'ring_elimination' || !state) return undefined;
  if (!usesMultiplierScoring(state)) return undefined;
  const target = recordedTarget(state.rulesOptions);
  const scores = state.turnPoints?.points;
  if (!Array.isArray(scores) || scores.length !== state.players.length) return 'unconfirmed';
  const seat = state.players.findIndex((player) => player.playerNumber === result.winner);
  if (target === undefined || seat < 0) return 'unconfirmed';
  for (const [index, total] of scores.entries()) {
    if (!Number.isSafeInteger(total) || total < 0) return 'unconfirmed';
    // Another seat reaching the target contradicts this recorded winner.
    if (index !== seat && total >= target) return 'unconfirmed';
  }
  if (scores[seat] >= target) return 'points';
  // A retained board may still precede the last action.
  if ('gameStatus' in state && state.gameStatus !== 'completed') return 'unconfirmed';
  return state.board.stacks.size === 0 ? 'ring_tiebreak' : 'unconfirmed';
}

// Only the checked final position can disambiguate a saved ring result.
// The board currently on screen may be an earlier move in the same game.
export function replayScoreLabel(
  reason: string | undefined,
  rules: RulesOptions | undefined,
  final: GameState | undefined
): string | undefined {
  if (reason !== 'ring_elimination') return undefined;
  const ending =
    final?.gameStatus === 'completed' && final.winner !== undefined
      ? scoreEnding({ reason, winner: final.winner }, final)
      : undefined;
  return scoreEndingLabel(reason, rules, ending);
}
