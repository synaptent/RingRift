import { isDeparture } from '../../../shared/engine/departures';
import { scoreOfTurn, usesMultiplierScoring } from '../../../shared/engine/multiplierScoring';
import type { GameResult, GameState } from '../../../shared/types/game';
import { toVictoryViewModel, type ToVictoryViewModelOptions } from '../../adapters/gameViewModels';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { recordedPoints } from '../../utils/boardScores';

function total(state: GameState, seat: number) {
  const index = state.players.findIndex((p) => p.playerNumber === seat);
  return recordedPoints(state)?.[index];
}

/** Only explain a gain if the recorded change agrees with the board that earned it. */
function turnGain(before: GameState | null, after: GameState, seat: number) {
  const last = after.moveHistory[after.moveHistory.length - 1];
  if (
    !last ||
    last.player !== seat ||
    last.type === 'forced_elimination' ||
    last.type === 'swap_sides' ||
    isDeparture(last.type) ||
    !before?.turnPoints ||
    before.gameStatus !== 'active' ||
    before.id !== after.id ||
    before.moveHistory.length !== after.moveHistory.length - 1 ||
    before.currentPlayer !== seat ||
    !usesMultiplierScoring(before) ||
    !usesMultiplierScoring(after)
  )
    return null;

  const was = total(before, seat);
  const now = total(after, seat);
  if (was === undefined || now === undefined || now <= was) return null;
  const target = after.rulesOptions?.pointsTarget;
  if (target !== before.rulesOptions?.pointsTarget || (target !== undefined && was >= target))
    return null;
  // The final action can itself cost rings. The preceding snapshot still has
  // the mover's starting count; the next one has already reset it.
  const { rings, stacks, points } = scoreOfTurn({ ...after, turnPoints: before.turnPoints }, seat);
  if (points !== now - was) return null;
  const count = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
  return {
    points,
    text: `${count(rings, 'ring')} out × ${count(stacks, 'stack')} = ${count(points, 'point')}.`,
  };
}

/** Explain the human's last gain when play returns, before they start a new turn. */
export function lastTurnScore(state: GameState, at: (step: number) => GameState | null) {
  const { currentPlayer: seat, moveHistory: moves } = state;
  const current = total(state, seat);
  if (
    !current ||
    state.players.length !== 2 ||
    !state.players.some((p) => p.playerNumber === seat && p.type === 'human') ||
    state.gameStatus !== 'active' ||
    state.currentPhase !== 'ring_placement' ||
    !usesMultiplierScoring(state)
  )
    return null;

  // The reply can take away stacks. Count them on the board that earned the points.
  let end = moves.length;
  while (end) {
    const move = moves[end - 1];
    if (!move || move.type === 'swap_sides' || isDeparture(move.type)) return null;
    if (move.player === seat) break;
    end--;
  }
  if (!end || end === moves.length) return null;

  const after = at(end);
  if (
    !after ||
    after.moveHistory.length !== end ||
    after.currentPlayer === seat ||
    total(after, seat) !== current
  )
    return null;
  const gain = turnGain(at(end - 1), after, seat);
  return gain && { points: gain.points, text: `Your last turn: ${gain.text}` };
}

/** The result, final board and last review step use the same verified calculation. */
export function winningTurnText(state: GameState, at: (step: number) => GameState | null) {
  const { winner } = state;
  if (state.players.length !== 2 || state.gameStatus !== 'completed' || winner === undefined)
    return null;
  const gain = turnGain(at(state.moveHistory.length - 1), state, winner);
  return gain && `Winning turn: ${gain.text}`;
}

export function toSandboxVictoryViewModel(
  result: GameResult | null,
  state: GameState | null,
  options: ToVictoryViewModelOptions,
  history: Pick<ClientSandboxEngine, 'getStateAtMoveIndex'> | null
) {
  if (!result) return null;
  const view = toVictoryViewModel(result, state?.players ?? [], state ?? undefined, options);
  if (
    !history ||
    options.you === undefined ||
    view?.decidedBy !== 'points' ||
    !state?.moveHistory.length ||
    state.winner !== result.winner
  )
    return view;

  const turn = winningTurnText(state, (step) => history.getStateAtMoveIndex(step));
  return turn ? { ...view, description: `${view.description} ${turn}` } : view;
}
