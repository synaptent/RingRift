import { isDeparture } from '../../../shared/engine/departures';
import { scoreOfTurn, usesMultiplierScoring } from '../../../shared/engine/multiplierScoring';
import { currentTurnMoves } from '../../../shared/engine/turnHistory';
import type { GameResult, GameState } from '../../../shared/types/game';
import { toVictoryViewModel, type ToVictoryViewModelOptions } from '../../adapters/gameViewModels';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { recordedPoints, territoryBySeat } from '../../utils/boardScores';
import type { GameResultText } from '../../utils/gameResultText';

function total(state: GameState, seat: number) {
  const index = state.players.findIndex((p) => p.playerNumber === seat);
  return recordedPoints(state)?.[index];
}

/** Only explain a gain if the recorded change agrees with the board that earned it. */
export function turnGain(before: GameState | null, after: GameState, seat: number) {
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

type Snapshot = (step: number) => GameState | null;

// A claim changes the board before the player pays for it. Compare the whole
// turn, including earlier lines and claims, with the position before placement.
function territoryGain(state: GameState, at: Snapshot, winner: number) {
  const target = state.territoryVictoryMinimum;
  if (!target || !(state.board?.collapsedSpaces instanceof Map)) return null;
  let start = state.moveHistory.length;
  for (const move of currentTurnMoves(state, winner)) {
    if (isDeparture(move.type) || move.type === 'swap_sides' || move.type === 'forced_elimination')
      return null;
    start--;
  }
  if (start === state.moveHistory.length) return null;
  const before = at(start);
  if (
    !before ||
    before.id !== state.id ||
    before.boardType !== state.boardType ||
    before.gameStatus !== 'active' ||
    before.currentPlayer !== winner ||
    before.currentPhase !== 'ring_placement' ||
    before.moveHistory.length !== start ||
    before.territoryVictoryMinimum !== target ||
    !(before.board?.collapsedSpaces instanceof Map)
  )
    return null;

  for (const [cell, owner] of before.board.collapsedSpaces) {
    if (state.board.collapsedSpaces.get(cell) !== owner) return null;
  }
  const was = territoryBySeat(before).get(winner) ?? 0;
  const now = territoryBySeat(state).get(winner) ?? 0;
  // A stalemate can also award victory on territory, below the target.
  if (
    was >= target ||
    now < target ||
    before.players.find((p) => p.playerNumber === winner)?.territorySpaces !== was ||
    state.players.find((p) => p.playerNumber === winner)?.territorySpaces !== now
  )
    return null;
  const gain = now - was;
  return `The winning turn added ${gain} ${gain === 1 ? 'space' : 'spaces'} (${was} to ${now}).`;
}

/** The result, final board and last review step use the same verified calculation. */
export function winningTurnText(
  state: GameState,
  at: Snapshot,
  decidedBy: GameResultText['decidedBy'] = 'points'
) {
  const { winner } = state;
  if (state.players.length !== 2 || state.gameStatus !== 'completed' || winner === undefined)
    return null;
  if (decidedBy === 'territory') return territoryGain(state, at, winner);
  if (decidedBy !== 'points') return null;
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
    !view?.decidedBy ||
    !state?.moveHistory.length ||
    state.winner !== result.winner
  )
    return view;

  if (
    view.decidedBy === 'territory' &&
    (result.reason !== 'territory_control' ||
      result.winner === undefined ||
      result.finalScore?.territorySpaces?.[result.winner] !==
        state.players.find((p) => p.playerNumber === result.winner)?.territorySpaces)
  )
    return view;
  const turn = winningTurnText(state, (step) => history.getStateAtMoveIndex(step), view.decidedBy);
  return turn ? { ...view, description: `${view.description} ${turn}` } : view;
}
