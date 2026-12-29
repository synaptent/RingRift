import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { isDeparture } from '../../shared/engine/departures';
import type { GameState } from '../../shared/types/game';

type ScoreState = Pick<GameState, 'players' | 'turnPoints'>;

export function recordedPoints(state: ScoreState) {
  const scores = state.turnPoints?.points;
  if (!Array.isArray(scores) || scores.length !== state.players.length) return undefined;
  for (const total of scores) {
    if (!Number.isSafeInteger(total) || total < 0) return undefined;
  }
  return scores;
}

// Departures before the first turn neither score nor initialize turnPoints.
// On an animation frame the roster can be newer than the score, so look
// up every total in the seat order of the board that recorded it.
export function boardPoints(state: GameState, players = state.players) {
  if (!usesMultiplierScoring(state)) return undefined;
  // Restored frames can lack both histories and the aggregate count.
  // A claim or an elimination still rules out an implicit opening zero.
  if (
    state.turnPoints === undefined &&
    state.moveHistory?.every((move) => isDeparture(move?.type)) &&
    (!state.history?.length || state.history.every((entry) => isDeparture(entry?.action?.type))) &&
    !state.totalRingsEliminated &&
    !state.board?.collapsedSpaces?.size &&
    Object.values(state.board?.eliminatedRings ?? {}).every((count) => count === 0) &&
    state.players.every((p) => !p.eliminatedRings && !p.territorySpaces)
  ) {
    return players.map(() => 0);
  }
  const scores = recordedPoints(state);
  if (!scores || players === state.players) return scores;
  const ordered: number[] = [];
  for (const player of players) {
    const seat = state.players.findIndex((p) => p.playerNumber === player.playerNumber);
    if (seat < 0) return undefined;
    ordered.push(scores[seat]);
  }
  return ordered;
}

// A refresh can reorder the seats. Compare what each seat actually shows,
// including the difference between a missing total and a known zero.
export function sameBoardPoints(a: GameState, b: GameState): boolean {
  if (usesMultiplierScoring(a) !== usesMultiplierScoring(b)) return false;
  const left = boardPoints(a, b.players);
  const right = boardPoints(b);
  if (!left || !right) return left === right;
  return left.length === right.length && left.every((score, i) => score === right[i]);
}

// A restored player counter can lag behind the board. Share one count
// between playback, the player panels and the leader, as in the victory check.
export function territoryBySeat(gameState: GameState): Map<number, number> {
  const collapsed = gameState.board?.collapsedSpaces;
  const territoryByPlayer = new Map<number, number>();
  if (collapsed instanceof Map) {
    for (const owner of collapsed.values()) {
      if (typeof owner === 'number' && owner > 0) {
        territoryByPlayer.set(owner, (territoryByPlayer.get(owner) ?? 0) + 1);
      }
    }
  } else {
    for (const p of gameState.players ?? [])
      territoryByPlayer.set(p.playerNumber, p.territorySpaces ?? 0);
  }
  return territoryByPlayer;
}

// A replay with the right number of claimed cells can still paint the wrong
// spaces or give them to another seat. Compare the actual claims, not counters.
export function sameTerritory(a: GameState, b: GameState): boolean {
  const left = a.board.collapsedSpaces;
  const right = b.board.collapsedSpaces;
  if (left.size !== right.size) return false;
  for (const [cell, owner] of left) {
    if (right.get(cell) !== owner) return false;
  }
  return true;
}

// Equal counts can hide a marker on a different cell or a ring paid to
// the wrong seat. Check ownership before showing a reconstructed turn.
export function samePlaybackOwners(a: GameState, b: GameState): boolean {
  const left = a.board;
  const right = b.board;
  if (left.markers.size !== right.markers.size || a.players.length !== b.players.length)
    return false;
  for (const [key, marker] of left.markers) {
    const other = right.markers.get(key);
    if (!other || other.player !== marker.player || other.type !== marker.type) return false;
  }
  for (const seat of a.players) {
    const other = b.players.find((p) => p.playerNumber === seat.playerNumber);
    if (!other || (other.eliminatedRings ?? 0) !== (seat.eliminatedRings ?? 0)) return false;
  }
  return true;
}
