import type { GameResult, GameState } from '../../shared/types/game';
import { rankingForResult } from '../../shared/engine/finalRanking';
import type { FinalRanking } from '../../shared/engine/rankPlayers';
import { isTerminalReplayStatus } from '../utils/replayRead';
import { readFinalPlaces } from '../utils/roomResult';

// Resolving a tie can require a replay. A late snapshot can change the
// tiebreak or restore a missing departure without changing the result.
const computedPlaces = new WeakMap<
  GameState,
  { result: GameResult; places: FinalRanking | undefined }
>();

export function placesFor(result: GameResult, state?: GameState): FinalRanking | undefined {
  if (result.finalRanking != null) return readFinalPlaces(result, state?.players.length);
  if (!state || !isTerminalReplayStatus(state.gameStatus)) return undefined;
  if (state.winner !== undefined && state.winner !== result.winner) return undefined;
  const cached = computedPlaces.get(state);
  if (cached?.result === result) return cached.places;
  const places = rankingForResult(state, result);
  computedPlaces.set(state, { result, places });
  return places;
}
