import { createHistoryEntry } from '../../shared/engine/historyHelpers';
import { replayRecordedActions, RecordingError } from '../../shared/replay/recordedActions';
import type { GameState, Player } from '../../shared/types/game';
import type { LoadableScenario } from './scenarioTypes';

export interface RecordedPlayback {
  initial: GameState;
  snapshots: GameState[];
  final: GameState;
}

// Preserve player identity after a swap without scheduling recorded AIs.
export function humanSeat(player: Player): Player {
  const human: Player = { ...player, type: 'human' };
  delete human.aiDifficulty;
  delete human.aiProfile;
  return human;
}

function playbackState(state: GameState): GameState {
  return { ...state, players: state.players.map(humanSeat) };
}

/** Construct the entire timeline before changing the current sandbox. */
export function prepareRecordedPlayback(scenario: LoadableScenario): RecordedPlayback | undefined {
  const meta = scenario.selfPlayMeta;
  if (!meta) return undefined;
  if (!meta.moves) {
    if (meta.rows || meta.completed || meta.winner != null)
      throw new RecordingError('Recording has no actions.');
    return undefined;
  }
  // Compact file fixtures may omit action numbers. Supply only missing
  // ordinals on a playback copy. Database rows and explicit numbers stay strict.
  const fixture =
    scenario.source === 'custom' &&
    meta.dbPath === 'sandbox_fixture' &&
    meta.rows === undefined &&
    meta.completed === undefined &&
    meta.winner === undefined;
  const moves =
    fixture && Array.isArray(meta.moves)
      ? meta.moves.map((action, index) =>
          action && !Object.prototype.hasOwnProperty.call(action, 'moveNumber')
            ? { ...action, moveNumber: index + 1 }
            : action
        )
      : meta.moves;
  let initial: GameState | undefined;
  const snapshots: GameState[] = [];
  const history: GameState['history'] = [];
  const result = replayRecordedActions(
    {
      boardType: scenario.boardType,
      numPlayers: scenario.playerCount,
      initialState: scenario.state,
      totalMoves: meta.totalMoves,
      moves,
      rows: meta.rows,
      completed: !!meta.completed,
      winner: meta.winner,
    },
    meta.totalMoves,
    (before, move, after) => {
      initial ??= playbackState(before);
      history.push(createHistoryEntry(before, after, move));
      snapshots.push(playbackState({ ...after, history: [...history] }));
    }
  );
  const final = snapshots[snapshots.length - 1] ?? playbackState(result);
  return { initial: initial ?? final, snapshots, final };
}
