import type { GameState, Move, BoardType } from '../types/game';
import { BOARD_CONFIGS } from '../types/game';
import { deserializeGameState, type SerializedGameState } from '../engine/contracts/serialization';
import { processTurn } from '../engine/orchestration/turnOrchestrator';
import { createLpsTrackingState } from '../engine/lpsTracking';
import { recordedDeparture } from '../engine/recordedDeparture';
import { isLastPlayerWithRings } from '../engine/turnStartLps';
import { checkReplayVictory } from './replayVictory';
import { readStoredMove } from './storedMove';

export interface RecordedRow {
  moveNumber: number;
  player: number;
  phase: string;
  moveType: string;
}

interface Recording {
  initialState: unknown;
  boardType: string;
  numPlayers: number;
  totalMoves: number;
  moves: readonly unknown[];
  rows?: readonly RecordedRow[] | undefined;
  completed: boolean;
  winner?: number | null | undefined;
}

export class RecordingError extends Error {}

function restoreRecordedWin(state: GameState, record: Recording): GameState {
  if (!record.completed || !isLastPlayerWithRings(state, record.winner)) return state;
  return {
    ...state,
    gameStatus: 'completed',
    currentPhase: 'game_over',
    winner: state.currentPlayer,
  };
}

/**
 * Replay a closed recording from its supplied starting position. The DB row
 * index can start at zero or one. Action numbers always start at one. Never
 * synthesize an intervening decision, even when there is only one option.
 * The optional visitor builds local history. Publish it only after success.
 */
export function replayRecordedActions(
  record: Recording,
  count = record.totalMoves,
  visit?: (before: GameState, move: Move, after: GameState) => void
): GameState {
  const { initialState, boardType, numPlayers, totalMoves, rows, moves } = record;
  if (
    !initialState ||
    !Array.isArray(moves) ||
    moves.length !== totalMoves ||
    (rows && rows.length !== totalMoves) ||
    !Number.isSafeInteger(count) ||
    count < 0 ||
    count > totalMoves
  ) {
    throw new RecordingError('Recording has missing or extra actions.');
  }
  const raw = initialState as SerializedGameState & { boardType?: string };
  if (
    !Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, boardType) ||
    raw.board?.type !== boardType ||
    (raw.boardType !== undefined && raw.boardType !== boardType) ||
    raw.board.size !== BOARD_CONFIGS[boardType as BoardType].size ||
    !Number.isInteger(numPlayers) ||
    numPlayers < 2 ||
    numPlayers > 4 ||
    raw.players?.length !== numPlayers ||
    raw.players.some((p, i) => p.playerNumber !== i + 1)
  ) {
    throw new RecordingError('Recording does not match the board or players.');
  }
  // Some archives start mid-game. Their rows describe the supplied suffix.
  let state = deserializeGameState({ ...raw, moveHistory: [] });
  const lps = createLpsTrackingState();
  const base = rows?.[0]?.moveNumber;
  for (let i = 0; i < count; i++) {
    const row = rows?.[i];
    const action = moves[i] as Move;
    if (
      state.gameStatus !== 'active' ||
      !action ||
      (action.player !== state.currentPlayer && !recordedDeparture(state, action.type)) ||
      action.moveNumber !== i + 1 ||
      (rows &&
        (!row ||
          (base !== 0 && base !== 1) ||
          row.moveNumber !== i + base ||
          row.player !== action.player ||
          row.phase !== state.currentPhase ||
          row.moveType !== action.type))
    ) {
      throw new RecordingError('Recording conflicts with the position at action ' + (i + 1) + '.');
    }
    const before = state;
    let move: Move;
    try {
      // Use the history reader's typed geometry for Pydantic nulls. Keep
      // non-null annotations without losing the original timestamp or ID.
      const fields = Object.fromEntries(Object.entries(action).filter(([, v]) => v != null));
      const { thinkTimeMs, ...decoded } = readStoredMove(
        { moveNumber: i + 1, moveType: action.type, moveData: action },
        i + 1,
        numPlayers
      );
      move = {
        ...fields,
        ...decoded,
        id: action.id ?? 'recorded-' + (i + 1),
        thinkTime: thinkTimeMs ?? 0,
        timestamp: new Date(action.timestamp ?? 0),
        to: decoded.to ?? { x: 0, y: 0 },
      } as Move;
      // The old forced-elimination encoding used zero for "not placing".
      if (move.type === 'forced_elimination' && move.placementCount === 0)
        delete move.placementCount;
      if (!Number.isFinite(move.timestamp.getTime())) throw new Error('Invalid timestamp');
      const { nextState } = processTurn(before, move, {
        replayCompatibility: false,
        recordedReplay: true,
        skipSingleTerritoryAutoProcess: true,
        skipAutoLineProcessing: true,
      });
      state = checkReplayVictory(
        { ...nextState, moveHistory: [...before.moveHistory, move] },
        before,
        lps,
        i + 1 === totalMoves
      );
    } catch {
      throw new RecordingError('Recording has an invalid action at step ' + (i + 1) + '.');
    }
    // The sandbox builds its snapshots and history here. Restore an older
    // last-player win before it saves the final frame, never on a prefix.
    if (i + 1 === totalMoves) state = restoreRecordedWin(state, record);
    visit?.(before, move, state);
  }
  if (totalMoves === 0) state = restoreRecordedWin(state, record);
  if (
    count === totalMoves &&
    (record.completed || record.winner != null) &&
    (state.gameStatus !== 'completed' || (state.winner ?? null) !== record.winner)
  ) {
    throw new RecordingError('Replay does not match the recorded result.');
  }
  return state;
}
