import { playsOnAfterDeparture, recordsDepartures } from './departures';
import { recordedDeparture } from './recordedDeparture';
import { createLpsTrackingState } from './lpsTracking';
import { isLastPlayerWithRings, startsNextTurn, trackTurnStartLps } from './turnStartLps';
import type { GameState, Move, BoardType, Player, TimeControl } from '../types/game';
import type { GameRecord, MoveRecord } from '../types/gameRecord';
import { BOARD_CONFIGS } from '../types/game';
import { matchesFinalScore, readFinalScore, scorePosition } from './finalScore';
import { createInitialGameState } from './initialState';
import { processTurn, type ProcessTurnOptions } from './orchestration/turnOrchestrator';

/**
 * Reconstruct a GameState from a GameRecord at a given move index.
 *
 * This helper is deliberately minimal and replay-focused:
 * - It derives a plausible initial GameState compatible with the shared
 *   engine from the GameRecord header (boardType, numPlayers, rngSeed).
 * - It then applies the first `moveIndex` moves from the record using the
 *   canonical GameEngine, returning the resulting GameState.
 *
 * The returned state is suitable for parity checks, replay viewers, and
 * offline analysis, but is not guaranteed to match historical timestamps or
 * transient per-move metadata such as think times.
 *
 * For legacy/non-canonical logs that require replay compatibility coercions,
 * use `legacy/legacyReplayHelpers.ts` instead.
 *
 * @param record - Canonical GameRecord to replay.
 * @param moveIndex - Number of moves from the start to apply (0 = initial).
 */
export function reconstructStateAtMove(record: GameRecord, moveIndex: number): GameState {
  return reconstructStateAtMoveWithOptions(record, moveIndex, {
    // Do not auto-apply single-line/single-region post-move processing when
    // replaying explicit canonical histories.
    skipAutoLineProcessing: true,
    skipSingleTerritoryAutoProcess: true,
  });
}

type ReplayReconstructOptions = Pick<
  ProcessTurnOptions,
  | 'skipSingleTerritoryAutoProcess'
  | 'skipAutoLineProcessing'
  | 'breakOnDecisionRequired'
  | 'replayCompatibility'
> & {
  /** Read-only diagnostics before each action, without re-running every prefix. */
  onBeforeMove?: (state: GameState, applied: number) => void;
};

/**
 * Shared reconstruction helper with explicit replay options.
 *
 * This exists so legacy replay tolerance can be isolated in
 * `src/shared/engine/legacy/legacyReplayHelpers.ts`.
 *
 * @internal
 */
export function reconstructStateAtMoveWithOptions(
  record: GameRecord,
  moveIndex: number,
  options: ReplayReconstructOptions
): GameState {
  if (!Number.isInteger(moveIndex) || moveIndex < 0) {
    throw new Error(`moveIndex must be non-negative, got ${moveIndex}`);
  }

  const { boardType, numPlayers, rngSeed, isRated, players, moves } = record;
  if (!Array.isArray(players) || !Array.isArray(moves)) {
    throw new Error('GameRecord must include players and moves arrays.');
  }
  const clampedIndex = Math.min(moveIndex, moves.length);

  if (!Number.isInteger(numPlayers) || numPlayers < 2 || numPlayers > 4) {
    throw new Error('Expected two to four replay seats.');
  }
  const config = BOARD_CONFIGS[boardType];
  if (!config) {
    throw new Error(`Unknown boardType in GameRecord: ${boardType}`);
  }

  // Build minimal Player array for the engine; we preserve player numbers but
  // do not attempt to recover historical ratings or clocks.
  const timeControl: TimeControl = {
    type: 'classical',
    initialTime: 600, // seconds
    increment: 5,
  };

  const playerStates: Player[] = [];
  // Changes refer to the original bot identity even after swap_sides.
  const substitutions = new Map<number, Set<string>>();
  for (let i = 0; i < numPlayers; i += 1) {
    const seat = players.find((p) => p.playerNumber === i + 1);
    const playerNumber = i + 1;
    const id = seat?.id ?? `player${playerNumber}`;
    let username = seat?.username ?? `Player ${playerNumber}`;
    if (seat?.aiMode === 'local_heuristic' && seat.localAfterMove !== undefined) {
      const after = seat.localAfterMove;
      if (
        seat.playerType !== 'ai' ||
        !Number.isSafeInteger(after) ||
        after < 0 ||
        after > moves.length
      )
        throw new Error('Invalid replay opponent change.');
      if (after > 0) {
        username =
          seat.requestedDifficulty !== undefined
            ? 'AI (Level ' + seat.requestedDifficulty + ')'
            : 'AI Player ' + playerNumber;
        const changes = substitutions.get(after) ?? new Set<string>();
        changes.add(id);
        substitutions.set(after, changes);
      } else username = 'Local AI (weaker)';
    }
    playerStates.push({
      id,
      username,
      type: seat?.playerType ?? 'ai',
      playerNumber,
      isReady: true,
      timeRemaining: timeControl.initialTime * 1000,
      ringsInHand: record.rulesOptions?.ringsPerPlayer ?? config.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    });
  }

  const initialState = createInitialGameState(
    record.id,
    boardType as BoardType,
    playerStates,
    timeControl,
    isRated,
    rngSeed,
    record.rulesOptions
  );

  return applyRecordedMoves(record, initialState, clampedIndex, options, substitutions);
}

type RecordedActions<ExtraReason extends string> = Pick<
  GameRecord,
  'id' | 'numPlayers' | 'winner' | 'moves' | 'totalMoves' | 'finalScore'
> & { outcome: GameRecord['outcome'] | ExtraReason };

/** An offline sandbox can start from a custom opening, including a lesson.
 * Always use the full strict path, with no legacy options or outcome bypass. */
export function replaySandboxActions(
  record: RecordedActions<'game_completed'>,
  opening: GameState,
  onBeforeMove: (state: GameState) => void
): GameState {
  if (
    !Number.isInteger(record.numPlayers) ||
    record.numPlayers < 2 ||
    record.numPlayers > 4 ||
    !Array.isArray(record.moves) ||
    opening.moveHistory.length !== 0 ||
    opening.gameStatus !== 'active' ||
    opening.id !== record.id ||
    opening.players.length !== record.numPlayers
  )
    throw new Error('Invalid replay opening.');
  return applyRecordedMoves(
    {
      ...record,
      // SandboxOrchestratorAdapter saves this terminal tiebreak as game_completed.
      // Require the exact engine reason on replay, never a generic completion.
      outcome: record.outcome === 'game_completed' ? 'tiebreaker_by_player_number' : record.outcome,
      metadata: undefined,
    },
    opening,
    record.moves.length,
    { onBeforeMove },
    new Map()
  );
}

function applyRecordedMoves(
  record: RecordedActions<'tiebreaker_by_player_number'> & {
    metadata: GameRecord['metadata'] | undefined;
  },
  initialState: GameState,
  clampedIndex: number,
  options: ReplayReconstructOptions,
  substitutions: Map<number, Set<string>>
): GameState {
  const { moves, numPlayers } = record;
  // Frame zero of a strict recording is the position before the first action.
  // Use the same active state as onBeforeMove. A zero-action ending must still
  // reach the terminal checks below (for example resignation before placement).
  if (clampedIndex === 0 && options.replayCompatibility) {
    return initialState;
  }

  const replayOptions: ProcessTurnOptions = {
    // Recorded history: an old blocked skip_placement still replays (R075).
    recordedReplay: true,
    skipAutoLineProcessing: options.skipAutoLineProcessing ?? true,
    skipSingleTerritoryAutoProcess: options.skipSingleTerritoryAutoProcess ?? true,
    ...(options.breakOnDecisionRequired !== undefined
      ? { breakOnDecisionRequired: options.breakOnDecisionRequired }
      : {}),
    ...(options.replayCompatibility !== undefined
      ? { replayCompatibility: options.replayCompatibility }
      : {}),
  };

  // Convert MoveRecord entries into engine Moves and apply them.
  let state: GameState = { ...initialState, gameStatus: 'active' };
  const lps = createLpsTrackingState();
  let terminalReason: string | undefined;
  for (let i = 0; i < clampedIndex; i += 1) {
    options.onBeforeMove?.(state, i);
    const rec: MoveRecord = record.moves[i];
    if (
      !options.replayCompatibility &&
      (!rec ||
        rec.moveNumber !== i + 1 ||
        (rec.player !== state.currentPlayer && !recordedDeparture(state, rec.type)) ||
        state.gameStatus !== 'active')
    ) {
      throw new Error(`Cannot replay move ${i + 1}. Unexpected number, actor or game status.`);
    }

    const move: Move = {
      id: `record-${record.id}-${i}`,
      player: rec.player,
      type: rec.type,
      // Spatial metadata
      ...(rec.from !== undefined ? { from: rec.from } : {}),
      ...(rec.to !== undefined ? { to: rec.to } : {}),
      ...(rec.direction !== undefined ? { direction: rec.direction } : {}),
      ...(rec.captureTarget !== undefined ? { captureTarget: rec.captureTarget } : {}),
      ...(rec.leaves ? { leaves: rec.leaves } : {}),
      // Placement metadata
      ...(rec.placementCount !== undefined ? { placementCount: rec.placementCount } : {}),
      ...(rec.placedOnStack !== undefined ? { placedOnStack: rec.placedOnStack } : {}),
      // Line/territory processing metadata. These fields are critical for TS↔Python
      // parity: when present, they carry the canonical geometry chosen by Python's
      // GameEngine for lines and territory regions, and should be preferred over
      // re-detection during replay.
      ...(rec.formedLines !== undefined ? { formedLines: rec.formedLines } : {}),
      ...(rec.collapsedMarkers !== undefined ? { collapsedMarkers: rec.collapsedMarkers } : {}),
      ...(rec.disconnectedRegions !== undefined
        ? { disconnectedRegions: rec.disconnectedRegions }
        : {}),
      ...(rec.eliminatedRings !== undefined ? { eliminatedRings: rec.eliminatedRings } : {}),
      ...(rec.eliminationContext !== undefined
        ? { eliminationContext: rec.eliminationContext }
        : {}),
      ...(rec.recoveryOption !== undefined ? { recoveryOption: rec.recoveryOption } : {}),
      ...(rec.recoveryMode !== undefined ? { recoveryMode: rec.recoveryMode } : {}),
      ...(rec.collapsePositions !== undefined ? { collapsePositions: rec.collapsePositions } : {}),
      ...(rec.extractionStacks !== undefined ? { extractionStacks: rec.extractionStacks } : {}),
      // Replay-focused timing metadata. We do not attempt to reconstruct real
      // wall-clock timestamps; thinkTime is preserved when available.
      timestamp: new Date(0),
      thinkTime: rec.thinkTimeMs ?? 0,
      moveNumber: rec.moveNumber,
    } as Move;

    let result: ReturnType<typeof processTurn>;
    try {
      result = processTurn(state, move, replayOptions);
    } catch (error) {
      const reason = error instanceof Error ? error.message : 'Illegal action';
      throw new Error(`Cannot replay move ${i + 1}. ${reason}`);
    }
    terminalReason = result.victoryResult?.reason;
    // processTurn does not record the move; hosts append it. Without the
    // history the end-of-turn checks saw a turn with no action and sent the
    // player to forced elimination, so every later move failed.
    state =
      result.nextState.moveHistory.length > state.moveHistory.length
        ? result.nextState
        : { ...result.nextState, moveHistory: [...state.moveHistory, move] };
    if (!options.replayCompatibility && startsNextTurn(state, move) && !terminalReason) {
      const lastAction = i + 1 === moves.length;
      const winner =
        trackTurnStartLps(state, lps) ??
        (record.outcome === 'last_player_standing' && isLastPlayerWithRings(state, record.winner)
          ? record.winner
          : undefined);
      if (winner !== undefined && lastAction) {
        terminalReason = 'last_player_standing';
        state = { ...state, winner, gameStatus: 'completed', currentPhase: 'game_over' };
      }
    }
    const changed = substitutions.get(i + 1);
    if (changed)
      state = {
        ...state,
        players: state.players.map((p) =>
          changed.has(p.id) && p.type === 'ai' ? { ...p, username: 'Local AI (weaker)' } : p
        ),
      };
  }

  if (!options.replayCompatibility && clampedIndex === moves.length) {
    if (record.totalMoves !== moves.length) {
      throw new Error(
        `Cannot replay move ${Math.min(record.totalMoves, moves.length) + 1}. Inconsistent length.`
      );
    }
    if (
      record.winner !== undefined &&
      state.gameStatus === 'completed' &&
      state.winner !== record.winner
    ) {
      throw new Error(
        `Cannot replay move ${moves.length}. Recorded winner disagrees with the board.`
      );
    }
    if (!record.metadata?.tags?.includes('result_unavailable')) {
      const score = readFinalScore(record.finalScore, numPlayers);
      if (score && !matchesFinalScore(score, scorePosition(state)))
        throw new Error(
          `Cannot replay move ${moves.length}. Recorded score disagrees with the board.`
        );
      const external = ['timeout', 'resignation', 'abandonment'].includes(record.outcome);
      // A host can close a game with no people left to play it. That
      // closure has no winning seat and adds no move to the board.
      const closedWithoutWinner =
        record.outcome === 'abandonment' &&
        record.winner === undefined &&
        playsOnAfterDeparture(state) &&
        record.metadata?.eligibleForTraining === false &&
        record.metadata.sourceId === record.id &&
        Array.isArray(record.metadata.tags) &&
        record.metadata.tags.includes('backend_history') &&
        record.metadata.tags.includes('host_closed_without_winner');
      if (
        external &&
        recordsDepartures(state) &&
        state.gameStatus !== 'completed' &&
        !closedWithoutWinner
      )
        throw new Error('Missing effective departure event for recorded outcome.');
      if (
        external &&
        (record.winner === undefined
          ? record.outcome !== 'abandonment'
          : !state.players.some((p) => p.playerNumber === record.winner))
      )
        throw new Error('Invalid winner for external outcome.');
      // Some diagnostic prefixes have neither a result nor a score. Real
      // history records must end for the reason the engine reproduced.
      if (score || record.metadata?.tags?.includes('backend_history') || external) {
        if (state.gameStatus === 'completed') {
          const reason = terminalReason === 'stalemate_resolution' ? 'draw' : terminalReason;
          if (!reason || reason !== record.outcome)
            throw new Error(
              `Cannot replay move ${moves.length}. Recorded outcome reason disagrees with the board.`
            );
          if (state.winner !== record.winner)
            throw new Error('Missing or inconsistent replay winner.');
        } else if (!external)
          throw new Error('The recorded moves end while the game is still active.');
      }
    }
  }
  // A timeout or resignation is an external event. Only a confirmed
  // terminal record may supply it, never an arbitrary prefix.
  if (
    clampedIndex === moves.length &&
    state.gameStatus === 'active' &&
    !record.metadata?.tags?.includes('result_unavailable') &&
    ['timeout', 'resignation', 'abandonment'].includes(record.outcome)
  ) {
    return {
      ...state,
      gameStatus: record.outcome === 'abandonment' ? 'abandoned' : 'completed',
      currentPhase: 'game_over',
      ...(record.winner !== undefined && { winner: record.winner }),
    };
  }
  return state;
}
