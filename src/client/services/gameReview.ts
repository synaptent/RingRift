import type { GameRecord } from '../../shared/types/gameRecord';
import {
  BOARD_CONFIGS,
  type BoardState,
  type GameResult,
  type GameState,
  type Move,
} from '../../shared/types/game';
import { getGuestGame, type LocalGameRecord } from './LocalGameStorage';
import { readStoredMove } from '../../shared/replay/storedMove';
import {
  computeTerritoryVictoryMinimum,
  fingerprintGameState,
  summarizeBoard,
} from '../../shared/engine/core';
import { sameBoardPoints, samePlaybackOwners } from '../utils/boardScores';
import { isLegalForcedElimination } from '../../shared/engine/globalActions';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import { getEffectiveRingsPerPlayer } from '../../shared/engine/rulesConfig';
import {
  pointsOf,
  pointsTarget,
  usesMultiplierScoring,
} from '../../shared/engine/multiplierScoring';
import { matchesFinalScore, readFinalScore, scorePosition } from '../../shared/engine/finalScore';
import { winnerAfterDeparture } from '../../shared/engine/departureWinner';
import { playsOnAfterDeparture, recordsDepartures } from '../../shared/engine/departures';
import type { NotationSource } from '../../shared/engine/gameNotation';
import {
  replaySandboxActions,
  reconstructStateAtMove,
  reconstructStateAtMoveWithOptions,
} from '../../shared/engine/replayHelpers';
import { gameApi } from './api';
import { adaptHistoryToGameRecord } from './ReplayService';
import { matchesRoomStackPayment } from './reviewStackPayment';
import { checkReviewRounds, isTerminalReplayStatus, reviewRounds } from '../utils/replayRead';

export interface GameReview {
  moves: readonly Move[];
  /** Zero is the starting position. N is the position after N actions. */
  boardAt: (step: number) => BoardState | null;
  /** Optional full GameState snapshot at step N (0..moves.length) for rich review tools. */
  stateAt?: (step: number) => GameState | null;
  /** Result for the final review step. A points graph alone cannot tell who won on territory. */
  localReason?: GameResult['reason'];
  /** Timeout without a departure move. Applies only at the last frame. */
  clockEnding?: { expiredSeat: number; winner: number };
  /** An external resignation identifies the winner, not necessarily who left. */
  resignationWinner?: number;
  /** The file this review was imported from, so exporting it keeps what the file said. */
  source?: NotationSource;
}

/** Only hosted games can verify a resignation before the first move. */
export function canOfferReview(
  game: GameState,
  result?: Pick<GameResult, 'reason'> | null,
  source: 'sandbox' | 'hosted' = 'sandbox'
): boolean {
  if (game.moveHistory.length) return true;
  const external =
    result?.reason === 'timeout' || (source === 'hosted' && result?.reason === 'resignation');
  return external && !recordsDepartures(game);
}

// Only a human clock can end a game without a departure action.
// In older multiplayer games the order of the remaining seats also matters.
function clockWinner(game: GameState): number | undefined {
  const owner = game.players.find((p) => p.playerNumber === game.currentPlayer);
  return owner?.type === 'human' ? winnerAfterDeparture(game, game.currentPlayer) : undefined;
}

// With recorded departures the last action already describes the clock and
// the turn may have advanced. Otherwise the human to move ran out of time.
export function reviewClock(
  game: GameState,
  winner: number | undefined,
  replayedSeat = game.currentPlayer
): GameReview['clockEnding'] {
  if (recordsDepartures(game)) return undefined;
  const expiredSeat = game.currentPlayer;
  if (winner === undefined || winner !== game.winner || winner !== clockWinner(game)) {
    throw new Error('The recorded clock differs from the game result.');
  }
  if (expiredSeat !== replayedSeat) {
    throw new Error('The recorded clock belongs to a different player.');
  }
  return { expiredSeat, winner };
}

// Compare reserves at the end, after any swap. A snapshot can reorder
// the seats without changing which player paid for the last placement.
function reviewHandError(game: GameState, final: GameState): string | undefined {
  for (const seat of final.players) {
    const live = game.players.find((player) => player.playerNumber === seat.playerNumber);
    if (live?.ringsInHand !== seat.ringsInHand) {
      return 'The recorded rings in hand differ from the game.';
    }
  }
  return undefined;
}

function checkSandboxResult(game: GameState, frame: GameState, result?: GameResult | null) {
  // A snapshot can precede the host's decision. Once it declares a result,
  // its winner is also the one used by the notation exporter.
  if (
    ((frame.winner !== undefined || isTerminalReplayStatus(frame.gameStatus)) &&
      frame.winner !== game.winner) ||
    (result && result.winner !== game.winner) ||
    (result?.reason === 'draw' && game.winner !== undefined)
  ) {
    throw new Error('The recorded winner differs from the practice game.');
  }

  const score = announcedReviewScore(result?.finalScore, game.players.length);
  if (!score) return;
  const expected = scorePosition(game);
  if (matchesFinalScore(score, expected)) return;

  // The sandbox also reports stack heights by controller, whereas a replay
  // counts each ring by colour and includes the hand. Match one whole score.
  const ringsRemaining: Record<number, number> = {};
  for (const seat of game.players) ringsRemaining[seat.playerNumber] = 0;
  for (const stack of game.board.stacks.values()) {
    ringsRemaining[stack.controllingPlayer] += stack.stackHeight;
  }
  if (!matchesFinalScore(score, { ...expected, ringsRemaining })) {
    throw new Error('The recorded score differs from the practice game.');
  }
}

export async function loadSandboxReview(
  game: GameState,
  snapshot: (step: number) => GameState | null,
  result?: GameResult | null
): Promise<GameReview> {
  // Scenarios may start partway through a game. Never invent their opening.
  const moves = game.moveHistory.slice();
  const incomplete = 'No complete set of snapshots is available for this game.';
  let clockEnding: GameReview['clockEnding'];
  if (result?.reason === 'timeout') {
    if (game.gameStatus !== 'completed' || game.currentPhase !== 'game_over')
      throw new Error(incomplete);
    clockEnding = reviewClock(game, result.winner);
  }

  // Scenario saves retain every move. The structured entries restart on
  // reload, so entry zero describes the first move *after* the saved prefix.
  const prefix = moves.length - game.history.length;
  if ((!moves.length && !clockEnding) || prefix < 0 || (prefix > 0 && !result))
    throw new Error(incomplete);

  // The review labels and sidebar read moveHistory. Verify each choice against
  // the recorded action without relying on regenerated IDs or timings.
  for (let index = prefix; index < moves.length; index++) {
    checkRecordedAction(game, moves[index], index, prefix);
  }

  // Resolve once. Scrubbing must not ask a reset engine for an earlier game's boards.
  const boards: BoardState[] = [];
  const states: GameState[] = [];
  for (let step = 0; step <= moves.length; step++) {
    const state = snapshot(step);
    if (
      !state ||
      state.id !== game.id ||
      state.board.type !== game.boardType ||
      state.board.size !== game.board.size ||
      !sameTerritoryRules(game, state) ||
      (clockEnding &&
        step === moves.length &&
        (state.currentPlayer !== clockEnding.expiredSeat || state.winner !== clockEnding.winner))
    )
      throw new Error(incomplete);
    const index = step - prefix;
    const action = game.history[index]?.action;
    checkReviewPayment(
      state,
      step,
      moves[step]?.eliminationContext ?? action?.eliminationContext,
      moves[step],
      action
    );
    // Board summaries stop at the cap. Check either neighboring action
    // independently, even when the other one only has a legacy summary.
    const beforeRings = recordedRingOrder(game.history[index]?.stateHashBefore);
    const afterRings = recordedRingOrder(game.history[index - 1]?.stateHashAfter);
    if (beforeRings !== undefined || afterRings !== undefined) {
      const actual = recordedRingOrder(fingerprintGameState(state));
      if (beforeRings !== undefined && actual !== beforeRings) throw new Error(incomplete);
      if (afterRings !== undefined && actual !== afterRings) throw new Error(incomplete);
    }
    // Some snapshots are taken before the action is appended to moveHistory.
    // Compare the recorded board instead of inferring the step from that length.
    const before = game.history[index]?.boardBeforeSummary;
    const after = game.history[index - 1]?.boardAfterSummary;
    if (before || after) {
      const actual = summarizeBoard(state.board);
      for (const expected of [before, after]) {
        if (!expected) continue;
        for (const key of ['stacks', 'markers', 'collapsedSpaces'] as const) {
          if (
            actual[key].length !== expected[key].length ||
            actual[key].some((value, i) => value !== expected[key][i])
          )
            throw new Error(incomplete);
        }
      }
    }
    if (step === moves.length) {
      if (!sameBoard(game.board, state.board)) throw new Error(incomplete);
      // A corrected score can leave every stack in place. Compare by seat,
      // including when the last snapshot predates the final log entry.
      if (!samePlaybackOwners(game, state) || !sameBoardPoints(game, state)) {
        throw new Error('The recorded score or markers differ from the final snapshot.');
      }
      const handError = reviewHandError(game, state);
      if (handError) throw new Error(handError);
      checkSandboxResult(game, state, result);
    }
    boards.push(state.board);
    states.push(state);
  }
  if (prefix > 0 && result) {
    // No independent action log for the prefix. Replay from the real opening
    // and require every frame, the final score and the host's ending to agree.
    const review = replayRecording(states[0], game, moves, {
      boardType: game.boardType,
      numPlayers: game.players.length,
      victoryReason: result.reason,
      winnerPlayerNumber: result.winner ?? null,
    });
    for (const [step, board] of boards.entries()) {
      const replayed = review.boardAt(step);
      if (!replayed || !sameBoard(board, replayed)) throw new Error(incomplete);
    }
    return review;
  }
  return {
    moves,
    ...(result && { localReason: result.reason }),
    ...(clockEnding && { clockEnding }),
    boardAt: (step) => (Number.isInteger(step) ? (boards[step] ?? null) : null),
    stateAt: (step) => (Number.isInteger(step) ? (states[step] ?? null) : null),
  };
}

// Only rings-v2 records the top-to-bottom order, in the last field.
// Compare that field alone: host phase and winner metadata can change
// between the two recordings of the same board.
function recordedRingOrder(checkpoint?: string): string | undefined {
  if (!checkpoint?.includes('#rings-v2:')) return undefined;
  return checkpoint.slice(checkpoint.lastIndexOf('#') + 1);
}

function sameBoard(a: BoardState, b: BoardState): boolean {
  if (
    a.type !== b.type ||
    a.size !== b.size ||
    a.stacks.size !== b.stacks.size ||
    a.markers.size !== b.markers.size ||
    a.collapsedSpaces.size !== b.collapsedSpaces.size
  )
    return false;
  // Stack height and cap alone cannot distinguish buried rings.
  for (const [key, stack] of a.stacks) {
    const other = b.stacks.get(key);
    if (
      !other ||
      stack.controllingPlayer !== other.controllingPlayer ||
      stack.capHeight !== other.capHeight ||
      stack.stackHeight !== other.stackHeight ||
      stack.rings.length !== other.rings.length ||
      stack.rings.some((owner, i) => owner !== other.rings[i])
    )
      return false;
  }
  for (const [key, marker] of a.markers)
    if (marker.player !== b.markers.get(key)?.player) return false;
  for (const [key, owner] of a.collapsedSpaces)
    if (owner !== b.collapsedSpaces.get(key)) return false;
  return true;
}

// A game-over notice can precede the board and contain only some counters.
// Only a complete seat-by-seat score can contradict a verified recording.
export function announcedReviewScore(score: GameResult['finalScore'] | undefined, seats: number) {
  try {
    return readFinalScore(score, seats);
  } catch {
    return undefined;
  }
}

export function reviewScoreError(
  final: GameState,
  announced?: GameResult['finalScore']
): string | undefined {
  const score = announcedReviewScore(announced, final.players.length);
  // Never score a retained room board. Use the recording's actual last
  // position, including all rings in hand and buried rings after swaps.
  if (score && !matchesFinalScore(score, scorePosition(final))) {
    return 'The recorded game does not match the announced score.';
  }
  return undefined;
}

// Compare the reconstructed final seats. Details list the original owners,
// before swap_sides. Display names can change and older recordings may
// synthesize ids for computer seats that have no account in details.
export function reviewPlayerError(game: GameState, final: GameState): string | undefined {
  for (const player of game.players) {
    const recorded = final.players.find((p) => p.playerNumber === player.playerNumber);
    if (
      !recorded ||
      recorded.type !== player.type ||
      (player.type === 'human' && recorded.id !== player.id)
    ) {
      return 'The recorded players differ from this game.';
    }
  }
  return undefined;
}

// Both hosted views must check the end of the recording, even when the
// rejoined room omitted its move list or only corrected a player's score.
export function reviewBoardError(game: GameState, final: GameState): string | undefined {
  try {
    if (!sameBoard(game.board, final.board)) {
      return 'The recorded moves do not reproduce the final board.';
    }
    // Apply the same seat and marker checks on retry as on a room update.
    // An unchanged stack layout alone cannot confirm the recorded score.
    if (!samePlaybackOwners(final, game)) {
      return 'The recorded ring credits or markers differ from the game.';
    }
    if (
      usesMultiplierScoring(game) !== usesMultiplierScoring(final) ||
      (usesMultiplierScoring(game) && pointsTarget(game) !== pointsTarget(final))
    ) {
      return 'The recorded scoring rules differ from the game.';
    }
    if (!sameBoardPoints(final, game)) return 'The recorded points differ from the game.';
    return reviewHandError(game, final);
  } catch {
    return 'Could not verify the final board.';
  }
}

function sameAction(a: Move, b: Move): boolean {
  return (
    !!a &&
    !!b &&
    a.moveNumber === b.moveNumber &&
    a.type === b.type &&
    moveMatchKey(a) === moveMatchKey(b)
  );
}

// The same stack can pay one ring for a line or a whole cap for territory.
// moveMatchKey identifies the stack. A correction to its cost or source
// must also invalidate the review, even when the move ID stays the same.
function paymentKey(move: Move): string | undefined {
  if (move.type !== 'forced_elimination' && move.type !== 'eliminate_rings_from_stack')
    return undefined;
  const source = move.eliminationFromStack;
  return JSON.stringify([
    move.eliminationContext ?? (move.type === 'forced_elimination' ? 'forced' : undefined),
    move.eliminatedRings?.map(({ player, count }) => [player, count]),
    source && [
      source.position.x,
      source.position.y,
      source.position.z,
      source.capHeight,
      source.totalHeight,
    ],
  ]);
}

// A server correction can keep the same count and IDs. Compare the full
// set of choices once per final snapshot, excluding clocks and transport data.
export function reviewActionRevision(moves: readonly Move[]): string | null {
  try {
    return JSON.stringify(
      moves.map((move) => [move.moveNumber, move.type, moveMatchKey(move), paymentKey(move)])
    );
  } catch {
    // An incomplete correction invalidates the replay without breaking the room.
    return null;
  }
}

// Older recordings may omit the cost or context. Check each field that
// both sides supply independently. Stored moves omit the stack geometry.
function conflictingStackPayments(a: Move, b: Move): boolean {
  if (a.type !== 'eliminate_rings_from_stack') return false;
  if (a.eliminationContext && b.eliminationContext && a.eliminationContext !== b.eliminationContext)
    return true;
  const left = a.eliminatedRings;
  const right = b.eliminatedRings;
  if (!left || !right) return false;
  return (
    left.length !== right.length ||
    left.some(({ player, count }, i) => player !== right[i]?.player || count !== right[i]?.count)
  );
}

export function checkReviewActions(
  roomMoves: readonly Move[],
  movesForDisplay: readonly Move[]
): void {
  // A resignation can leave the same board after different actions. When
  // the host supplied a timeline, check it as well as the final position.
  if (roomMoves.length && roomMoves.length !== movesForDisplay.length)
    throw new Error('The recorded history length differs from this game.');
  for (const [index, live] of roomMoves.entries()) {
    const saved = movesForDisplay[index];
    if (!sameAction(live, saved) || conflictingStackPayments(live, saved)) {
      throw new Error(`Cannot replay move ${index + 1}. The recorded actions disagree.`);
    }
  }
}

// A room refresh replaces objects even when only timestamps or server IDs
// change. Preserve the scrubber unless the recording itself needs rechecking.
export function sameReviewPosition(
  a?: GameState,
  b?: GameState,
  reason?: GameResult['reason']
): boolean {
  if (a === b) return true;
  if (!a || !b || a.id !== b.id || a.currentPlayer !== b.currentPlayer) return false;
  try {
    if (
      a.moveHistory.length !== b.moveHistory.length ||
      !sameReplayRules(a, b) ||
      reviewBoardError(a, b) ||
      reviewPlayerError(a, b)
    )
      return false;
    // A completed game may be labelled finished after a refresh. An
    // abandonment cannot confirm the same clock or opening resignation.
    if ((a.gameStatus === 'abandoned') !== (b.gameStatus === 'abandoned')) return false;
    if (reason === 'timeout' && !recordsDepartures(a) && clockWinner(a) !== clockWinner(b))
      return false;
    for (let i = a.moveHistory.length - 1; i >= 0; i--) {
      const previous = a.moveHistory[i];
      const next = b.moveHistory[i];
      if (!sameAction(previous, next) || paymentKey(previous) !== paymentKey(next)) return false;
    }
    return true;
  } catch {
    // An incomplete correction cannot confirm an older recording.
    return false;
  }
}

// Action keys identify the chosen stack. Only the pre-move board can
// confirm a payment, even when both logs report the same incorrect cost.
function checkReviewPayment(
  state: GameState,
  index: number,
  context: Move['eliminationContext'],
  ...copies: (Move | undefined)[]
): void {
  for (const move of copies) {
    if (
      move?.type === 'eliminate_rings_from_stack' &&
      !matchesRoomStackPayment(state.board, move, context)
    ) {
      throw new Error(`Cannot replay move ${index + 1}. The stack payment differs from the board.`);
    }
    if (move?.type !== 'forced_elimination') continue;
    // Persisted JSON can omit the payment. A supplied list must contain
    // an actual entry before the engine can check its payer and cap.
    const cost = move.eliminatedRings;
    if (
      (cost != null && (!Array.isArray(cost) || cost[0] == null)) ||
      !isLegalForcedElimination(state, move)
    ) {
      throw new Error(
        `Cannot replay move ${index + 1}. The forced elimination differs from the board.`
      );
    }
  }
}

// A legacy recording can omit a cap cost. Check the room's copy against
// the pre-move board in the same pass that builds the final position.
export function reconstructReviewPosition(
  record: GameRecord,
  index: number,
  roomMoves?: readonly Move[]
): GameState {
  if (
    !roomMoves?.some(
      (move) => move.type === 'forced_elimination' || move.type === 'eliminate_rings_from_stack'
    )
  )
    return reconstructStateAtMove(record, index);

  return reconstructStateAtMoveWithOptions(record, index, {
    skipAutoLineProcessing: true,
    skipSingleTerritoryAutoProcess: true,
    onBeforeMove: (state, i) =>
      checkReviewPayment(state, i, record.moves[i]?.eliminationContext, roomMoves[i]),
  });
}

function checkRecordedAction(game: GameState, move: Move, index: number, prefix = 0): void {
  const entry = game.history[index - prefix];
  if (
    !move ||
    (prefix > 0 && entry?.moveNumber !== index + 1) ||
    !entry?.action ||
    entry.actor !== move.player ||
    entry.action.type !== move.type ||
    moveMatchKey(entry.action) !== moveMatchKey(move)
  ) {
    throw new Error(`Cannot replay move ${index + 1}. The recorded actions disagree.`);
  }
}

export type GameReviewLoader = (signal: AbortSignal) => Promise<GameReview>;

async function readHostedRecording(id: string, parent?: AbortSignal, viewerId?: string) {
  const cancelled = () => new DOMException('Review cancelled.', 'AbortError');
  if (parent?.aborted) throw cancelled();

  const controller = new AbortController();
  const { signal } = controller;
  const abort = () => controller.abort();
  parent?.addEventListener('abort', abort, { once: true });
  try {
    const reads = Promise.all([
      gameApi.getGameHistory(id, signal, viewerId),
      gameApi.getGameDetails(id, signal, viewerId),
    ]);
    // Do not start reconstruction if an adapter ignores the cancellation.
    const stopped = new Promise<never>((_, reject) => {
      signal.addEventListener('abort', () => reject(cancelled()), { once: true });
    });
    return await Promise.race([reads, stopped]);
  } catch (error) {
    // Stop a pending sibling, keeping the first failure for the caller.
    controller.abort();
    throw error;
  } finally {
    parent?.removeEventListener('abort', abort);
  }
}

// Even identical stacks and scores can allow different claims. The practice
// board also carries the actual edge connections used for each saved frame.
function sameTerritoryRules(a: GameState, b: GameState): boolean {
  const keys = [
    'territoryClaim',
    'recovery',
    'landTarget',
    'landSpaces',
    'claimStacks',
    'territoryRules',
    'realMoves',
    'leaveRing',
    'leftRings',
    'boardEdges',
    'territoryJoins',
  ] as const;
  return (
    keys.every((key) => (a.rulesOptions?.[key] ?? null) === (b.rulesOptions?.[key] ?? null)) &&
    (a.board.edges ?? null) === (b.board.edges ?? null) &&
    (a.board.territoryJoins ?? null) === (b.board.territoryJoins ?? null)
  );
}

function sameOpeningSetup(a: GameState, b: GameState): boolean {
  return (
    sameTerritoryRules(a, b) &&
    (a.rulesOptions?.swapRuleEnabled ?? false) === (b.rulesOptions?.swapRuleEnabled ?? false) &&
    getEffectiveRingsPerPlayer(a.boardType, a.rulesOptions) ===
      getEffectiveRingsPerPlayer(b.boardType, b.rulesOptions)
  );
}

/** Collect the immutable board references in one strict pass. Replaying
 * every prefix on every slider tick is prohibitively slow on large boards. */
export async function loadOnlineReview(
  game: GameState,
  signal?: AbortSignal,
  announcedReason?: GameResult['reason'],
  announcedScore?: GameResult['finalScore'],
  viewerId?: string
): Promise<GameReview> {
  const [history, details] = await readHostedRecording(game.id, signal, viewerId);
  if (
    !history ||
    history.gameId !== game.id ||
    !history.result ||
    !Array.isArray(history.moves) ||
    !Array.isArray(details?.players) ||
    !isTerminalReplayStatus(details.status)
  ) {
    throw new Error('No completed move record is available for this game.');
  }
  // Without actions the room must confirm a resignation. The adapter
  // verifies the saved move count, including zero, for completed games.
  const opening = history.moves.length === 0;
  const resignation = history.result.reason === 'resignation' && announcedReason === 'resignation';
  if (
    (opening && history.result.reason !== 'timeout' && !resignation) ||
    ((opening || history.result.reason === 'timeout') &&
      (!['completed', 'finished'].includes(game.gameStatus) ||
        !['completed', 'finished'].includes(details.status)))
  ) {
    throw new Error('No completed move record is available for this game.');
  }
  const { record, movesForDisplay } = adaptHistoryToGameRecord(history, details);
  if (record.numPlayers !== game.players.length)
    throw new Error('The recorded player count differs from this game.');

  checkReviewRounds(reviewRounds(game), record.rulesOptions?.lpsRoundsRequired);

  // A resignation and a timeout can leave identical moves, board and winner.
  // Match ReplayService's mapping of legacy game_completed records.
  const expectedOutcome = announcedReason === 'game_completed' ? 'draw' : announcedReason;
  if (expectedOutcome !== undefined && record.outcome !== expectedOutcome) {
    throw new Error('The recorded ending differs from the game result.');
  }

  checkReviewActions(game.moveHistory, movesForDisplay);

  const boards: BoardState[] = [];
  const states: GameState[] = [];
  const final = reconstructStateAtMoveWithOptions(record, record.totalMoves, {
    onBeforeMove: (state, index) => {
      checkReviewPayment(
        state,
        index,
        record.moves[index]?.eliminationContext,
        game.moveHistory[index]
      );
      boards.push(state.board);
      states.push(state);
    },
  });
  if (final.gameStatus !== 'completed' && final.gameStatus !== 'abandoned') {
    throw new Error('The recorded moves end while the game is still active.');
  }
  if (record.winner !== game.winner || final.winner !== game.winner) {
    throw new Error('The recorded winner differs from the game result.');
  }
  // A short game can reproduce the final stacks with a different initial
  // supply or swap rule. Keep the retry consistent with sameReviewPosition.
  if (!sameOpeningSetup(game, final)) {
    throw new Error('The recorded opening rules differ from this game.');
  }
  const mismatch = reviewBoardError(game, final) ?? reviewScoreError(final, announcedScore);
  if (mismatch) throw new Error(mismatch);
  let clockEnding: GameReview['clockEnding'];
  let resignationWinner: number | undefined;
  if (
    (record.outcome === 'timeout' || record.outcome === 'resignation') &&
    recordsDepartures(final) !== recordsDepartures(game)
  ) {
    throw new Error('The recorded clock or resignation rules differ from the game.');
  }
  if (record.outcome === 'timeout') {
    clockEnding = reviewClock(game, final.winner, final.currentPlayer);
  } else if (record.outcome === 'resignation' && !recordsDepartures(final)) {
    resignationWinner = final.winner;
  }
  const playerError = reviewPlayerError(game, final);
  if (playerError) throw new Error(playerError);
  boards.push(final.board);
  states.push(final);
  return {
    moves: movesForDisplay,
    localReason: record.outcome,
    ...(clockEnding && { clockEnding }),
    ...(resignationWinner !== undefined && { resignationWinner }),
    boardAt: (step) => (Number.isInteger(step) ? (boards[step] ?? null) : null),
    stateAt: (step) => (Number.isInteger(step) ? (states[step] ?? null) : null),
  };
}

// Match VictoryAggregate.getTerritoryVictoryMinimum for saves that predate
// the per-player minimum. Keep a deliberately lowered legacy threshold.
function territoryMinimum(state: GameState): number {
  if (state.territoryVictoryMinimum != null) return state.territoryVictoryMinimum;
  const spaces = BOARD_CONFIGS[state.boardType].totalSpaces;
  const derived = computeTerritoryVictoryMinimum(spaces, state.players.length, state.rulesOptions);
  return Math.min(derived, state.territoryVictoryThreshold ?? derived);
}

// Compare the saved rules with their historical defaults. A legal move sequence
// can produce the same board under different victory conditions.
function sameReplayRules(opening: GameState, end: GameState): boolean {
  const a = opening.rulesOptions;
  const b = end.rulesOptions;
  const openingRounds = reviewRounds(opening);
  const optional = ['turnProtocol', 'departureProtocol', 'scoring'] as const;
  return (
    optional.every((key) => (a?.[key] ?? null) === (b?.[key] ?? null)) &&
    sameOpeningSetup(opening, end) &&
    territoryMinimum(opening) === territoryMinimum(end) &&
    (usesMultiplierScoring(opening)
      ? pointsTarget(opening) === pointsTarget(end)
      : opening.victoryThreshold === end.victoryThreshold) &&
    openingRounds !== null &&
    openingRounds === reviewRounds(end)
  );
}

// scorePosition covers territory and rings, but multiplier points depend on
// which stacks survived each turn. Compare those totals by seat.
function sameReplayPoints(replayed: GameState, saved: GameState): boolean {
  if (!usesMultiplierScoring(replayed)) return true;
  const expected = pointsOf(replayed);
  // A timeout before the first move has no score yet. A partial score is invalid.
  const recorded = saved.turnPoints === undefined ? pointsOf(saved) : saved.turnPoints?.points;
  return (
    Array.isArray(expected) &&
    expected.length === replayed.players.length &&
    Array.isArray(recorded) &&
    recorded.length === expected.length &&
    replayed.players.every(({ playerNumber }, i) => {
      // Each score array follows its own players array, as in pointsWinner.
      const seat = saved.players.findIndex((player) => player.playerNumber === playerNumber);
      return seat >= 0 && Number.isFinite(expected[i]) && expected[i] === recorded[seat];
    })
  );
}

/** Recheck a private browser recording before displaying even its first board. */
export async function loadGuestReview(id: string): Promise<GameReview> {
  const stored = await getGuestGame(id);
  if (!stored) throw new Error('The recorded game is no longer available in this browser.');
  return replayRecording(stored.initialState, stored.finalState, stored.moves, stored.metadata);
}

function replayRecording(
  opening: GameState,
  end: GameState,
  raw: unknown[],
  metadata: Pick<
    LocalGameRecord['metadata'],
    'boardType' | 'numPlayers' | 'gameId' | 'victoryReason' | 'winnerPlayerNumber'
  >
): GameReview {
  if (
    !opening ||
    !end ||
    !metadata ||
    !opening.board ||
    !end.board ||
    !Array.isArray(opening.players) ||
    !Array.isArray(end.players) ||
    !Array.isArray(end.moveHistory)
  ) {
    throw new Error('The recorded game is incomplete or inconsistent.');
  }
  const count = opening.players.length;
  if (
    !Array.isArray(raw) ||
    raw.length !== end.moveHistory.length ||
    // The opening clock can expire before a placement. Replay still has to
    // confirm the unchanged board, human seat and winner below.
    (raw.length === 0 &&
      (metadata.victoryReason !== 'timeout' ||
        !Array.isArray(opening.moveHistory) ||
        opening.winner !== undefined ||
        end.currentPlayer !== opening.currentPlayer ||
        end.currentPhase !== 'game_over')) ||
    count !== metadata.numPlayers ||
    count < 2 ||
    count > 4 ||
    end.players.length !== count ||
    opening.board.type !== opening.boardType ||
    end.board.type !== end.boardType ||
    (metadata.gameId !== undefined && metadata.gameId !== end.id) ||
    new Set(opening.players.map((p) => p.id)).size !== count ||
    count !== new Set(opening.players.map((p) => p.playerNumber)).size ||
    opening.players.some(
      (p) => !Number.isInteger(p.playerNumber) || p.playerNumber < 1 || p.playerNumber > count
    ) ||
    opening.boardType !== metadata.boardType ||
    opening.boardType !== end.boardType ||
    !sameReplayRules(opening, end) ||
    opening.id !== end.id ||
    end.gameStatus !== 'completed' ||
    (metadata.winnerPlayerNumber ?? undefined) !== end.winner
  ) {
    throw new Error('The recorded game is incomplete or inconsistent.');
  }
  const outcome = metadata.victoryReason;
  if (
    outcome !== 'ring_elimination' &&
    outcome !== 'territory_control' &&
    outcome !== 'last_player_standing' &&
    outcome !== 'timeout' &&
    outcome !== 'game_completed' &&
    outcome !== 'draw'
  ) {
    throw new Error('The recorded result is unavailable for review.');
  }
  const parse = (row: Move, i: number) => {
    return readStoredMove(
      { moveNumber: row?.moveNumber, moveType: row?.type, moveData: row },
      i + 1,
      count
    );
  };
  // A reload restarts structured history but keeps the full move list.
  const timeline = Array.isArray(end.history) ? end.history : [];
  const prefix = raw.length - timeline.length;
  if (prefix < 0) throw new Error('The action history is longer than the recording.');
  const moves = raw.map((value, i) => {
    const parsed = parse(value as Move, i);
    const mirrored = end.moveHistory[i];
    if (mirrored !== value && JSON.stringify(parsed) !== JSON.stringify(parse(mirrored, i)))
      throw new Error('Cannot replay move ' + (i + 1) + '. The two saved action lists disagree.');
    // Autosave can store the same array twice. Check every surviving entry.
    if (i >= prefix) checkRecordedAction(end, mirrored, i, prefix);
    return parsed;
  });
  const boards: BoardState[] = [];
  const states: GameState[] = [];
  const final = replaySandboxActions(
    {
      id: opening.id,
      numPlayers: count,
      moves,
      totalMoves: moves.length,
      outcome,
      finalScore: scorePosition(end),
      ...(end.winner !== undefined ? { winner: end.winner } : {}),
    },
    opening,
    (state) => {
      const index = boards.length;
      // The parser omits the optional source stack. Check the original
      // copies and any structured entry that survived the last reload.
      checkReviewPayment(
        state,
        index,
        moves[index].eliminationContext,
        raw[index] as Move,
        end.moveHistory[index],
        timeline[index - prefix]?.action
      );
      boards.push(state.board);
      states.push(state);
    }
  );
  if (
    !sameBoard(final.board, end.board) ||
    !sameReplayPoints(final, end) ||
    final.players.some(
      (player) =>
        !end.players.some(
          (p) =>
            p.playerNumber === player.playerNumber &&
            p.id === player.id &&
            p.type === player.type &&
            p.ringsInHand === player.ringsInHand
        )
    ) ||
    final.winner !== end.winner ||
    final.gameStatus !== 'completed' ||
    (outcome === 'timeout' &&
      !playsOnAfterDeparture(final) &&
      // Without a departure move the expired clock is still the seat to play.
      // Two different seats can time out with the same winner in older saves.
      (end.currentPlayer !== final.currentPlayer ||
        end.currentPhase !== 'game_over' ||
        final.players.find((p) => p.playerNumber === final.currentPlayer)?.type !== 'human' ||
        winnerAfterDeparture(final, final.currentPlayer) !== end.winner))
  ) {
    throw new Error('The recorded moves do not reproduce the final game.');
  }
  boards.push(final.board);
  states.push(final);
  return {
    moves: raw as Move[],
    localReason: outcome,
    ...(outcome === 'timeout' && !recordsDepartures(final) && final.winner !== undefined
      ? { clockEnding: { expiredSeat: final.currentPlayer, winner: final.winner } }
      : {}),
    boardAt: (step) => (Number.isInteger(step) ? (boards[step] ?? null) : null),
    stateAt: (step) => (Number.isInteger(step) ? (states[step] ?? null) : null),
  };
}
