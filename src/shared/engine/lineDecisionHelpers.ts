/**
 * Line Decision Helpers - Shared line-processing decision logic
 *
 * @module lineDecisionHelpers
 *
 * This module provides line-processing decision enumeration and application.
 * It works in conjunction with LineAggregate which handles the core line
 * detection and collapse mechanics.
 *
 * For line detection geometry, use `./lineDetection.ts` or `./aggregates/LineAggregate.ts`.
 * For line processing decisions, this module is the canonical source.
 *
 * Integration with LineAggregate:
 * - `LineAggregate.findAllLines` - Line detection (geometry)
 * - `LineAggregate.applyProcessLineDecision` - State mutation
 * - `LineAggregate.applyChooseLineRewardDecision` - Reward application
 * - This module - Decision enumeration and orchestration helpers
 */

import type { GameState, Move, Position, LineInfo, BoardType } from '../types/game';
import { positionToString } from '../types/game';
import { findAllLines } from './lineDetection';
import { getEffectiveLineLengthThreshold } from './rulesConfig';
import { computeNextMoveNumber } from './sharedDecisionHelpers';

/**
 * RR-PARITY-FIX-2025-12-21: Get alternate key formats for hex board lookups.
 * Markers may be stored with "x,y" or "x,y,z" format depending on how they
 * were created. This helper returns all possible key formats for a position.
 */
function getPositionKeys(pos: Position, boardType: string): string[] {
  const primaryKey = positionToString(pos);
  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  if (!isHex) {
    return [primaryKey];
  }
  const altKey =
    typeof pos.z === 'number' ? `${pos.x},${pos.y}` : `${pos.x},${pos.y},${-pos.x - pos.y || 0}`;
  return [primaryKey, altKey];
}

/**
 * Shared helpers for line-processing decision enumeration and application.
 *
 * This module is the intended single source of truth for:
 *
 * - Which `process_line` and `choose_line_option` moves are available in a
 *   given `GameState` for a player, and
 * - How those moves should update the board and per-player bookkeeping when
 *   applied.
 *
 * It is designed to absorb the remaining duplication between:
 *
 * - Backend:
 *   - `GameEngine.getValidLineProcessingMoves` and
 *   - [`processLinesForCurrentPlayer`](src/server/game/rules/lineProcessing.ts:1),
 * - Sandbox:
 *   - `sandboxLinesEngine.getValidLineProcessingMoves`, and
 *   - `sandboxLinesEngine.applyLineDecisionMove` /
 *     `ClientSandboxEngine.processLinesForCurrentPlayer`.
 *
 * Geometry (which cells form a line) is delegated to the shared helpers in
 * {@link lineDetection.ts}. The helpers in this module focus on **decision
 * surfaces and state updates**: collapsing markers to territory, returning
 * rings from stacks on those spaces to hand, and flagging when a mandatory
 * self-elimination reward must follow.
 */

/**
 * Options that control how line-processing moves are enumerated.
 */
export interface LineEnumerationOptions {
  /**
   * Whether to re-run line detection from scratch over the current board
   * state (`detect_now`) or to trust `state.board.formedLines`
   * (`use_board_cache`).
   *
   * - In the backend GameEngine, lines are typically detected immediately
   *   after a movement/capture step and cached on the board.
   * - In some sandbox flows, line detection may be re-run on demand.
   *
   * Default: 'use_board_cache'.
   */
  detectionMode?: 'use_board_cache' | 'detect_now';

  /**
   * When `detectionMode === 'detect_now'`, controls which board type /
   * configuration should be used for line-adjacency rules. In almost all
   * cases this is simply `state.board.type`.
   */
  boardTypeOverride?: BoardType;
}

function getEffectiveBoardType(state: GameState, options?: LineEnumerationOptions): BoardType {
  return (options?.boardTypeOverride ?? state.board.type) as BoardType;
}

/**
 * Detect all lines for the given player according to the chosen enumeration
 * options. Geometry is delegated to {@link findAllLines}; when
 * `detectionMode === 'use_board_cache'` and `board.formedLines` is non-empty,
 * that cache is preferred instead.
 */
function detectPlayerLines(
  state: GameState,
  player: number,
  options?: LineEnumerationOptions
): LineInfo[] {
  const board = state.board;
  const mode = options?.detectionMode ?? 'use_board_cache';

  if (mode === 'use_board_cache' && board.formedLines && board.formedLines.length > 0) {
    return board.formedLines.filter((line) => line.player === player);
  }

  // Fresh detection; filter by owner.
  return findAllLines(board).filter((line) => line.player === player);
}

/**
 * Canonical, order-independent key for a line based on its marker positions.
 * This is used to match a Move's embedded `formedLines[0]` back to the
 * current board geometry even if detection order changes.
 */
function canonicalLineKey(line: LineInfo, boardType?: string): string {
  const isHex = boardType === 'hexagonal' || boardType === 'hex8';
  return line.positions
    .map((p) => (isHex ? `${p.x},${p.y},${p.z ?? (-p.x - p.y || 0)}` : positionToString(p)))
    .sort()
    .join('|');
}

/**
 * Resolve the concrete LineInfo on the current board that a decision Move is
 * referring to. Preference order:
 *
 * 1. A line whose canonical position-set matches `move.formedLines[0]`.
 * 2. Fallback to the first line for `move.player` when no exact match exists.
 */
function resolveLineForMove(
  state: GameState,
  move: Move,
  options?: LineEnumerationOptions
): LineInfo | undefined {
  const player = move.player;
  const playerLines = detectPlayerLines(state, player, options);
  if (playerLines.length === 0) {
    return undefined;
  }

  if (move.formedLines && move.formedLines.length > 0) {
    const boardType = getEffectiveBoardType(state, options);
    const target = move.formedLines[0];
    const targetKey = canonicalLineKey(target, boardType);

    const matched = playerLines.find((line) => canonicalLineKey(line, boardType) === targetKey);
    if (matched) {
      return matched;
    }
  }

  // Fallback: preserve historical behaviour of "first line wins" when no
  // precise match can be found.
  return playerLines[0];
}

/**
 * Collapse the given marker positions into territory for `player`, returning
 * rings from any stacks on those spaces to the appropriate players' hands.
 *
 * This helper:
 * - clones the board maps and players array (shallowly),
 * - removes stacks/markers on the collapsed spaces,
 * - marks those spaces as collapsed territory for `player`, and
 * - increments `territorySpaces` for `player` by the number of unique
 *   positions collapsed.
 *
 * It intentionally does **not** change `totalRingsInPlay` or any eliminated
 * counters; rings returned from stacks remain "in play" and are simply moved
 * back to hand.
 */
function collapseLinePositions(
  state: GameState,
  positions: Position[],
  player: number
): { nextState: GameState; collapsedCount: number } {
  const board = state.board;

  const nextBoard = {
    ...board,
    stacks: new Map(board.stacks),
    markers: new Map(board.markers),
    collapsedSpaces: new Map(board.collapsedSpaces),
    territories: new Map(board.territories),
    formedLines: [...board.formedLines],
    eliminatedRings: { ...board.eliminatedRings },
  };

  const nextPlayers = state.players.map((p) => ({ ...p }));
  const collapsedKeys = new Set<string>();
  const boardType = board.type;
  let newlyCollapsedCount = 0;

  for (const pos of positions) {
    const key = positionToString(pos);
    // RR-PARITY-FIX-2025-12-21: For hex boards, try alternate key formats
    // because markers/stacks may be stored with "x,y" or "x,y,z" keys.
    const keysToTry = getPositionKeys(pos, boardType);
    if (keysToTry.some((k) => collapsedKeys.has(k))) {
      continue;
    }
    for (const k of keysToTry) {
      collapsedKeys.add(k);
    }

    // Return any rings on this space to their owners' hands, then remove the
    // stack entirely. This matches the "returned to supply" semantics from
    // the line rules (as opposed to elimination).
    let foundStackKey: string | undefined;
    for (const k of keysToTry) {
      if (nextBoard.stacks.has(k)) {
        foundStackKey = k;
        break;
      }
    }
    const stack = foundStackKey ? nextBoard.stacks.get(foundStackKey) : undefined;
    if (stack && foundStackKey && Array.isArray(stack.rings) && stack.rings.length > 0) {
      for (const ringOwner of stack.rings as number[]) {
        const idx = nextPlayers.findIndex((p) => p.playerNumber === ringOwner);
        if (idx >= 0) {
          const current = nextPlayers[idx];
          nextPlayers[idx] = {
            ...current,
            ringsInHand: (current.ringsInHand ?? 0) + 1,
          };
        }
      }
      nextBoard.stacks.delete(foundStackKey);
    }

    // Remove any marker at this position (try all key formats).
    for (const k of keysToTry) {
      if (nextBoard.markers.has(k)) {
        nextBoard.markers.delete(k);
        break;
      }
    }

    // Mark as collapsed territory for the acting player without double-counting
    // already-collapsed cells.
    const wasCollapsed = keysToTry.some((k) => nextBoard.collapsedSpaces.has(k));
    nextBoard.collapsedSpaces.set(key, player);
    if (!wasCollapsed) {
      newlyCollapsedCount++;
    }
  }

  if (newlyCollapsedCount > 0) {
    const idx = nextPlayers.findIndex((p) => p.playerNumber === player);
    if (idx >= 0) {
      const current = nextPlayers[idx];
      nextPlayers[idx] = {
        ...current,
        territorySpaces: current.territorySpaces + newlyCollapsedCount,
      };
    }
  }

  // Drop any cached formedLines that intersect collapsed spaces (matching both 2D/3D hex keys);
  // callers that care about further lines should re-run detection via findAllLines.
  if (nextBoard.formedLines && nextBoard.formedLines.length > 0) {
    nextBoard.formedLines = nextBoard.formedLines.filter((line) => {
      return !line.positions.some((p) =>
        getPositionKeys(p, boardType).some((k) => collapsedKeys.has(k))
      );
    });
  }

  const nextState: GameState = {
    ...state,
    board: nextBoard,
    players: nextPlayers,
  };

  return { nextState, collapsedCount: newlyCollapsedCount };
}

/**
 * Enumerate `process_line` decision moves for the specified player in the
 * current `GameState`.
 *
 * Semantics:
 *
 * - Only lines owned by `player` are considered.
 * - Line geometry is derived either from `state.board.formedLines` or by
 *   invoking the shared `findAllLines` helper in
 *   [`lineDetection.ts`](src/shared/engine/lineDetection.ts:1), depending on
 *   {@link LineEnumerationOptions.detectionMode}.
 * - Each returned {@link Move} has:
 *   - `type: 'process_line'`,
 *   - `player: player`,
 *   - `formedLines[0]` containing the selected line, and
 *   - `to` set to a representative position on that line (the first position).
 *
 * Error handling:
 *
 * - This helper is pure and does not mutate the input state.
 * - It assumes that board invariants hold (no stack/marker/territory overlap).
 * - For malformed states it is permitted to throw, but must be total for
 *   states produced by the canonical engines.
 */
export function enumerateProcessLineMoves(
  state: GameState,
  player: number,
  options?: LineEnumerationOptions
): Move[] {
  const playerLines = detectPlayerLines(state, player, options);

  if (playerLines.length === 0) {
    return [];
  }

  const boardType = getEffectiveBoardType(state, options);
  // The effective threshold for this board and player count (RR-CANON-R120),
  // as LineAggregate uses. The base BOARD_CONFIGS length is 3 on square8,
  // which offered hosted 2-player games a 3-marker "line" that the rules
  // engine then ignored.
  const minLineLength = getEffectiveLineLengthThreshold(
    boardType,
    state.players.length,
    state.rulesOptions
  );

  const nextMoveNumber = computeNextMoveNumber(state);
  const moves: Move[] = [];

  playerLines.forEach((line, index) => {
    // Filter out lines that do not meet the **base** detection threshold for
    // this board type. For square8 this is 3 markers, matching Python's
    // BoardManager.find_all_lines behaviour. Shorter patterns are ignored.
    if (line.length < minLineLength) {
      return;
    }

    const representative = line.positions[0] ?? { x: 0, y: 0 };
    const lineKey = line.positions.map((p) => positionToString(p)).join('|');

    moves.push({
      id: `process-line-${index}-${lineKey}`,
      type: 'process_line',
      player,
      to: representative,
      formedLines: [line],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: nextMoveNumber,
    } as Move);
  });

  return moves;
}
/**
 * Enumerate `choose_line_option` decision moves for a specific line that has
 * already been selected for processing.
 *
 * Typical usage pattern:
 *
 * 1. Call {@link enumerateProcessLineMoves} and allow the player/AI to choose
 *    a `process_line` move (possibly via a PlayerChoice of type `line_order`).
 * 2. Apply the chosen `process_line` move using
 *    {@link applyProcessLineDecision} to update the board and advance the
 *    line-processing state.
 * 3. If the processed line is longer than the minimum threshold, call
 *    `enumerateChooseLineRewardMoves` to present:
 *    - Option 1: collapse the entire line and earn a ring-elimination reward;
 *    - Option 2: collapse a minimum contiguous subset of markers (no reward).
 *
 * Semantics:
 *
 * - For a line whose length equals the board-configured minimum (`L`):
 *   - Only an implicit "collapse all" option exists; engines may choose to
 *     represent this either as a `process_line` move with no subsequent
 *     `choose_line_option`, or as a single `choose_line_option` move with
 *     `selection: 'COLLAPSE_ALL'`.
 * - For a line longer than `L`:
 *   - One `choose_line_option` move with collapse-all semantics.
 *   - One or more `choose_line_option` moves with minimum-collapse semantics
 *     and `collapsedMarkers` set to each legal contiguous segment of length
 *     `L` along the line.
 *
 * This helper does **not** apply any rewards or board changes; callers must
 * pass the chosen move to {@link applyChooseLineRewardDecision}.
 */
export function enumerateChooseLineRewardMoves(
  state: GameState,
  player: number,
  lineIndex: number
): Move[] {
  if (lineIndex < 0) {
    return [];
  }

  const playerLines = detectPlayerLines(state, player);
  if (playerLines.length === 0 || lineIndex >= playerLines.length) {
    return [];
  }

  const line = playerLines[lineIndex];
  const boardType = getEffectiveBoardType(state);
  const requiredLength = getEffectiveLineLengthThreshold(
    boardType,
    state.players.length,
    state.rulesOptions
  );

  if (!line.positions || line.positions.length === 0) {
    return [];
  }

  if (line.length < requiredLength) {
    // Not a complete, collapsible line – no reward moves.
    return [];
  }

  const representative = line.positions[0] ?? { x: 0, y: 0 };
  const lineKey = line.positions.map((p) => positionToString(p)).join('|');
  const nextMoveNumber = computeNextMoveNumber(state);
  const moves: Move[] = [];

  // Exact-length line: a single collapse-all variant for hosts that prefer to
  // express this as a dedicated reward choice.
  if (line.length === requiredLength) {
    moves.push({
      id: `choose-line-option-${lineIndex}-${lineKey}-all`,
      type: 'choose_line_option',
      player,
      to: representative,
      formedLines: [line],
      collapsedMarkers: line.positions,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: nextMoveNumber,
    } as Move);

    return moves;
  }

  // Overlength line (> requiredLength).
  // Option 1: collapse the entire line.
  moves.push({
    id: `choose-line-option-${lineIndex}-${lineKey}-all`,
    type: 'choose_line_option',
    player,
    to: representative,
    formedLines: [line],
    collapsedMarkers: line.positions,
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: nextMoveNumber,
  } as Move);

  // Option 2: all legal minimum-collapse segments of length L along the line.
  const maxStart = line.length - requiredLength;
  for (let start = 0; start <= maxStart; start++) {
    const segment = line.positions.slice(start, start + requiredLength);

    moves.push({
      id: `choose-line-option-${lineIndex}-${lineKey}-min-${start}`,
      type: 'choose_line_option',
      player,
      to: representative,
      formedLines: [line],
      collapsedMarkers: segment,
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: nextMoveNumber,
    } as Move);
  }

  return moves;
}

/**
 * Result of applying a line-processing decision.
 */
export interface LineDecisionApplicationOutcome {
  /**
   * Next GameState after applying the chosen decision, including:
   *
   * - collapse of markers to territory where appropriate;
   * - updates to `board.collapsedSpaces`, `board.markers`, and
   *   `players[n].territorySpaces`;
   * - any rings returned to hand when stacks are removed from collapsed
   *   spaces; and
   * - updates to `board.formedLines` when processed or broken lines are
   *   removed.
   */
  nextState: GameState;

  /**
   * When true, this decision granted the acting player a mandatory
   * self-elimination reward that must be paid via a follow-up
   * `eliminate_rings_from_stack` move. Under current backend/sandbox
   * semantics this is the case for:
   *
   * - exact-length lines processed via `process_line`, and
   * - overlength lines when using the collapse-all reward option.
   *
   * The choice of *where* to eliminate from and how that elimination is
   * surfaced (explicit move vs automatic from hand) remains a host concern;
   * this flag exists purely to keep bookkeeping consistent across engines.
   */
  pendingLineRewardElimination: boolean;
}

/**
 * Apply a `process_line` move produced by
 * {@link enumerateProcessLineMoves} to the given `GameState`.
 *
 * Responsibilities:
 *
 * - Collapse the selected line's markers according to the implicit exact-
 *   length behaviour: collapse the entire line to territory and credit a
 *   mandatory self-elimination reward to the acting player.
 * - Remove any stacks and markers on the collapsed spaces and update per-
 *   player ring-in-hand counts when rings are returned from stacks.
 * - Update `board.collapsedSpaces` and `players[n].territorySpaces` for the
 *   acting player.
 * - Remove the processed line from `board.formedLines` and discard any other
 *   lines that are broken by the collapse, mirroring backend and sandbox
 *   semantics.
 *
 * For overlength lines, callers should prefer
 * {@link applyChooseLineRewardDecision}; this helper treats `process_line`
 * on an overlength line as a no-op to avoid surprising behaviour.
 */
export function applyProcessLineDecision(
  state: GameState,
  move: Move
): LineDecisionApplicationOutcome {
  if (move.type !== 'process_line') {
    throw new Error(
      `applyProcessLineDecision expected move.type === 'process_line', got '${move.type}'`
    );
  }

  const line = resolveLineForMove(state, move);
  if (!line) {
    return {
      nextState: state,
      pendingLineRewardElimination: false,
    };
  }

  const boardType = state.board.type as BoardType;
  const numPlayers = state.players.length;
  const requiredLength = getEffectiveLineLengthThreshold(boardType, numPlayers, state.rulesOptions);
  // Lines shorter than the effective threshold are not lines (RR-CANON-R120);
  // the orchestrator treats them as a no-op, and so does this helper now. It
  // used to collapse a 3-marker row in 2-player square8 to free territory.
  const minLineLength = requiredLength;

  // Python's GameEngine treats any detected line (>= base lineLength) as a
  // valid PROCESS_LINE target, even when it is shorter than the effective
  // reward threshold for the current player count (for example, 3-in-a-row on
  // 2p square8 where requiredLength === 4). Such "mini" lines collapse to
  // territory but do **not** grant a mandatory elimination reward.
  if (line.length < minLineLength) {
    // Not actually a complete line for this board; treat as no-op.
    return {
      nextState: state,
      pendingLineRewardElimination: false,
    };
  }

  // Overlength lines (longer than the effective threshold) require a
  // choose_line_option decision per RR-CANON-R122. Treating process_line
  // on an overlength line as a no-op avoids silently defaulting to either
  // option (collapse-all vs min-collapse).
  if (line.length > requiredLength) {
    return {
      nextState: state,
      pendingLineRewardElimination: false,
    };
  }

  const { nextState } = collapseLinePositions(state, line.positions, move.player);

  return {
    nextState,
    // Elimination reward is only granted when the collapsed line meets or
    // exceeds the effective threshold for this board/player-count combination.
    // Shorter (mini) lines still grant territory but no mandatory
    // self-elimination.
    pendingLineRewardElimination: line.length >= requiredLength,
  };
}

/**
 * Apply a `choose_line_option` move produced by
 * {@link enumerateChooseLineRewardMoves} to the given `GameState`.
 *
 * Responsibilities:
 *
 * - For collapse-all variants:
 *   - collapse the entire line to territory for the acting player;
 *   - return any rings on those spaces to their owners' hands; and
 *   - set `pendingLineRewardElimination: true` when the line is at least the
 *     minimum length required for collapse.
 * - For minimum-collapse variants:
 *   - collapse only the specified contiguous `collapsedMarkers` subset;
 *   - update territory and ring-in-hand counts accordingly; and
 *   - ensure `pendingLineRewardElimination: false` (no additional reward).
 *
 * As with {@link applyProcessLineDecision}, this helper is pure with respect
 * to its inputs and returns a new GameState instance.
 */
export function applyChooseLineRewardDecision(
  state: GameState,
  move: Move
): LineDecisionApplicationOutcome {
  if (move.type !== 'choose_line_option') {
    throw new Error(
      `applyChooseLineRewardDecision expected move.type === 'choose_line_option', got '${move.type}'`
    );
  }

  const line = resolveLineForMove(state, move);
  if (!line) {
    return {
      nextState: state,
      pendingLineRewardElimination: false,
    };
  }

  const boardType = state.board.type as BoardType;
  const requiredLength = getEffectiveLineLengthThreshold(
    boardType,
    state.players.length,
    state.rulesOptions
  );
  const length = line.length;

  if (length < requiredLength) {
    // Not a complete, collapsible line; treat as no-op.
    return {
      nextState: state,
      pendingLineRewardElimination: false,
    };
  }

  let positionsToCollapse: Position[] = line.positions;
  let pendingReward = false;

  if (length === requiredLength) {
    // Exact-length line: collapse all markers and treat this as granting a
    // mandatory self-elimination reward.
    positionsToCollapse = line.positions;
    pendingReward = true;
  } else {
    // Overlength line.
    const collapsed = move.collapsedMarkers;
    const isCollapseAll =
      !collapsed ||
      collapsed.length === length ||
      // Defensive: any subset that claims to collapse ≥ length markers is
      // treated as collapse-all.
      collapsed.length > length;

    if (isCollapseAll) {
      positionsToCollapse = line.positions;
      pendingReward = true;
    } else if (collapsed) {
      // Minimum-collapse option: collapse exactly the selected subset.
      positionsToCollapse = collapsed;
      pendingReward = false;
    }
  }

  const { nextState } = collapseLinePositions(state, positionsToCollapse, move.player);

  return {
    nextState,
    pendingLineRewardElimination: pendingReward,
  };
}
