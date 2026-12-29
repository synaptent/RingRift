/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Victory Explanation Module
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This module provides functions for building game end explanations from
 * victory results. It handles the mapping of victory conditions to
 * user-facing explanations including:
 *
 * - Ring elimination victories
 * - Territory control victories (including mini-region scenarios)
 * - Last player standing victories
 * - Structural stalemate and tiebreak scenarios
 *
 * The module is designed to be side-effect free and focuses purely on
 * constructing explanation data structures from game state and victory
 * results.
 *
 * @see docs/ux/UX_RULES_EXPLANATION_MODEL_SPEC.md
 */

import type { GameState, Position, BoardState } from '../types/game';
import { positionToString } from '../types/game';
import { squareOn, territoryAdjacencyOf } from './joinedEdges';
import type {
  GameEndExplanation,
  GameEndEngineView,
  GameEndOutcomeType,
  GameEndPlayerScoreBreakdown,
  GameEndRulesContextTag,
  GameEndTeachingLink,
  GameEndTiebreakStep,
  GameEndUxCopyKeys,
  GameEndVictoryReasonCode,
  GameEndWeirdStateContext,
  GameEndRulesWeirdStateReasonCode,
} from './gameEndExplanation';
import { buildGameEndExplanationFromEngineView } from './gameEndExplanation';
import {
  getWeirdStateReasonForType,
  getWeirdStateReasonForGameResult,
  getTeachingTopicForReason,
} from './weirdStateReasons';
import { checkScoreThreshold } from './aggregates/VictoryAggregate';
import { winningRingCount } from './multiplierScoring';
import { endedWithoutRealMove } from './realMoves';
import type { VictoryResult as AggregateVictoryResult } from './aggregates/VictoryAggregate';
import type { PlayerScore, VictoryState } from './orchestration/types';

// ═══════════════════════════════════════════════════════════════════════════
// Type Definitions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Result of detecting territory mini-regions for explanation purposes.
 */
export interface MiniRegionDetectionResult {
  /** Whether the victory qualifies as a mini-region scenario */
  isMiniRegionVictory: boolean;
  /** Number of disconnected territory regions controlled by the winner */
  regionCount: number;
  /** True if at least one region is considered "mini" (small isolated region) */
  hasMiniRegion: boolean;
}

// ═══════════════════════════════════════════════════════════════════════════
// Helper Functions
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Convert a player number to a player ID string.
 */
export function toPlayerId(playerNumber: number): string {
  return `P${playerNumber}`;
}

/**
 * Create a score breakdown record from player scores.
 */
export function createScoreBreakdown(
  scores: PlayerScore[]
): Record<string, GameEndPlayerScoreBreakdown> {
  const breakdown: Record<string, GameEndPlayerScoreBreakdown> = {};
  for (const score of scores) {
    const playerId = toPlayerId(score.player);
    breakdown[playerId] = {
      playerId,
      eliminatedRings: score.eliminatedRings,
      territorySpaces: score.territorySpaces,
      markers: score.markerCount,
    };
  }
  return breakdown;
}

/**
 * Derive a short summary key for the game end UX copy.
 */
export function deriveShortSummaryKey(
  outcomeType: GameEndOutcomeType,
  primaryConceptId?: string
): string {
  if (outcomeType === 'ring_elimination') {
    return 'game_end.ring_elimination.short';
  }
  if (outcomeType === 'territory_control') {
    if (primaryConceptId === 'territory_mini_regions') {
      return 'game_end.territory_mini_region.short';
    }
    return 'game_end.territory_control.short';
  }
  if (outcomeType === 'last_player_standing') {
    // Generic LPS key; FE-heavy variants use game_end.lps.with_anm_fe.* via deriveUxCopyKeys.
    return 'game_end.lps.short';
  }
  if (outcomeType === 'structural_stalemate') {
    return 'game_end.structural_stalemate.short';
  }
  return 'game_end.generic.short';
}

/**
 * Derive UX copy keys (short + detailed) for complex endings.
 *
 * The shortSummaryKey drives compact HUD banners; detailedSummaryKey is used by
 * VictoryModal / TeachingOverlay to select richer explanation copy. Keys are
 * aligned with docs/ux/UX_RULES_COPY_SPEC.md and
 * docs/ux/UX_RULES_EXPLANATION_MODEL_SPEC.md.
 */
export function deriveUxCopyKeys(
  outcomeType: GameEndOutcomeType,
  primaryConceptId: string | undefined,
  aggregateReason: AggregateVictoryResult['reason'],
  hadForcedEliminationSequence: boolean
): GameEndUxCopyKeys {
  // Territory mini-region endings (Q23-style cascades / mini-regions).
  if (outcomeType === 'territory_control' && primaryConceptId === 'territory_mini_regions') {
    return {
      shortSummaryKey: 'game_end.territory_mini_region.short',
      detailedSummaryKey: 'game_end.territory_mini_region.detailed',
    };
  }

  // Last-Player-Standing endings. Distinguish FE-heavy ANM/FE sequences from
  // generic LPS endings via the presence of forced_elimination moves.
  if (outcomeType === 'last_player_standing') {
    if (hadForcedEliminationSequence) {
      return {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      };
    }
    return {
      shortSummaryKey: 'game_end.lps.short',
      detailedSummaryKey: 'game_end.lps.detailed',
    };
  }

  // Structural stalemate and tiebreak ladder. When aggregateReason is
  // 'game_completed' we treat this as a plateau without a clear tiebreak
  // winner; otherwise the ladder selected a winner via territory / rings /
  // markers / last actor.
  if (outcomeType === 'structural_stalemate') {
    if (aggregateReason === 'game_completed') {
      return {
        shortSummaryKey: 'game_end.structural_stalemate.short',
        detailedSummaryKey: 'game_end.structural_stalemate.detailed',
      };
    }
    return {
      shortSummaryKey: 'game_end.structural_stalemate.short',
      detailedSummaryKey: 'game_end.structural_stalemate.tiebreak.detailed',
    };
  }

  // Default mapping for simpler endings (ring / territory / generic).
  return {
    shortSummaryKey: deriveShortSummaryKey(outcomeType, primaryConceptId),
  };
}

/**
 * Detect whether the completed game involved at least one explicit
 * forced_elimination move. This is a pure inspection helper used only for
 * explanation/UX enrichment; it does not affect rules semantics or victory
 * evaluation.
 *
 * NOTE: FSM is now canonical, so state.history is always populated.
 * The legacy moveHistory fallback has been removed.
 */
export function hasForcedEliminationMove(state: GameState): boolean {
  // FSM canonical: structured history is always available
  if (state.history && state.history.length > 0) {
    return state.history.some(
      (entry) => entry.action && entry.action.type === 'forced_elimination'
    );
  }
  return false;
}

// ═══════════════════════════════════════════════════════════════════════════
// Mini-Region Detection
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Detect if a territory victory involves mini-regions (Q23-style scenarios).
 *
 * A territory mini-region ending is detected when the winner's collapsed
 * territory includes at least one small (≤4 cells) area cut off from the rest.
 * Several large areas are an ordinary territory win. The board does not record
 * how a space was won, so a collapsed 4-space line also counts as small.
 *
 * This is a UX-level detection for explanation enrichment; it does not
 * affect game rules or victory semantics.
 *
 * @param board - The final board state
 * @param winnerPlayer - Player number of the winner (null/undefined when not known; the rules have no draws)
 * @returns Detection result with region information
 */
export function detectTerritoryMiniRegions(
  board: BoardState,
  winnerPlayer: number | null | undefined
): MiniRegionDetectionResult {
  if (winnerPlayer == null) {
    return { isMiniRegionVictory: false, regionCount: 0, hasMiniRegion: false };
  }

  // Find all collapsed spaces owned by the winner
  const winnerCollapsedPositions: Position[] = [];
  for (const [key, owner] of board.collapsedSpaces.entries()) {
    if (owner === winnerPlayer) {
      winnerCollapsedPositions.push(parsePositionKey(key, board.type));
    }
  }

  if (winnerCollapsedPositions.length === 0) {
    return { isMiniRegionVictory: false, regionCount: 0, hasMiniRegion: false };
  }

  // Group collapsed spaces into connected regions using flood-fill
  const regions = groupIntoConnectedRegions(winnerCollapsedPositions, board);

  const MINI_REGION_SIZE_THRESHOLD = 4;
  const hasMiniRegion = regions.some((region) => region.length <= MINI_REGION_SIZE_THRESHOLD);

  return {
    isMiniRegionVictory: hasMiniRegion,
    regionCount: regions.length,
    hasMiniRegion,
  };
}

/**
 * Parse a position key string back into a Position object.
 */
function parsePositionKey(key: string, boardType: string): Position {
  // Position keys are "x,y" for square boards or "x,y,z" for hex boards (hexagonal / hex8)
  const parts = key.split(',').map(Number);
  if ((boardType === 'hexagonal' || boardType === 'hex8') && parts.length >= 2) {
    const z = parts.length >= 3 && !Number.isNaN(parts[2]) ? parts[2] : -parts[0] - parts[1];
    return { x: parts[0], y: parts[1], z };
  }
  return { x: parts[0], y: parts[1] };
}

/**
 * Group positions into connected regions using flood-fill.
 *
 * @param positions - All positions to group
 * @param board - Board for adjacency calculation
 * @returns Array of connected region groups
 */
function groupIntoConnectedRegions(positions: Position[], board: BoardState): Position[][] {
  if (positions.length === 0) {
    return [];
  }

  const positionSet = new Set(positions.map((p) => positionToString(p)));
  const visited = new Set<string>();
  const regions: Position[][] = [];

  for (const pos of positions) {
    const key = positionToString(pos);
    if (visited.has(key)) {
      continue;
    }

    // Flood-fill to find all connected positions
    const region: Position[] = [];
    const queue: Position[] = [pos];
    visited.add(key);

    while (queue.length > 0) {
      const current = queue.shift();
      if (!current) break; // Type guard, should never happen due to loop condition
      region.push(current);

      // Get territory-adjacent neighbors
      const neighbors = getTerritoryNeighborsForMiniRegion(current, board);
      for (const neighbor of neighbors) {
        const neighborKey = positionToString(neighbor);
        if (!visited.has(neighborKey) && positionSet.has(neighborKey)) {
          visited.add(neighborKey);
          queue.push(neighbor);
        }
      }
    }

    if (region.length > 0) {
      regions.push(region);
    }
  }

  return regions;
}

/**
 * Get territory-adjacent neighbors for mini-region detection.
 *
 * Uses the board's configured territory adjacency type.
 */
function getTerritoryNeighborsForMiniRegion(pos: Position, board: BoardState): Position[] {
  const adjacencyType = territoryAdjacencyOf(board);
  const neighbors: Position[] = [];
  const { x, y, z } = pos;

  if (adjacencyType === 'hexagonal') {
    const directions = [
      { x: 1, y: 0, z: -1 },
      { x: 1, y: -1, z: 0 },
      { x: 0, y: -1, z: 1 },
      { x: -1, y: 0, z: 1 },
      { x: -1, y: 1, z: 0 },
      { x: 0, y: 1, z: -1 },
    ];
    const baseZ = z ?? -x - y;
    for (const dir of directions) {
      neighbors.push({
        x: x + dir.x,
        y: y + dir.y,
        z: baseZ + dir.z,
      });
    }
  } else if (adjacencyType === 'von_neumann') {
    const directions = [
      { x: 0, y: 1 },
      { x: 1, y: 0 },
      { x: 0, y: -1 },
      { x: -1, y: 0 },
    ];
    for (const dir of directions) {
      neighbors.push(squareOn(board, { x: x + dir.x, y: y + dir.y }));
    }
  } else {
    // Moore adjacency (8-directional)
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        if (dx === 0 && dy === 0) continue;
        neighbors.push(squareOn(board, { x: x + dx, y: y + dy }));
      }
    }
  }

  return neighbors;
}

// ═══════════════════════════════════════════════════════════════════════════
// Structural Stalemate Helpers
// ═══════════════════════════════════════════════════════════════════════════

/** Weird-state, teaching and telemetry details shared by every stalemate ending. */
function describeStalemate(hadForcedEliminationSequence: boolean): {
  weirdStateContext: GameEndWeirdStateContext;
  teaching: GameEndTeachingLink;
  telemetryTags: GameEndRulesContextTag[];
} {
  const info = getWeirdStateReasonForType('structural-stalemate');
  const infos = [info];
  if (hadForcedEliminationSequence) {
    infos.push(
      getWeirdStateReasonForType('active-no-moves-movement'),
      getWeirdStateReasonForType('forced-elimination')
    );
  }
  const rulesContextTags = Array.from(new Set(infos.map((i) => i.rulesContext)));
  const teachingTopicIds = Array.from(
    new Set(infos.map((i) => getTeachingTopicForReason(i.reasonCode)))
  );
  return {
    weirdStateContext: {
      reasonCodes: infos.map((i) => i.reasonCode),
      primaryReasonCode: info.reasonCode,
      rulesContextTags,
      teachingTopicIds,
    },
    teaching: { teachingTopics: teachingTopicIds },
    telemetryTags: rulesContextTags,
  };
}

/**
 * The step that decided a stalemate still level on territory and eliminated
 * rings (RR-CANON-R173): most markers among the tied players, or else the tied
 * player who most recently completed a turn action.
 */
function lateTiebreakStep(
  winnerPlayerId: string,
  scores: PlayerScore[],
  handCountsAsEliminated: boolean
): GameEndTiebreakStep {
  const ringScore = (s: PlayerScore) =>
    s.eliminatedRings + (handCountsAsEliminated ? s.ringsInHand : 0);
  const winner = scores.find((s) => toPlayerId(s.player) === winnerPlayerId);
  const wonOnMarkers =
    winner !== undefined &&
    scores.every(
      (s) =>
        s === winner ||
        s.territorySpaces !== winner.territorySpaces ||
        ringScore(s) !== ringScore(winner) ||
        s.markerCount < winner.markerCount
    );
  return {
    kind: wonOnMarkers ? 'markers' : 'last_real_action',
    winnerPlayerId,
    valuesByPlayer: Object.fromEntries(
      scores.map((s) => {
        const playerId = toPlayerId(s.player);
        return [playerId, wonOnMarkers ? s.markerCount : Number(playerId === winnerPlayerId)];
      })
    ),
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Main Victory Explanation Builder
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Build a minimal GameEndExplanation from the current GameState and VictoryState.
 *
 * This keeps the explanation logic close to the canonical victory evaluation
 * while remaining side-effect free.
 */
export function buildGameEndExplanationForVictory(
  state: GameState,
  victoryState: VictoryState,
  aggregate: AggregateVictoryResult,
  scores: PlayerScore[]
): GameEndExplanation | undefined {
  const players = state.players;
  if (!players || players.length === 0) {
    return undefined;
  }

  const winnerNumber = victoryState.winner;
  const winnerPlayerId = typeof winnerNumber === 'number' ? toPlayerId(winnerNumber) : null;

  let outcomeType: GameEndOutcomeType | undefined;
  let victoryReasonCode: GameEndVictoryReasonCode | undefined;
  let primaryConceptId: string | undefined;
  let tiebreakSteps: GameEndTiebreakStep[] | undefined;
  let weirdStateContext: GameEndWeirdStateContext | undefined;
  let telemetryTags: GameEndRulesContextTag[] | undefined;
  let teaching: GameEndTeachingLink | undefined;

  const primaryRingWinner = players.find((p) => p.eliminatedRings >= winningRingCount(state));
  // The ladder of RR-CANON-R173 decides on a bare board, and after a full round
  // without a real move (R174), when stacks may be left.
  const noStacksLeft = state.board.stacks.size === 0 || endedWithoutRealMove(state);

  const aggReason = aggregate.reason;
  if (!aggReason) {
    return undefined;
  }

  const hadForcedEliminationSequence = hasForcedEliminationMove(state);

  if (aggReason === 'ring_elimination') {
    if (primaryRingWinner && !noStacksLeft) {
      // Standard ring-majority threshold victory.
      outcomeType = 'ring_elimination';
      victoryReasonCode = 'victory_ring_majority';
    } else if (noStacksLeft && !primaryRingWinner) {
      // Bare-board stalemate ladder resolved via eliminated-rings tiebreak.
      outcomeType = 'structural_stalemate';
      victoryReasonCode = 'victory_structural_stalemate_tiebreak';
      primaryConceptId = 'structural_stalemate';

      const treatHandAsEliminated = !!aggregate.handCountsAsEliminated;
      const valuesByPlayer: Record<string, number> = {};
      for (const p of players) {
        const pid = toPlayerId(p.playerNumber);
        const eliminationScore = p.eliminatedRings + (treatHandAsEliminated ? p.ringsInHand : 0);
        valuesByPlayer[pid] = eliminationScore;
      }
      tiebreakSteps = [
        {
          kind: 'eliminated_rings',
          winnerPlayerId,
          valuesByPlayer,
        },
      ];

      ({ weirdStateContext, teaching, telemetryTags } = describeStalemate(
        hadForcedEliminationSequence
      ));
    } else {
      // Fallback: treat as standard ring-elimination.
      outcomeType = 'ring_elimination';
      victoryReasonCode = 'victory_ring_majority';
    }
  } else if (aggReason === 'territory_control') {
    // A bare board may be a normal R171 win or the R173 tiebreak.
    // R062 uses player count and strict dominance over all opponents.
    if (!noStacksLeft) {
      outcomeType = 'territory_control';
      victoryReasonCode = 'victory_territory_majority';

      // Detect if this is a mini-region territory victory (Q23-style scenario)
      const miniRegionInfo = detectTerritoryMiniRegions(state.board, winnerNumber);
      if (miniRegionInfo.isMiniRegionVictory) {
        // No weird-state reason code: ANM_TERRITORY_NO_ACTIONS means the player
        // had nothing to claim, which is never how a territory win ends.
        primaryConceptId = 'territory_mini_regions';
        telemetryTags = ['territory_mini_region'];
        teaching = {
          teachingTopics: ['teaching.territory'],
        };
      }
    } else if (checkScoreThreshold(state)?.reason !== 'territory_control') {
      // Bare-board structural stalemate resolved via territory tiebreak.
      outcomeType = 'structural_stalemate';
      victoryReasonCode = 'victory_structural_stalemate_tiebreak';
      primaryConceptId = 'structural_stalemate';

      const valuesByPlayer: Record<string, number> = {};
      for (const score of scores) {
        valuesByPlayer[toPlayerId(score.player)] = score.territorySpaces;
      }
      tiebreakSteps = [
        {
          kind: 'territory_spaces',
          winnerPlayerId,
          valuesByPlayer,
        },
      ];

      ({ weirdStateContext, teaching, telemetryTags } = describeStalemate(
        hadForcedEliminationSequence
      ));
    } else {
      outcomeType = 'territory_control';
      victoryReasonCode = 'victory_territory_majority';
    }
  } else if (
    aggReason === 'last_player_standing' &&
    noStacksLeft &&
    aggregate.handCountsAsEliminated !== undefined
  ) {
    // The stalemate ladder reports its last two steps (markers, then the last
    // turn action, R173) with the reason 'last_player_standing'. They are not
    // Last Player Standing (R172): the immediate win for the only player
    // with rings left (explicit-v2) needs a stack on the board, and the
    // three-round result carries no handCountsAsEliminated.
    outcomeType = 'structural_stalemate';
    victoryReasonCode = 'victory_structural_stalemate_tiebreak';
    primaryConceptId = 'structural_stalemate';
    if (winnerPlayerId !== null) {
      tiebreakSteps = [
        lateTiebreakStep(winnerPlayerId, scores, !!aggregate.handCountsAsEliminated),
      ];
    }
    ({ weirdStateContext, teaching, telemetryTags } = describeStalemate(
      hadForcedEliminationSequence
    ));
  } else if (aggReason === 'last_player_standing') {
    outcomeType = 'last_player_standing';
    victoryReasonCode = 'victory_last_player_standing';
    primaryConceptId = 'lps_real_actions';

    const reasonCodes: GameEndRulesWeirdStateReasonCode[] = [];
    const rulesContextTags: GameEndRulesContextTag[] = [];
    const teachingTopicIds: string[] = [];

    // Base LPS reason: exclusive real actions over full rounds.
    const lpsWeird = getWeirdStateReasonForGameResult({
      winner: aggregate.winner,
      reason: 'last_player_standing',
      finalScore: {
        ringsEliminated: {},
        territorySpaces: {},
        ringsRemaining: {},
      },
    } as import('../types/game').GameResult);

    if (lpsWeird) {
      reasonCodes.push(lpsWeird.reasonCode);
      rulesContextTags.push(lpsWeird.rulesContext);
      teachingTopicIds.push(getTeachingTopicForReason(lpsWeird.reasonCode));
    }

    // Enrich LPS endings that involved ANM/FE sequences with additional
    // weird-state reason codes so VictoryModal / TeachingOverlay can
    // explain both the exclusive-real-actions condition and the role of
    // forced elimination.
    if (hadForcedEliminationSequence) {
      const anmInfo = getWeirdStateReasonForType('active-no-moves-movement');
      const feInfo = getWeirdStateReasonForType('forced-elimination');

      reasonCodes.push(anmInfo.reasonCode, feInfo.reasonCode);
      rulesContextTags.push(anmInfo.rulesContext, feInfo.rulesContext);
      teachingTopicIds.push(
        getTeachingTopicForReason(anmInfo.reasonCode),
        getTeachingTopicForReason(feInfo.reasonCode)
      );
    }

    if (reasonCodes.length > 0 || rulesContextTags.length > 0 || teachingTopicIds.length > 0) {
      const dedupReasonCodes = Array.from(new Set(reasonCodes));
      const dedupRulesContexts = Array.from(new Set(rulesContextTags));
      const dedupTeaching = Array.from(new Set(teachingTopicIds));

      // Choose a canonical primary reason code. Prefer the explicit LPS reason
      // (exclusive real actions) when available, otherwise fall back to the
      // first deduplicated reason code. This avoids assigning `undefined`
      // under exactOptionalPropertyTypes while still reflecting the most
      // important concept.
      const primaryReasonCode = (lpsWeird && lpsWeird.reasonCode) || dedupReasonCodes[0];

      if (primaryReasonCode) {
        weirdStateContext = {
          reasonCodes: dedupReasonCodes,
          primaryReasonCode,
          rulesContextTags: dedupRulesContexts,
          teachingTopicIds: dedupTeaching,
        };
        telemetryTags = dedupRulesContexts;
      }
    }
  } else if (aggReason === 'game_completed') {
    // Fallback structural stalemate with no clear winner.
    outcomeType = 'structural_stalemate';
    victoryReasonCode = 'victory_structural_stalemate_tiebreak';
    primaryConceptId = 'structural_stalemate';

    ({ weirdStateContext, teaching, telemetryTags } = describeStalemate(
      hadForcedEliminationSequence
    ));
  } else {
    return undefined;
  }

  if (!outcomeType || !victoryReasonCode) {
    return undefined;
  }

  const scoreBreakdown = createScoreBreakdown(scores);

  const view: GameEndEngineView = {
    gameId: state.id,
    boardType: state.boardType,
    numPlayers: players.length,
    winnerPlayerId,
    outcomeType,
    victoryReasonCode,
  };

  if (Object.keys(scoreBreakdown).length > 0) {
    view.scoreBreakdown = scoreBreakdown;
  }
  if (tiebreakSteps && tiebreakSteps.length > 0) {
    view.tiebreakSteps = tiebreakSteps;
  }
  if (primaryConceptId) {
    view.primaryConceptId = primaryConceptId;
  }
  if (weirdStateContext) {
    view.weirdStateContext = weirdStateContext;
  }

  const uxCopy: GameEndUxCopyKeys = deriveUxCopyKeys(
    outcomeType,
    primaryConceptId,
    aggReason,
    hadForcedEliminationSequence
  );

  const extra: {
    teaching?: GameEndTeachingLink;
    telemetryTags?: GameEndRulesContextTag[];
    uxCopy: GameEndUxCopyKeys;
  } = { uxCopy };

  if (telemetryTags && telemetryTags.length > 0) {
    extra.telemetryTags = telemetryTags;
  }
  if (teaching) {
    extra.teaching = teaching;
  }

  const explanation = buildGameEndExplanationFromEngineView(view, extra);

  return explanation;
}
