/**
 * ═══════════════════════════════════════════════════════════════════════════
 * Game View Model Adapters
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * This module provides view model types and adapter functions that transform
 * shared engine types (GameState, BoardState, etc.) into presentation-ready
 * data structures.
 *
 * Goals:
 * - Decouple UI components from direct GameState knowledge
 * - Make components easier to test in isolation
 * - Allow UI iteration without touching core game state
 * - Provide clear input contracts for each component
 *
 * Pattern:
 * - Define view model interfaces (what the UI needs)
 * - Create transformer functions that extract from GameState
 * - Components receive view models as props, not raw domain types
 */

import type {
  GameState,
  GamePhase,
  GameResult,
  Player,
  Position,
  BoardState,
  RingStack,
  GameHistoryEntry,
  Move,
  BoardType,
  PlayerChoice,
  PlayerChoiceType,
  RegionOrderChoice,
} from '../../shared/types/game';
import { BOARD_CONFIGS, positionToString, positionsEqual } from '../../shared/types/game';
import {
  computeRingEliminationVictoryThreshold,
  computeTerritoryVictoryMinimum,
} from '../../shared/engine/core';
import { hasAnyRecoveryMove } from '../../shared/engine/aggregates/RecoveryAggregate';
import {
  formatPosition as sharedFormatPosition,
  type MoveNotationOptions,
} from '../../shared/engine/notation';
import type { ConnectionStatus } from '../domain/GameAPI';
import { PLAYER_THEMES, type ColorVisionMode } from '../utils/playerTheme';
import { getChoiceViewModel, getChoiceViewModelForType } from './choiceViewModels';
import type { ChoiceKind } from './choiceViewModels';
import { getWeirdStateBanner, type WeirdStateBanner } from '../utils/gameStateWeirdness';
import { rankingForResult } from '../../shared/engine/finalRanking';
import type { FinalRanking } from '../../shared/engine/rankPlayers';
import type { GameEndExplanation } from '../..//shared/engine/gameEndExplanation';

// ═══════════════════════════════════════════════════════════════════════════
// HUD View Model
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Phase information for display in the HUD
 */
export interface PhaseViewModel {
  /** Internal phase key for styling/logic */
  phaseKey: GamePhase;
  /** User-friendly label */
  label: string;
  /** Brief description of current phase actions */
  description: string;
  /** Tailwind color class for phase indicator */
  colorClass: string;
  /** Emoji icon for the phase */
  icon: string;
  /**
   * Short, action-oriented hint for the active player.
   * E.g., "Click an empty cell to place" or "Select your stack, then destination".
   */
  actionHint: string;
  /**
   * Spectator-oriented description of what's happening.
   * E.g., "Watching ring placement" or "Player is selecting a move".
   */
  spectatorHint: string;
}

/**
 * Player ring statistics for display
 */
export interface PlayerRingStatsViewModel {
  inHand: number;
  onBoard: number;
  eliminated: number;
  total: number;
}

/**
 * AI configuration display information
 */
export interface AIInfoViewModel {
  isAI: boolean;
  difficulty?: number;
  difficultyLabel?: string;
  difficultyColor?: string;
  difficultyBgColor?: string;
  aiTypeLabel?: string;
}

/**
 * Per-player display information
 */
export interface PlayerViewModel {
  id: string;
  playerNumber: number;
  username: string;
  isCurrentPlayer: boolean;
  isUserPlayer: boolean;
  colorClass: string;
  ringStats: PlayerRingStatsViewModel;
  territorySpaces: number;
  timeRemaining?: number;
  clockRunning?: boolean;
  aiInfo: AIInfoViewModel;
}

/**
 * UX-facing banner metadata for weird rules states (ANM / forced
 * elimination / structural stalemate). Derived from getWeirdStateBanner(...)
 * and used purely for HUD copy.
 */
export interface HUDWeirdStateViewModel {
  type: WeirdStateBanner['type'];
  title: string;
  body: string;
  /** Visual tone hint for the banner styling. */
  tone: 'info' | 'warning' | 'critical';
}

/**
 * FSM decision surface view model for teaching overlays.
 * Provides contextual information about the current decision state
 * for FSM-aware teaching content.
 */
export interface FSMDecisionSurfaceViewModel {
  /** Whether a decision is currently active */
  isActive: boolean;
  /** Type of decision (e.g., 'chain_capture', 'line_order_required') */
  decisionType?:
    | 'chain_capture'
    | 'line_order_required'
    | 'region_order_required'
    | 'forced_elimination'
    | string
    | undefined;
  /** Summary of the current situation */
  summary?: string | undefined;
  /** Action hint for what the player should do */
  actionHint?: string | undefined;
  /** Number of pending lines to process */
  pendingLineCount?: number | undefined;
  /** Number of pending territory regions */
  pendingRegionCount?: number | undefined;
  /** Number of chain capture continuations available */
  chainContinuationCount?: number | undefined;
  /** Number of forced eliminations required */
  forcedEliminationCount?: number | undefined;
}

/**
 * Complete HUD view model
 */
export interface HUDDecisionPhaseViewModel {
  /** Whether a decision is currently active for any player. */
  isActive: boolean;
  /** Acting player number and display name. */
  actingPlayerNumber: number;
  actingPlayerName: string;
  /** True when the local user is the acting player. */
  isLocalActor: boolean;
  /**
   * Primary status line for the HUD, e.g. "Your decision: Choose Line Reward" or
   * "Waiting for Alice to choose a line reward option".
   */
  label: string;
  /** Optional longer description derived from the underlying ChoiceViewModel. */
  description?: string | undefined;
  /** Short label suitable for compact chips/badges. */
  shortLabel: string;
  /**
   * Remaining time in milliseconds according to the client-side clock, or null
   * when no explicit timeout exists or countdown UI should be suppressed.
   */
  timeRemainingMs: number | null;
  /** Whether the countdown should be rendered in the HUD. */
  showCountdown: boolean;
  /** Optional soft warning threshold for low-time styling. */
  warningThresholdMs?: number | undefined;
  /**
   * True when the underlying decision countdown has been shortened/capped by
   * authoritative server timeout metadata. Used purely for UI emphasis.
   */
  isServerCapped?: boolean | undefined;
  /** Spectator-oriented status text derived from ChoiceViewModel.copy.spectatorLabel. */
  spectatorLabel: string;
  /**
   * Optional compact status chip used by HUDs to surface high-attention prompts
   * for specific decision types (e.g., ring elimination).
   */
  statusChip?:
    | {
        text: string;
        /** Visual tone hint for the chip styling. */
        tone: 'info' | 'attention';
      }
    | undefined;
  /**
   * Optional flag indicating that a skip action is available in this decision
   * phase (for example, skip_territory_processing when disconnected regions
   * exist). Used by HUDs to render an explicit "Skip" control instead of
   * relying solely on board highlights.
   */
  canSkip?: boolean | undefined;
}
export interface HUDViewModel {
  phase: PhaseViewModel;
  players: PlayerViewModel[];
  turnNumber: number;
  moveNumber: number;
  /** Optional short summary when the pie rule has been used recently. */
  pieRuleSummary?: string | undefined;
  instruction?: string | undefined;
  connectionStatus: ConnectionStatus;
  isConnectionStale: boolean;
  isSpectator: boolean;
  spectatorCount: number;
  /**
   * Sub-phase details (e.g., "Processing 3 lines")
   */
  subPhaseDetail?: string | undefined;
  /**
   * When present, describes the currently-active decision phase (line reward,
   * territory region order, ring elimination, capture direction, etc.). This is
   * derived from PlayerChoice + choiceViewModels and is intended to be the
   * single source of truth for HUD decision copy.
   */
  decisionPhase?: HUDDecisionPhaseViewModel | undefined;
  /**
   * Optional high-level banner describing unusual rules states such as
   * active-no-moves or forced elimination. When present, GameHUD renders
   * a prominent explanation panel above the phase indicator.
   */
  weirdState?: HUDWeirdStateViewModel | undefined;
  /**
   * Last-Player-Standing tracking state for UI display (RR-CANON-R172).
   * Passed through from the host / engine snapshot.
   */
  lpsTracking?: GameState['lpsTracking'] | undefined;
  /**
   * Number of consecutive exclusive rounds required for LPS victory.
   * Defaults to 3 (LPS_DEFAULT_REQUIRED_ROUNDS). Read from game state
   * so HUD components don't hardcode the threshold.
   */
  lpsRoundsRequired?: number | undefined;
  /**
   * Victory progress tracking for ring elimination and territory control.
   * Per RR-CANON-R061: Ring elimination victory threshold calculation.
   * Per RR-CANON-R062-v2: Territory victory requires minimum + majority.
   * Used to surface progress indicators in GameHUD and MobileGameHUD.
   */
  victoryProgress?:
    | {
        ringElimination: {
          leader?: { playerNumber: number; percentage: number; eliminated: number };
          threshold: number;
        };
        territory: {
          leader?: { playerNumber: number; percentage: number; spaces: number };
          threshold: number;
        };
      }
    | undefined;
}

// ═══════════════════════════════════════════════════════════════════════════
// Event Log View Model
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Single event log entry for display
 */
export interface EventLogItemViewModel {
  /** Unique key for React list rendering */
  key: string;
  /** Display text for the entry */
  text: string;
  /** Entry type for styling */
  type: 'move' | 'system' | 'victory';
  /** Move number if applicable */
  moveNumber?: number;
}

/**
 * Complete event log view model
 */
export interface EventLogViewModel {
  entries: EventLogItemViewModel[];
  victoryMessage?: string | undefined;
  hasContent: boolean;
}

// ═══════════════════════════════════════════════════════════════════════════
// Board View Model
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Single ring in a stack for display
 */
export interface RingViewModel {
  playerNumber: number;
  colorClass: string;
  borderClass: string;
  isTop: boolean;
  isInCap: boolean;
}

/**
 * Stack display model
 */
export interface StackViewModel {
  position: Position;
  positionKey: string;
  rings: RingViewModel[];
  stackHeight: number;
  capHeight: number;
  controllingPlayer: number;
}

/**
 * Marker display model
 */
export interface MarkerViewModel {
  position: Position;
  positionKey: string;
  playerNumber: number;
  colorClass: string;
}

/**
 * Decision-phase highlight semantics for the board. This is intentionally
 * lightweight and board-centric: it describes which cells should be
 * emphasised while a PlayerChoice is pending, without embedding any
 * transport- or engine-specific types.
 */
export type DecisionHighlightIntensity = 'primary' | 'secondary';

export interface DecisionHighlight {
  /** Position key as produced by positionToString. */
  positionKey: string;
  /** Visual intensity category for UI styling. */
  intensity: DecisionHighlightIntensity;
  /**
   * Optional grouping identifier used by some decision kinds (e.g., territory
   * region order) to associate multiple highlighted cells with the same
   * semantic region. UI layers may ignore this when they do not need
   * per-region styling.
   */
  groupId?: string;
}

export interface BoardDecisionHighlightsViewModel {
  /** High-level semantic grouping of the underlying choice. */
  choiceKind: ChoiceKind;
  /** Flat collection of highlighted board cells. */
  highlights: DecisionHighlight[];
  /**
   * Optional territory-region metadata used by the board to apply
   * per-region styling. Only populated for territory_region_order
   * decisions and kept intentionally lightweight so view logic
   * remains UI-framework agnostic.
   */
  territoryRegions?: {
    /** Stable region identifiers in the order presented to the player. */
    regionIdsInDisplayOrder: string[];
  };
}

/**
 * Collapsed space (territory) display model
 */
export interface CollapsedSpaceViewModel {
  position: Position;
  positionKey: string;
  ownerPlayerNumber: number;
  territoryColorClass: string;
  borderClass: string;
}

/**
 * Cell display state
 */
export interface CellViewModel {
  position: Position;
  positionKey: string;
  stack?: StackViewModel | undefined;
  marker?: MarkerViewModel | undefined;
  collapsedSpace?: CollapsedSpaceViewModel | undefined;
  isSelected: boolean;
  isValidTarget: boolean;
  isDarkSquare: boolean;
}

/**
 * Complete board view model
 */
export interface BoardViewModel {
  boardType: BoardType;
  size: number;
  cells: CellViewModel[];
  /**
   * For square boards: cells organized by row for grid rendering
   */
  rows?: CellViewModel[][] | undefined;
  /**
   * Optional decision-phase highlights derived from a pending PlayerChoice.
   * When present, BoardView may render lightweight overlays to guide the
   * acting player, non-acting players, and spectators toward the relevant
   * geometry (lines, regions, stacks, capture directions, etc.).
   */
  decisionHighlights?: BoardDecisionHighlightsViewModel | undefined;
}

// ═══════════════════════════════════════════════════════════════════════════
// Victory Modal View Model
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Player final stats for victory display
 */
export interface PlayerFinalStatsViewModel {
  player: PlayerViewModel;
  ringsOnBoard: number;
  ringsEliminated: number;
  territorySpaces: number;
  totalMoves: number;
  isWinner: boolean;
  /** Final place in a 3 or 4 player game that was played out, 1 = winner. */
  place?: number;
  /** Why the place is shared, or that the player did not play to the end. */
  placeNote?: 'tied' | 'order not recorded' | 'left the game';
}

/**
 * Victory modal view model
 */
export interface VictoryViewModel {
  /** Available on host-built models. Keep older standalone display models usable. */
  ending?: {
    result: Pick<GameResult, 'reason' | 'finalScore'>;
    ringThreshold: number | undefined;
    territoryMinimum: number | undefined;
    lpsRoundsRequired: number;
  };
  isVisible: boolean;
  title: string;
  description: string;
  titleColorClass: string;
  winner?: PlayerViewModel | undefined;
  finalStats: PlayerFinalStatsViewModel[];
  gameSummary: {
    boardType: BoardType;
    totalTurns: number;
    playerCount: number;
    isRated: boolean;
  };
  userWon: boolean;
  userLost: boolean;
  isDraw: boolean;
}

// ═══════════════════════════════════════════════════════════════════════════
// Color Constants
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Player color palette for consistent theming
 */
export const PLAYER_COLORS = {
  1: {
    ring: 'bg-emerald-400',
    ringBorder: 'border-emerald-200',
    marker: 'border-emerald-400',
    territory: 'bg-emerald-700/85',
    card: 'bg-emerald-500',
    hex: '#10b981',
  },
  2: {
    ring: 'bg-sky-600',
    ringBorder: 'border-sky-300',
    marker: 'border-sky-500',
    territory: 'bg-sky-700/85',
    card: 'bg-sky-500',
    hex: '#3b82f6',
  },
  3: {
    ring: 'bg-amber-400',
    ringBorder: 'border-amber-200',
    marker: 'border-amber-400',
    territory: 'bg-amber-600/85',
    card: 'bg-amber-500',
    hex: '#f59e0b',
  },
  4: {
    ring: 'bg-fuchsia-400',
    ringBorder: 'border-fuchsia-200',
    marker: 'border-fuchsia-400',
    territory: 'bg-fuchsia-700/85',
    card: 'bg-fuchsia-500',
    hex: '#d946ef',
  },
} as const;

const DEFAULT_PLAYER_COLORS = {
  ring: 'bg-slate-300',
  ringBorder: 'border-slate-100',
  marker: 'border-slate-300',
  territory: 'bg-slate-800/70',
  card: 'bg-slate-500',
  hex: '#64748b',
};

export function getPlayerColors(
  playerNumber?: number,
  colorVisionMode?: ColorVisionMode
): (typeof PLAYER_COLORS)[1] | typeof DEFAULT_PLAYER_COLORS {
  if (!playerNumber) return DEFAULT_PLAYER_COLORS;

  // Use color-blind-friendly palette if specified
  if (colorVisionMode && colorVisionMode !== 'normal') {
    const theme = PLAYER_THEMES[colorVisionMode]?.[playerNumber as 1 | 2 | 3 | 4];
    if (theme) {
      return {
        ring: theme.ring,
        ringBorder: theme.ringBorder,
        marker: theme.marker,
        territory: theme.territory,
        card: theme.card,
        hex: theme.hex,
      };
    }
  }

  return PLAYER_COLORS[playerNumber as keyof typeof PLAYER_COLORS] || DEFAULT_PLAYER_COLORS;
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase Helpers
// ═══════════════════════════════════════════════════════════════════════════

export const PHASE_INFO: Record<GamePhase, Omit<PhaseViewModel, 'phaseKey'>> = {
  ring_placement: {
    label: 'Place Rings',
    description: 'Add rings to the board to build or take over stacks',
    colorClass: 'bg-blue-500',
    icon: '🎯',
    actionHint: 'Click an empty space to place, or click a stack to take it over',
    spectatorHint: 'Player is placing rings',
  },
  movement: {
    label: 'Move',
    description:
      'Slide a stack along a straight line — it must travel at least as far as its height',
    colorClass: 'bg-green-500',
    icon: '⚡',
    actionHint: 'Select your stack, then click where to move it',
    spectatorHint: 'Player is choosing a move',
  },
  capture: {
    label: 'Capture',
    description: 'Jump over an opponent stack to steal their top ring',
    colorClass: 'bg-orange-500',
    icon: '⚔️',
    actionHint: 'Click a landing space beyond an opponent stack to capture it',
    spectatorHint: 'Player is capturing',
  },
  chain_capture: {
    label: 'Keep Capturing!',
    description: 'Your stack can keep jumping — chain captures are mandatory while possible',
    colorClass: 'bg-orange-500',
    icon: '🔗',
    actionHint: 'Click the next target to continue your capture chain',
    spectatorHint: 'Player is continuing a capture chain',
  },
  line_processing: {
    label: 'Line Formed!',
    description: 'Your markers formed a scoring line — collapse it into permanent territory',
    colorClass: 'bg-purple-500',
    icon: '📏',
    actionHint: 'Choose which line to score and your reward',
    spectatorHint: 'Player is scoring a line',
  },
  territory_processing: {
    label: 'Territory Captured!',
    description: 'A region has been cut off — claim it as your territory',
    colorClass: 'bg-pink-500',
    icon: '🏰',
    actionHint: 'Choose which region to claim first',
    spectatorHint: 'Player is claiming territory',
  },
  forced_elimination: {
    label: 'Blocked!',
    description: 'No moves available — you must remove the entire cap of one of your stacks',
    colorClass: 'bg-red-600',
    icon: '💥',
    actionHint: 'Choose which stack to sacrifice from',
    spectatorHint: 'Player must sacrifice a stack — no moves available',
  },
  game_over: {
    label: 'Game Over',
    description: 'The game has ended',
    colorClass: 'bg-slate-600',
    icon: '🏁',
    actionHint: '',
    spectatorHint: 'Game finished',
  },
};

function toPhaseViewModel(phase: GamePhase): PhaseViewModel {
  const info = PHASE_INFO[phase] || {
    label: 'Unknown Phase',
    description: '',
    colorClass: 'bg-gray-400',
    icon: '❓',
    actionHint: 'Make your move',
    spectatorHint: 'Waiting for player action',
  };
  return { phaseKey: phase, ...info };
}

// ═══════════════════════════════════════════════════════════════════════════
// AI Helpers
// ═══════════════════════════════════════════════════════════════════════════

function getAIDifficultyInfo(difficulty: number): {
  label: string;
  color: string;
  bgColor: string;
} {
  // Aligned with canonical ladder from difficultyUx.ts:
  // 1 → Random, 2 → Guided AI, 3–4 → Tactical AI, 5–6 → Neural AI,
  // 7–8 → Search AI, 9–10 → Neural Search AI.
  if (difficulty === 1) {
    return { label: 'Beginner', color: 'text-green-300', bgColor: 'bg-green-900/40' };
  }
  if (difficulty === 2) {
    return { label: 'Easy', color: 'text-emerald-300', bgColor: 'bg-emerald-900/40' };
  }
  if (difficulty >= 3 && difficulty <= 4) {
    return { label: 'Challenging', color: 'text-blue-300', bgColor: 'bg-blue-900/40' };
  }
  if (difficulty >= 5 && difficulty <= 6) {
    return { label: 'Strong', color: 'text-yellow-300', bgColor: 'bg-yellow-900/40' };
  }
  if (difficulty === 7 || difficulty === 8) {
    return { label: 'Expert', color: 'text-purple-300', bgColor: 'bg-purple-900/40' };
  }
  if (difficulty === 9) {
    return { label: 'Elite', color: 'text-red-300', bgColor: 'bg-red-900/40' };
  }
  return { label: 'Max Challenge', color: 'text-red-400', bgColor: 'bg-red-900/50' };
}

function getAITypeLabel(aiType?: string): string {
  switch (aiType) {
    case 'local':
      return 'Weaker local AI';
    case 'random':
      return 'Random AI';
    case 'heuristic':
      return 'Guided AI';
    case 'minimax':
      return 'Tactical AI';
    case 'mcts':
      return 'Search AI';
    case 'descent':
      return 'Neural AI';
    case 'gumbel_mcts':
      return 'Neural Search AI';
    default:
      return 'AI';
  }
}

function toAIInfoViewModel(player: Player): AIInfoViewModel {
  if (player.type !== 'ai') {
    return { isAI: false };
  }

  const difficulty = player.aiProfile?.difficulty ?? player.aiDifficulty ?? 5;
  if (player.aiProfile?.mode === 'local_heuristic')
    return { isAI: true, aiTypeLabel: getAITypeLabel('local') };
  const aiType = player.aiProfile?.aiType;
  const diffInfo = getAIDifficultyInfo(difficulty);

  return {
    isAI: true,
    difficulty,
    difficultyLabel: diffInfo.label,
    difficultyColor: diffInfo.color,
    difficultyBgColor: diffInfo.bgColor,
    aiTypeLabel: getAITypeLabel(aiType),
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Ring Statistics
// ═══════════════════════════════════════════════════════════════════════════

const BOARD_CONFIGS_LOCAL = {
  square8: { ringsPerPlayer: 18 },
  square19: { ringsPerPlayer: 72 },
  hex8: { ringsPerPlayer: 18 },
  hexagonal: { ringsPerPlayer: 96 },
} as const;

function calculateRingStats(player: Player, gameState: GameState): PlayerRingStatsViewModel {
  const boardConfig = BOARD_CONFIGS_LOCAL[gameState.boardType];
  const total = boardConfig?.ringsPerPlayer ?? 18;

  let onBoard = 0;
  for (const stack of gameState.board.stacks.values()) {
    onBoard += stack.rings.filter((r) => r === player.playerNumber).length;
  }

  return {
    inHand: player.ringsInHand ?? 0,
    onBoard,
    eliminated: player.eliminatedRings ?? 0,
    total,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Player View Model
// ═══════════════════════════════════════════════════════════════════════════

function toPlayerViewModel(
  player: Player,
  gameState: GameState,
  currentUserId?: string,
  colorVisionMode?: ColorVisionMode
): PlayerViewModel {
  const colors = getPlayerColors(player.playerNumber, colorVisionMode);
  // Inactive snapshots retain the seat number even when nobody can act.
  const isCurrentPlayer =
    gameState.gameStatus === 'active' && player.playerNumber === gameState.currentPlayer;
  return {
    id: player.id,
    playerNumber: player.playerNumber,
    username: player.username || `Player ${player.playerNumber}`,
    isCurrentPlayer,
    isUserPlayer: player.id === currentUserId,
    colorClass: colors.card,
    ringStats: calculateRingStats(player, gameState),
    territorySpaces: player.territorySpaces ?? 0,
    timeRemaining: player.timeRemaining,
    clockRunning: isCurrentPlayer && player.type !== 'ai',
    aiInfo: toAIInfoViewModel(player),
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Victory Progress
// ═══════════════════════════════════════════════════════════════════════════

const DEFAULT_LPS_ROUNDS_REQUIRED = 3;

function getLpsRoundsRequired(gameState: GameState | undefined): number {
  return (
    gameState?.lpsRoundsRequired ??
    gameState?.rulesOptions?.lpsRoundsRequired ??
    DEFAULT_LPS_ROUNDS_REQUIRED
  );
}

/**
 * Progress toward the two threshold victories, using the game's own targets:
 * - Ring elimination: GameState.victoryThreshold (RR-CANON-R061), e.g. 18 / 24 / 30
 *   on square8 with 2 / 3 / 4 players.
 * - Territory: GameState.territoryVictoryMinimum (RR-CANON-R062-v2), e.g. 33 on
 *   square8 2-player. A territory win also needs more territory than all
 *   opponents combined.
 * Territory counts come from board.collapsedSpaces, as in the victory check.
 */
export function computeVictoryProgress(gameState: GameState): HUDViewModel['victoryProgress'] {
  const players = gameState.players ?? [];
  const numPlayers = players.length;
  if (numPlayers === 0) return undefined;

  const boardConfig = BOARD_CONFIGS[gameState.boardType];
  const ringsPerPlayer =
    gameState.rulesOptions?.ringsPerPlayer ?? boardConfig?.ringsPerPlayer ?? 18;
  const ringThreshold =
    typeof gameState.victoryThreshold === 'number' && gameState.victoryThreshold > 0
      ? gameState.victoryThreshold
      : computeRingEliminationVictoryThreshold(ringsPerPlayer, numPlayers);
  const territoryThreshold =
    gameState.territoryVictoryMinimum ??
    computeTerritoryVictoryMinimum(boardConfig?.totalSpaces ?? 64, numPlayers);

  const collapsed = gameState.board?.collapsedSpaces;
  const territoryByPlayer = new Map<number, number>();
  if (collapsed instanceof Map) {
    for (const owner of collapsed.values()) {
      if (typeof owner === 'number' && owner > 0) {
        territoryByPlayer.set(owner, (territoryByPlayer.get(owner) ?? 0) + 1);
      }
    }
  } else {
    for (const p of players) territoryByPlayer.set(p.playerNumber, p.territorySpaces ?? 0);
  }

  const pct = (value: number, target: number) =>
    target > 0 ? Math.round((value / target) * 100) : 0;

  let ringLeader: { playerNumber: number; percentage: number; eliminated: number } | undefined;
  let territoryLeader: { playerNumber: number; percentage: number; spaces: number } | undefined;
  for (const p of players) {
    const eliminated = p.eliminatedRings ?? 0;
    if (eliminated > 0 && (!ringLeader || eliminated > ringLeader.eliminated)) {
      ringLeader = {
        playerNumber: p.playerNumber,
        eliminated,
        percentage: pct(eliminated, ringThreshold),
      };
    }
    const spaces = territoryByPlayer.get(p.playerNumber) ?? 0;
    if (spaces > 0 && (!territoryLeader || spaces > territoryLeader.spaces)) {
      territoryLeader = {
        playerNumber: p.playerNumber,
        spaces,
        percentage: pct(spaces, territoryThreshold),
      };
    }
  }

  return {
    ringElimination: {
      ...(ringLeader ? { leader: ringLeader } : {}),
      threshold: ringThreshold,
    },
    territory: {
      ...(territoryLeader ? { leader: territoryLeader } : {}),
      threshold: territoryThreshold,
    },
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// HUD Transformer
// ═══════════════════════════════════════════════════════════════════════════

export interface ToHUDViewModelOptions {
  instruction?: string | undefined;
  connectionStatus: ConnectionStatus;
  lastHeartbeatAt: number | null;
  isSpectator: boolean;
  currentUserId?: string | undefined;
  /** Optional pending choice used to derive decision-phase HUD messaging. */
  pendingChoice?: PlayerChoice | null | undefined;
  /** Optional absolute deadline timestamp in ms for the pending choice. */
  choiceDeadline?: number | null | undefined;
  /**
   * Optional precomputed client-side countdown for the pending choice. When
   * provided (e.g. from a dedicated timer hook), this will be preferred over
   * deriving the remaining time from choiceDeadline.
   */
  choiceTimeRemainingMs?: number | null | undefined;
  /**
   * Optional flag indicating that the effective decision countdown has been
   * capped/shortened by authoritative server timeout metadata. This allows the
   * HUD to surface a subtle "server deadline" indicator without needing to
   * understand reconciliation semantics itself.
   */
  decisionIsServerCapped?: boolean | undefined;
  /** Optional color-vision mode from AccessibilityContext (presentation-only). */
  colorVisionMode?: ColorVisionMode | undefined;
  /**
   * Optional terminal victory state for the current game, when known. Used
   * purely for UX surfaces such as structural-stalemate banners; does not
   * affect rules semantics or engine behaviour.
   */
  victoryState?: GameResult | null | undefined;
  /**
   * Optional canonical GameEndExplanation derived from the shared engine view.
   * Used to surface concept-aligned banners (e.g. "Structural Stalemate") in
   * the HUD when the game has ended.
   */
  gameEndExplanation?: GameEndExplanation | null | undefined;
  /** Optional LPS tracking state to surface progress (RR-CANON-R172). */
  lpsTracking?: GameState['lpsTracking'] | undefined;
}

/**
 * R075 records several actions per player turn, including forced steps.
 * R180 changes identities but leaves seat 2 on the same turn. Count seat
 * transitions, not history entries or cycles around the table.
 */
export function getTurnProgress(state: GameState) {
  const moves = state.moveHistory;
  const actors = moves?.length
    ? moves.map((m) => m.player)
    : (state.history ?? []).map((e) => e.actor);
  let turnNumber = 0;
  let previous: number | undefined;
  for (const actor of actors) {
    if (actor !== previous) turnNumber++;
    previous = actor;
  }
  if (state.gameStatus === 'active' && previous !== state.currentPlayer) turnNumber++;
  return { turnNumber, moveNumber: actors.length };
}

/**
 * Transform GameState into HUDViewModel
 */
export function toHUDViewModel(gameState: GameState, options: ToHUDViewModelOptions): HUDViewModel {
  const {
    instruction,
    connectionStatus,
    lastHeartbeatAt,
    isSpectator,
    currentUserId,
    pendingChoice,
    choiceDeadline,
    choiceTimeRemainingMs,
    decisionIsServerCapped,
    victoryState,
    gameEndExplanation,
    lpsTracking,
  } = options;

  const HEARTBEAT_STALE_THRESHOLD_MS = 8000;
  const heartbeatAge = lastHeartbeatAt ? Date.now() - lastHeartbeatAt : null;
  const isConnectionStale =
    heartbeatAge !== null &&
    heartbeatAge > HEARTBEAT_STALE_THRESHOLD_MS &&
    connectionStatus === 'connected';

  let phase = toPhaseViewModel(gameState.currentPhase);
  const players = gameState.players.map((p) =>
    toPlayerViewModel(p, gameState, currentUserId, options.colorVisionMode)
  );

  // Precompute choice view model (if any) so we can reuse it for both HUD phase
  // styling and decision-phase metadata without duplicating mapping logic.
  const pendingChoiceVm = pendingChoice ? getChoiceViewModel(pendingChoice) : null;

  const { turnNumber, moveNumber } = getTurnProgress(gameState);

  // Surface a short "pie rule used" summary for a few moves after a
  // swap_sides action so spectators understand any seat/colour changes.
  let pieRuleSummary: string | undefined;
  if (gameState.history && gameState.history.length > 0) {
    const lastSwapEntry = [...gameState.history]
      .slice()
      .reverse()
      .find((entry) => entry.action.type === 'swap_sides');
    if (lastSwapEntry) {
      const movesSinceSwap = gameState.history.length - lastSwapEntry.moveNumber;
      if (movesSinceSwap <= 3) {
        const actor = lastSwapEntry.action.player;
        const otherSeat = actor === 1 ? 2 : 1;
        pieRuleSummary = `P${actor} swapped colours with P${otherSeat}`;
      }
    }
  }

  // The sandbox keeps ring_placement after a placement so a second click can
  // add another ring, but the turn goes on with moving that stack. Say so,
  // instead of still asking the player to place.
  const lastMove = gameState.moveHistory[gameState.moveHistory.length - 1];
  if (
    gameState.gameStatus === 'active' &&
    gameState.currentPhase === 'ring_placement' &&
    lastMove?.type === 'place_ring' &&
    lastMove.player === gameState.currentPlayer
  ) {
    phase = {
      ...phase,
      label: 'Now Move It',
      description: 'Move the stack you just placed (it must travel at least its height)',
      actionHint: 'Click a highlighted space to move, or click the stack again to add a ring',
    };
  }

  // A player who controls no stacks can still slide a marker (RR-CANON-R110).
  // The ordinary movement prompt asks for a stack they do not have.
  if (
    gameState.gameStatus === 'active' &&
    gameState.currentPhase === 'movement' &&
    hasAnyRecoveryMove(gameState, gameState.currentPlayer)
  ) {
    phase = {
      ...phase,
      label: 'Slide a Marker',
      description: 'No stacks left to move — slide a marker one space instead',
      actionHint: 'Click one of your markers, then a highlighted space',
      spectatorHint: 'Player is choosing a marker to slide',
    };
  }

  // Sub-phase detail
  let subPhaseDetail: string | undefined;
  if (gameState.currentPhase === 'line_processing') {
    const lineCount = gameState.board.formedLines?.length ?? 0;
    if (lineCount > 0) {
      subPhaseDetail = `Scoring ${lineCount} line${lineCount !== 1 ? 's' : ''}`;
    }
  } else if (gameState.currentPhase === 'territory_processing') {
    subPhaseDetail = 'Claiming disconnected regions — each costs one ring from your stacks.';
  }

  // When a line-related decision is active during line/territory processing,
  // present a celebratory "Line Formation" phase label and styling in the HUD
  // while keeping the underlying phaseKey aligned with engine semantics.
  if (
    pendingChoiceVm &&
    gameState.gameStatus === 'active' &&
    (gameState.currentPhase === 'line_processing' ||
      gameState.currentPhase === 'territory_processing')
  ) {
    const isLineDecisionKind =
      pendingChoiceVm.kind === 'line_order' ||
      pendingChoiceVm.kind === 'line_reward' ||
      pendingChoiceVm.kind === 'ring_elimination';

    if (isLineDecisionKind) {
      phase = {
        ...phase,
        label: 'Line Scored!',
        description: 'Your line is being scored — choose your reward.',
        colorClass: 'bg-amber-500',
        icon: '✨',
      };
    }
  }

  // Decision-phase detail derived from pending PlayerChoice + choiceViewModels.
  let decisionPhase: HUDDecisionPhaseViewModel | undefined;
  if (pendingChoice && pendingChoiceVm && gameState.gameStatus === 'active') {
    const actingPlayer = gameState.players.find(
      (p) => p.playerNumber === pendingChoice.playerNumber
    );
    const actingPlayerName = actingPlayer?.username || `Player ${pendingChoice.playerNumber}`;
    const isLocalActor = !!(currentUserId && actingPlayer && actingPlayer.id === currentUserId);

    const vm = pendingChoiceVm;

    // Prefer a precomputed countdown when provided (e.g. from a dedicated
    // DecisionUI hook); otherwise derive remaining time from the deadline.
    let timeRemainingMs: number | null = null;
    if (typeof choiceTimeRemainingMs === 'number') {
      timeRemainingMs = choiceTimeRemainingMs >= 0 ? choiceTimeRemainingMs : 0;
    } else if (choiceDeadline) {
      const remaining = choiceDeadline - Date.now();
      timeRemainingMs = remaining > 0 ? remaining : 0;
    }

    // Compose a primary status label. For the acting player we emphasise their
    // own decision; for everyone else we use the spectator-oriented copy.
    const label = isLocalActor
      ? `Your decision: ${vm.copy.title}`
      : vm.copy.spectatorLabel({ actingPlayerName });

    const spectatorLabel = vm.copy.spectatorLabel({ actingPlayerName });

    // Optional compact status chip for specific decision kinds.
    let statusChip: HUDDecisionPhaseViewModel['statusChip'];
    if (vm.kind === 'ring_elimination') {
      // Use context-specific text based on elimination type
      const elimChoice = pendingChoice as import('../../shared/types/game').RingEliminationChoice;
      const elimContext = elimChoice.eliminationContext;
      let chipText: string;
      if (elimContext === 'territory') {
        chipText = 'Territory claimed — pick a stack to remove a ring from';
      } else if (elimContext === 'line') {
        chipText = 'Line reward — pick a stack to remove a ring from';
      } else if (elimContext === 'forced') {
        chipText = 'No moves — pick a stack to sacrifice from';
      } else if (elimContext === 'recovery') {
        chipText = 'Recovery — pick a stack to free a buried ring';
      } else {
        chipText = 'Pick a stack to remove a ring from';
      }
      statusChip = {
        text: chipText,
        tone: 'attention',
      };
    } else if (vm.kind === 'territory_region_order') {
      statusChip = {
        text: 'Territory claimed — choose a region to claim or skip',
        tone: 'attention',
      };
    }

    decisionPhase = {
      isActive: true,
      actingPlayerNumber: pendingChoice.playerNumber,
      actingPlayerName,
      isLocalActor,
      label,
      description: vm.copy.description,
      shortLabel: vm.copy.shortLabel,
      timeRemainingMs: vm.timeout.showCountdown ? timeRemainingMs : null,
      showCountdown: vm.timeout.showCountdown,
      warningThresholdMs: vm.timeout.warningThresholdMs,
      isServerCapped: vm.timeout.showCountdown ? decisionIsServerCapped : undefined,
      spectatorLabel,
      statusChip,
      // Expose a generic skip hint when the underlying pending choice is a
      // region_order that includes an explicit "skip" option. In both backend
      // and sandbox flows this is represented by a RegionOrderChoice option
      // whose regionId is 'skip' or whose size is <= 0; the canonical
      // skip_territory_processing Move is selected via moveId.
      canSkip:
        vm.kind === 'territory_region_order' &&
        Array.isArray((pendingChoice as RegionOrderChoice).options) &&
        (pendingChoice as RegionOrderChoice).options.some(
          (opt) =>
            !!opt && (opt.regionId === 'skip' || (typeof opt.size === 'number' && opt.size <= 0))
        ),
    };
  }

  // Weird-state banner: interpret ANM / forced-elimination / structural-stalemate
  // states for HUD copy. Victory state is passed purely for UX; rules semantics
  // remain owned by the shared engine.
  const weird = getWeirdStateBanner(gameState, { victoryState: victoryState ?? null });
  let weirdState: HUDWeirdStateViewModel | undefined;

  const resolvePlayerLabel = (
    playerNumber: number
  ): {
    label: string;
    isUser: boolean;
  } => {
    const playerVm = players.find((p) => p.playerNumber === playerNumber);
    if (!playerVm) {
      return { label: `P${playerNumber}`, isUser: false };
    }
    return {
      label: playerVm.isUserPlayer ? 'You' : playerVm.username,
      isUser: playerVm.isUserPlayer,
    };
  };

  // If we have a canonical GameEndExplanation, use it to drive the weird-state
  // banner for game-end scenarios (structural stalemate, LPS, etc.) preferentially.
  // NOTE: Prefer semantic fields (outcomeType) over uxCopy keys so callers that
  // intentionally omit UX strings still get a correct classification.
  if (gameEndExplanation) {
    const key = gameEndExplanation.uxCopy?.shortSummaryKey ?? '';

    if (
      gameEndExplanation.outcomeType === 'structural_stalemate' ||
      key.startsWith('game_end.structural_stalemate')
    ) {
      weirdState = {
        type: 'structural-stalemate',
        title: 'Stalemate',
        body: 'Nobody can move! The board is locked. Final scores are based on territory and eliminated rings.',
        tone: 'critical',
      };
    } else if (
      gameEndExplanation.outcomeType === 'last_player_standing' ||
      key.startsWith('game_end.lps.')
    ) {
      // LPS involving ANM/FE: explain why the game ended even if it looks like
      // players still have pieces on the board.
      weirdState = {
        type: 'last-player-standing',
        title: 'Last Player Standing',
        body: key.startsWith('game_end.lps.with_anm_fe')
          ? `Only one player could still make real moves for ${getLpsRoundsRequired(gameState)} consecutive full rounds. Everyone else was blocked — the last player standing wins!`
          : `Only one player could still make real moves for ${getLpsRoundsRequired(gameState)} consecutive full rounds of turns — they win!`,
        tone: 'warning',
      };
    }
  }

  // Fall back to legacy weird-state detection if no explanation-driven banner was set.
  if (!weirdState) {
    switch (weird.type) {
      case 'active-no-moves-movement': {
        const { label, isUser } = resolvePlayerLabel(weird.playerNumber);
        weirdState = {
          type: weird.type,
          title: isUser ? 'You have no moves this turn' : `${label} has no moves`,
          body: isUser
            ? 'You have stacks but nowhere to go this turn. Rings will be removed from the top of your stacks until you can move again.'
            : `${label} has stacks but nowhere to go. Rings will be removed from the top of their stacks until they can move again.`,
          tone: 'warning',
        };
        break;
      }
      case 'active-no-moves-line': {
        const { label, isUser } = resolvePlayerLabel(weird.playerNumber);
        weirdState = {
          type: weird.type,
          title: isUser ? 'No line actions right now' : `${label} has no line actions`,
          body: 'Nothing to do here — the game will advance automatically.',
          tone: 'info',
        };
        break;
      }
      case 'active-no-moves-territory': {
        const { label, isUser } = resolvePlayerLabel(weird.playerNumber);
        weirdState = {
          type: weird.type,
          title: isUser ? 'No territory actions right now' : `${label} has no territory actions`,
          body: 'Nothing to do here — the game will advance automatically.',
          tone: 'info',
        };
        break;
      }
      case 'forced-elimination': {
        const { label, isUser } = resolvePlayerLabel(weird.playerNumber);
        weirdState = {
          type: weird.type,
          title: isUser
            ? 'Your stacks are being sacrificed'
            : `${label}'s stacks are being sacrificed`,
          body: isUser
            ? 'You have stacks but no moves available. Rings are being removed from the top of your stacks each turn. Each removed ring is permanently eliminated.'
            : `${label} has stacks but no moves available. Rings are being removed from the top of their stacks each turn. Each removed ring is permanently eliminated.`,
          tone: 'warning',
        };
        break;
      }
      case 'structural-stalemate': {
        weirdState = {
          type: weird.type,
          title: 'Stalemate',
          body: 'Nobody can move! The board is locked. Final scores are based on territory and eliminated rings.',
          tone: 'critical',
        };
        break;
      }
      default:
        break;
    }
  }

  return {
    phase,
    players,
    turnNumber,
    moveNumber: moveNumber ?? 0,
    pieRuleSummary,
    instruction,
    connectionStatus,
    isConnectionStale,
    isSpectator,
    spectatorCount: gameState.spectators.length,
    subPhaseDetail,
    decisionPhase,
    weirdState,
    lpsTracking: lpsTracking ?? gameState.lpsTracking,
    lpsRoundsRequired: getLpsRoundsRequired(gameState),
    victoryProgress: computeVictoryProgress(gameState),
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Board Decision Highlights Adapter
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Derive a lightweight board-centric highlight model for a pending
 * PlayerChoice. This keeps all semantics in terms of GameState +
 * PlayerChoice while remaining UI-framework agnostic.
 */
export function deriveBoardDecisionHighlights(
  gameState: GameState,
  pendingChoice: PlayerChoice | null | undefined
): BoardDecisionHighlightsViewModel | undefined {
  if (!pendingChoice) return undefined;

  const vm = getChoiceViewModel(pendingChoice);
  const highlights: DecisionHighlight[] = [];

  const pushPosition = (
    position: Position | undefined,
    intensity: DecisionHighlightIntensity,
    groupId?: string
  ) => {
    if (!position) return;
    const positionKey = positionToString(position);
    highlights.push(groupId ? { positionKey, intensity, groupId } : { positionKey, intensity });
  };

  switch (pendingChoice.type) {
    case 'line_order': {
      // Highlight markers for all candidate lines. This makes the decision
      // surface visible to both the acting player and spectators.
      for (const option of pendingChoice.options) {
        for (const pos of option.markerPositions) {
          pushPosition(pos, 'primary');
        }
      }
      break;
    }
    case 'line_reward_option': {
      // RR-FIX-2026-01-12: Use segment data for graphical selection when available.
      // Each segment gets a distinct groupId for color differentiation.
      if (pendingChoice.segments && pendingChoice.segments.length > 0) {
        // Highlight each segment with its optionId as groupId for color coding
        for (const segment of pendingChoice.segments) {
          const groupId = segment.isCollapseAll ? 'collapse-all' : `segment-${segment.optionId}`;
          for (const pos of segment.positions) {
            pushPosition(pos, 'primary', groupId);
          }
        }
        // Also highlight the full line context if available
        if (pendingChoice.linePositions) {
          const segmentKeys = new Set(
            pendingChoice.segments.flatMap((s) => s.positions.map((p) => positionToString(p)))
          );
          for (const pos of pendingChoice.linePositions) {
            const key = positionToString(pos);
            if (!segmentKeys.has(key)) {
              pushPosition(pos, 'secondary', 'line-context');
            }
          }
        }
      } else {
        // Fallback: Highlight all formedLines owned by that player
        const linesForPlayer = (gameState.board.formedLines || []).filter(
          (line) => line.player === pendingChoice.playerNumber
        );
        for (const line of linesForPlayer) {
          for (const pos of line.positions) {
            pushPosition(pos, 'primary');
          }
        }
      }
      break;
    }
    case 'ring_elimination': {
      // Each option exposes a concrete stackPosition; highlight all such
      // stacks as primary candidates.
      // RR-DEBUG-2026-01-10: Log ring elimination options for debugging
      // eslint-disable-next-line no-console
      console.log('[deriveBoardDecisionHighlights] ring_elimination options:', {
        optionsCount: pendingChoice.options?.length ?? 0,
        options: pendingChoice.options?.map((opt) => ({
          stackPosition: opt.stackPosition,
          positionKey: opt.stackPosition ? positionToString(opt.stackPosition) : null,
        })),
      });
      for (const option of pendingChoice.options) {
        pushPosition(option.stackPosition, 'primary');
      }
      break;
    }
    case 'region_order': {
      // Territory decisions expose a representativePosition for each region.
      // Prefer to highlight the full region geometry when the board's
      // territories map is populated; otherwise fall back to the
      // representative positions so the decision surface remains visible.
      const territories = gameState.board.territories;
      const regionIdsInDisplayOrder: string[] = [];

      for (const option of pendingChoice.options) {
        // Skip options represent the meta-move "skip_territory_processing"
        // and do not correspond to a concrete region on the board. Avoid
        // highlighting their representative sentinel position.
        if (option.regionId === 'skip' || option.size <= 0) {
          continue;
        }

        if (!regionIdsInDisplayOrder.includes(option.regionId)) {
          regionIdsInDisplayOrder.push(option.regionId);
        }

        const rep = option.representativePosition;
        if (!rep) continue;

        let highlighted = false;

        // RR-FIX-2026-01-12: Prefer option.spaces when available. This ensures
        // highlighting works for successive territories even if React state
        // (gameState.board.territories) is stale from an earlier snapshot.
        if (option.spaces && option.spaces.length > 0) {
          for (const pos of option.spaces) {
            pushPosition(pos, 'primary', option.regionId);
          }
          highlighted = true;
        } else if (territories && territories.size > 0) {
          // Primary mapping: look up the concrete Territory by regionId
          // when available so geometry/choice stay in lockstep even if
          // representativePosition drifts.
          const territoryById = territories.get(option.regionId);
          if (territoryById) {
            for (const pos of territoryById.spaces) {
              pushPosition(pos, 'primary', option.regionId);
            }
            highlighted = true;
          } else {
            // Fallback: scan for the territory whose spaces contain the
            // representative position, mirroring earlier behaviour.
            territories.forEach((territory) => {
              if (highlighted) return;
              const spaces = territory.spaces ?? [];
              const containsRep = spaces.some((pos) => positionsEqual(pos, rep));
              if (!containsRep) return;

              for (const pos of spaces) {
                pushPosition(pos, 'primary', option.regionId);
              }
              highlighted = true;
            });
          }
        }

        // Fallback: if we could not map the representative position to
        // a concrete territory region, still highlight the representative
        // cell so players and spectators see where the choice lives.
        if (!highlighted) {
          pushPosition(rep, 'primary', option.regionId);
        }
      }

      if (highlights.length === 0) {
        return undefined;
      }

      return {
        choiceKind: vm.kind,
        highlights,
        territoryRegions: {
          regionIdsInDisplayOrder,
        },
      };
    }
    case 'capture_direction': {
      // For capture-direction decisions, we highlight both the capture target
      // and the prospective landing positions, using a slightly lower
      // intensity for the targets.
      for (const option of pendingChoice.options) {
        pushPosition(option.landingPosition, 'primary');
        pushPosition(option.targetPosition, 'secondary');
      }
      break;
    }
    default:
      break;
  }

  if (highlights.length === 0) return undefined;

  return {
    choiceKind: vm.kind,
    highlights,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Event Log Transformer
// ═══════════════════════════════════════════════════════════════════════════

function formatPosition(pos?: Position, notationOptions?: MoveNotationOptions): string {
  if (!pos) return '';
  return sharedFormatPosition(pos, notationOptions);
}

function mapMoveTypeToChoiceType(actionType: Move['type']): PlayerChoiceType | undefined {
  switch (actionType) {
    case 'process_line':
      return 'line_order';
    case 'choose_line_reward':
      return 'line_reward_option';
    case 'process_territory_region':
    case 'skip_territory_processing':
      return 'region_order';
    case 'eliminate_rings_from_stack':
      return 'ring_elimination';
    default:
      return undefined;
  }
}

function getDecisionTagForMove(action: Move): string | null {
  const choiceType = mapMoveTypeToChoiceType(action.type);
  if (!choiceType) return null;

  const vm = getChoiceViewModelForType(choiceType);
  return `[${vm.copy.shortLabel}] `;
}

function describeHistoryEntry(
  entry: GameHistoryEntry,
  notationOptions?: MoveNotationOptions
): string {
  const { action } = entry;
  const moveLabel = `#${entry.moveNumber}`;
  const playerLabel = `P${action.player}`;

  switch (action.type) {
    case 'swap_sides': {
      const otherSeat = action.player === 1 ? 2 : 1;
      return `${moveLabel} — ${playerLabel} invoked the pie rule and swapped colours with P${otherSeat}`;
    }
    case 'place_ring': {
      const count = action.placementCount ?? 1;
      return `${moveLabel} — ${playerLabel} placed ${count} ring${count === 1 ? '' : 's'} at ${formatPosition(action.to, notationOptions)}`;
    }
    case 'move_ring':
    case 'move_stack': {
      return `${moveLabel} — ${playerLabel} moved from ${formatPosition(action.from, notationOptions)} to ${formatPosition(action.to, notationOptions)}`;
    }
    case 'build_stack': {
      return `${moveLabel} — ${playerLabel} built stack at ${formatPosition(action.to, notationOptions)} (Δ=${action.buildAmount ?? 1})`;
    }
    case 'overtaking_capture': {
      const capturedCount = action.overtakenRings?.length ?? 0;
      const captureSuffix = capturedCount > 0 ? ` x${capturedCount}` : '';
      return `${moveLabel} — ${playerLabel} capture from ${formatPosition(action.from, notationOptions)} over ${formatPosition(action.captureTarget, notationOptions)} to ${formatPosition(action.to, notationOptions)}${captureSuffix}`;
    }
    case 'continue_capture_segment': {
      const capturedCount = action.overtakenRings?.length ?? 0;
      const captureSuffix = capturedCount > 0 ? ` x${capturedCount}` : '';
      return `${moveLabel} — ${playerLabel} continued capture over ${formatPosition(action.captureTarget, notationOptions)} to ${formatPosition(action.to, notationOptions)}${captureSuffix}`;
    }
    case 'process_line':
    case 'choose_line_reward': {
      const decisionTag = getDecisionTagForMove(action) ?? '';
      const lineCount = action.formedLines?.length ?? 0;
      if (lineCount > 0) {
        return `${moveLabel} — ${playerLabel} ${decisionTag}processed ${lineCount} line${lineCount === 1 ? '' : 's'}`;
      }
      return `${moveLabel} — ${decisionTag}Line processing by ${playerLabel}`;
    }
    case 'process_territory_region':
    case 'eliminate_rings_from_stack': {
      const decisionTag = getDecisionTagForMove(action) ?? '';
      const regionCount =
        action.claimedTerritory?.length ?? action.disconnectedRegions?.length ?? 0;
      const eliminatedTotal = (action.eliminatedRings ?? []).reduce(
        (sum, entry) => sum + entry.count,
        0
      );
      const parts: string[] = [];
      if (regionCount > 0) {
        parts.push(`${regionCount} region${regionCount === 1 ? '' : 's'}`);
      }
      if (eliminatedTotal > 0) {
        parts.push(`${eliminatedTotal} ring${eliminatedTotal === 1 ? '' : 's'} eliminated`);
      }
      const detail = parts.length > 0 ? ` (${parts.join(', ')})` : '';
      return `${moveLabel} — ${decisionTag}Territory / elimination processing by ${playerLabel}${detail}`;
    }
    case 'skip_placement': {
      return `${moveLabel} — ${playerLabel} skipped placement`;
    }
    case 'skip_territory_processing': {
      const decisionTag = getDecisionTagForMove(action) ?? '';
      return `${moveLabel} — ${decisionTag}${playerLabel} skipped further territory processing this turn`;
    }
    default: {
      return `${moveLabel} — ${playerLabel} performed ${action.type}`;
    }
  }
}

export function formatVictoryReason(reason: GameResult['reason']): string {
  switch (reason) {
    case 'ring_elimination':
      return 'Ring Elimination';
    case 'territory_control':
      return 'Territory Control';
    case 'last_player_standing':
      return 'Last Player Standing';
    case 'game_completed':
      return 'Structural Stalemate';
    case 'timeout':
      return 'Timeout';
    case 'resignation':
      return 'Resignation';
    case 'abandonment':
      return 'Abandonment';
    case 'draw':
      return 'Draw';
    default: {
      // Fallback for any future or engine-specific reasons that are not
      // explicitly mapped above. At this point `reason` is narrowed to
      // `never` in the type system, so cast defensively for formatting.
      const label = String(reason);
      return label.replace(/_/g, ' ');
    }
  }
}

function describeVictory(victory?: GameResult | null): string | null {
  if (!victory) return null;

  const reasonLabel = formatVictoryReason(victory.reason);

  if (victory.winner === undefined) {
    if (victory.reason === 'draw') {
      return 'Game ended in a draw.';
    }
    return `Result: ${reasonLabel}`;
  }

  return `Player P${victory.winner} wins by ${reasonLabel}`;
}

export interface ToEventLogViewModelOptions {
  maxEntries?: number;
  /** Board type for position formatting (defaults to square8) */
  boardType?: BoardType;
  /** When true, square board ranks are computed from the bottom (chess style) */
  squareRankFromBottom?: boolean;
}

/**
 * Transform game history into EventLogViewModel
 */
export function toEventLogViewModel(
  history: GameHistoryEntry[],
  systemEvents: string[],
  victoryState: GameResult | null | undefined,
  options: ToEventLogViewModelOptions = {}
): EventLogViewModel {
  const { maxEntries = 40, boardType, squareRankFromBottom } = options;

  // Build notation options for position formatting
  const notationOptions: MoveNotationOptions = {
    boardType: boardType ?? 'square8',
    squareRankFromBottom: squareRankFromBottom ?? false,
  };

  const entries: EventLogItemViewModel[] = [];

  // Victory entry first (if any)
  const victoryMessage = describeVictory(victoryState);
  if (victoryMessage) {
    entries.push({
      key: 'victory',
      text: victoryMessage,
      type: 'victory',
    });
  }

  // Recent moves (most recent first)
  const recentMoves = (history || []).slice(-maxEntries).reverse();
  for (const entry of recentMoves) {
    entries.push({
      key: `move-${entry.moveNumber}`,
      text: describeHistoryEntry(entry, notationOptions),
      type: 'move',
      moveNumber: entry.moveNumber,
    });
  }

  // System events
  for (let i = 0; i < systemEvents.length; i++) {
    entries.push({
      key: `system-${i}`,
      text: systemEvents[i],
      type: 'system',
    });
  }

  return {
    entries,
    victoryMessage: victoryMessage ?? undefined,
    hasContent: entries.length > 0,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Board View Model Transformer
// ═══════════════════════════════════════════════════════════════════════════

export interface ToBoardViewModelOptions {
  selectedPosition?: Position | undefined;
  validTargets?: Position[] | undefined;
  /** Optional decision-phase highlights derived from a pending PlayerChoice. */
  decisionHighlights?: BoardDecisionHighlightsViewModel | undefined;
  /** Optional color vision mode for accessibility */
  colorVisionMode?: ColorVisionMode | undefined;
}

/**
 * Transform BoardState into BoardViewModel
 */
export function toBoardViewModel(
  board: BoardState,
  options: ToBoardViewModelOptions = {}
): BoardViewModel {
  const { selectedPosition, validTargets = [], colorVisionMode } = options;

  const cells: CellViewModel[] = [];

  // RR-FIX-2026-01-15: Log and guard against invalid board.size for square boards.
  // If size is 0 or missing, the loop won't generate any cells, causing blank display.
  if ((board.type === 'square8' || board.type === 'square19') && (!board.size || board.size < 1)) {
    console.error('[toBoardViewModel] Invalid board.size for square board:', {
      boardType: board.type,
      size: board.size,
      stacksCount: board.stacks?.size ?? 0,
      markersCount: board.markers?.size ?? 0,
    });
  }

  // Generate all positions based on board type
  if (board.type === 'square8' || board.type === 'square19') {
    const size = board.size;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const pos: Position = { x, y };
        const cell = createCellViewModel(
          pos,
          board,
          selectedPosition,
          validTargets,
          colorVisionMode
        );
        cells.push(cell);
      }
    }
  } else if (board.type === 'hexagonal' || board.type === 'hex8') {
    // Hex board: iterate over all positions in stacks, markers, collapsedSpaces
    const allKeys = new Set<string>();
    for (const key of board.stacks.keys()) allKeys.add(key);
    for (const key of board.markers.keys()) allKeys.add(key);
    for (const key of board.collapsedSpaces.keys()) allKeys.add(key);

    for (const key of allKeys) {
      const parts = key.split(',').map(Number);
      const pos: Position =
        parts.length === 3
          ? { x: parts[0], y: parts[1], z: parts[2] }
          : { x: parts[0], y: parts[1] };
      const cell = createCellViewModel(pos, board, selectedPosition, validTargets, colorVisionMode);
      cells.push(cell);
    }
  }

  // For square boards, organize into rows
  let rows: CellViewModel[][] | undefined;
  if (board.type === 'square8' || board.type === 'square19') {
    rows = [];
    const size = board.size;
    for (let y = 0; y < size; y++) {
      const row: CellViewModel[] = [];
      for (let x = 0; x < size; x++) {
        const cell = cells.find((c) => c.position.x === x && c.position.y === y);
        if (cell) row.push(cell);
      }
      rows.push(row);
    }
  }

  return {
    boardType: board.type,
    size: board.size,
    cells,
    rows,
    decisionHighlights: options.decisionHighlights,
  };
}

function createCellViewModel(
  pos: Position,
  board: BoardState,
  selectedPosition?: Position,
  validTargets: Position[] = [],
  colorVisionMode?: ColorVisionMode
): CellViewModel {
  const key = positionToString(pos);
  const stack = board.stacks.get(key);
  const marker = board.markers.get(key);
  const collapsedOwner = board.collapsedSpaces.get(key);

  const isSelected = selectedPosition
    ? pos.x === selectedPosition.x &&
      pos.y === selectedPosition.y &&
      (pos.z || 0) === (selectedPosition.z || 0)
    : false;

  const isValidTarget = validTargets.some(
    (t) => t.x === pos.x && t.y === pos.y && (t.z || 0) === (pos.z || 0)
  );

  const isDarkSquare = (pos.x + pos.y) % 2 === 0;

  let stackViewModel: StackViewModel | undefined;
  if (stack) {
    stackViewModel = toStackViewModel(stack, pos, colorVisionMode);
  }

  let markerViewModel: MarkerViewModel | undefined;
  if (!stack && marker && marker.type === 'regular') {
    const colors = getPlayerColors(marker.player, colorVisionMode);
    markerViewModel = {
      position: pos,
      positionKey: key,
      playerNumber: marker.player,
      colorClass: colors.marker,
    };
  }

  let collapsedSpaceViewModel: CollapsedSpaceViewModel | undefined;
  if (collapsedOwner !== undefined) {
    const colors = getPlayerColors(collapsedOwner, colorVisionMode);
    collapsedSpaceViewModel = {
      position: pos,
      positionKey: key,
      ownerPlayerNumber: collapsedOwner,
      territoryColorClass: colors.territory,
      borderClass: colors.marker,
    };
  }

  return {
    position: pos,
    positionKey: key,
    stack: stackViewModel,
    marker: markerViewModel,
    collapsedSpace: collapsedSpaceViewModel,
    isSelected,
    isValidTarget,
    isDarkSquare,
  };
}

function toStackViewModel(
  stack: RingStack,
  pos: Position,
  colorVisionMode?: ColorVisionMode
): StackViewModel {
  const key = positionToString(pos);
  const rings: RingViewModel[] = [];

  const topIndex = 0;
  const capEndIndex = Math.min(stack.capHeight - 1, stack.rings.length - 1);

  for (let i = 0; i < stack.rings.length; i++) {
    const playerNumber = stack.rings[i];
    const colors = getPlayerColors(playerNumber, colorVisionMode);
    rings.push({
      playerNumber,
      colorClass: colors.ring,
      borderClass: colors.ringBorder,
      isTop: i === topIndex,
      isInCap: i <= capEndIndex,
    });
  }

  return {
    position: pos,
    positionKey: key,
    rings,
    stackHeight: stack.stackHeight,
    capHeight: stack.capHeight,
    controllingPlayer: stack.controllingPlayer,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Victory Modal Transformer
// ═══════════════════════════════════════════════════════════════════════════

function countRingsOnBoard(playerNumber: number, gameState: GameState): number {
  let count = 0;
  for (const stack of gameState.board.stacks.values()) {
    count += stack.rings.filter((r) => r === playerNumber).length;
  }
  return count;
}

function countPlayerMoves(playerNumber: number, gameState: GameState): number {
  if (gameState.moveHistory?.length)
    return gameState.moveHistory.filter((move) => move.player === playerNumber).length;
  return (gameState.history ?? []).filter((entry) => entry.actor === playerNumber).length;
}

export interface ToVictoryViewModelOptions {
  currentUserId?: string | undefined;
  isDismissed?: boolean | undefined;
  /**
   * Optional canonical GameEndExplanation used to refine the title/description
   * copy. When provided, the adapter may select more specific wording based on
   * uxCopy keys and concept ids while preserving existing behaviour as the
   * fallback.
   */
  gameEndExplanation?: GameEndExplanation | null | undefined;
  /** Optional color vision mode for accessibility */
  colorVisionMode?: ColorVisionMode | undefined;
}

const computedPlaces = new WeakMap<GameResult, FinalRanking | null>();

/**
 * Hosted results carry their places. Sandbox games and older results do not, so
 * work them out here, once per result because a tie can need a full replay.
 */
function placesFor(result: GameResult, state: GameState): FinalRanking | undefined {
  if (result.finalRanking) return result.finalRanking;
  if (state.gameStatus === 'active') return undefined;
  let places = computedPlaces.get(result);
  if (places === undefined) {
    places = rankingForResult(state, result) ?? null;
    computedPlaces.set(result, places);
  }
  return places ?? undefined;
}

/**
 * Transform GameResult into VictoryViewModel
 * Returns null if no victory state or if dismissed
 */
export function toVictoryViewModel(
  gameResult: GameResult | null | undefined,
  players: Player[],
  gameState: GameState | undefined,
  options: ToVictoryViewModelOptions = {}
): VictoryViewModel | null {
  const { currentUserId, isDismissed = false, gameEndExplanation } = options;

  if (!gameResult || isDismissed) {
    return null;
  }

  const winner =
    gameResult.winner !== undefined
      ? players.find((p) => p.playerNumber === gameResult.winner)
      : undefined;

  const winnerViewModel =
    winner && gameState
      ? toPlayerViewModel(winner, gameState, currentUserId, options.colorVisionMode)
      : undefined;

  const userWon = !!(currentUserId && winner && winner.id === currentUserId);
  // Signed-in spectators and sandbox observers can have an account but no seat.
  const userLost = !!(
    currentUserId &&
    winner &&
    !userWon &&
    players.some((player) => player.id === currentUserId)
  );
  const isDraw = gameResult.reason === 'draw';

  // Generate title and description
  const { title, description, titleColorClass } = getVictoryMessage(
    gameResult,
    winner,
    userWon,
    userLost,
    isDraw,
    gameEndExplanation ?? null,
    getLpsRoundsRequired(gameState)
  );

  // Build final stats
  const finalStats: PlayerFinalStatsViewModel[] = players.map((player) => {
    const playerVM = gameState
      ? toPlayerViewModel(player, gameState, currentUserId, options.colorVisionMode)
      : {
          id: player.id,
          playerNumber: player.playerNumber,
          username: player.username || `Player ${player.playerNumber}`,
          isCurrentPlayer: false,
          isUserPlayer: player.id === currentUserId,
          colorClass: getPlayerColors(player.playerNumber, options.colorVisionMode).card,
          ringStats: { inHand: 0, onBoard: 0, eliminated: 0, total: 0 },
          territorySpaces: 0,
          aiInfo: toAIInfoViewModel(player),
        };

    const ringsOnBoard = gameState
      ? countRingsOnBoard(player.playerNumber, gameState)
      : (gameResult.finalScore.ringsRemaining[player.playerNumber] ?? 0);

    const totalMoves = gameState ? countPlayerMoves(player.playerNumber, gameState) : 0;

    return {
      player: playerVM,
      ringsOnBoard,
      ringsEliminated: gameResult.finalScore.ringsEliminated[player.playerNumber] ?? 0,
      territorySpaces: gameResult.finalScore.territorySpaces[player.playerNumber] ?? 0,
      totalMoves,
      isWinner: winner?.playerNumber === player.playerNumber,
    };
  });

  const ranking = gameState && placesFor(gameResult, gameState);
  if (ranking) {
    for (const stat of finalStats) stat.place = ranking.ranks[stat.player.playerNumber];
    for (const stat of finalStats) {
      if (ranking.left?.includes(stat.player.playerNumber)) {
        stat.placeNote = 'left the game';
        continue;
      }
      if (!finalStats.some((other) => other !== stat && other.place === stat.place)) continue;
      const unknown = ranking.eliminationOrderUnknown?.includes(stat.player.playerNumber);
      stat.placeNote = unknown ? 'order not recorded' : 'tied';
    }
  }

  // By place where the result has them (RR-CANON-R178). Otherwise, for example
  // in older games that someone left, the winner first and then by rings eliminated.
  finalStats.sort((a, b) => {
    if (a.place !== undefined && b.place !== undefined) return a.place - b.place;
    if (a.isWinner) return -1;
    if (b.isWinner) return 1;
    return b.ringsEliminated - a.ringsEliminated;
  });

  const gameSummary = {
    boardType: gameState?.boardType ?? 'square8',
    totalTurns: gameState ? getTurnProgress(gameState).turnNumber : 0,
    playerCount: players.length,
    isRated: gameState?.isRated ?? false,
  };

  return {
    isVisible: true,
    ending: {
      result: { reason: gameResult.reason, finalScore: gameResult.finalScore },
      ringThreshold: gameState?.victoryThreshold,
      territoryMinimum: gameState?.territoryVictoryMinimum,
      lpsRoundsRequired: getLpsRoundsRequired(gameState),
    },
    title,
    description,
    titleColorClass,
    winner: winnerViewModel,
    finalStats,
    gameSummary,
    userWon,
    userLost,
    isDraw,
  };
}

function getVictoryMessage(
  gameResult: GameResult,
  winner: Player | undefined,
  userWon: boolean,
  userLost: boolean,
  isDraw: boolean,
  explanation: GameEndExplanation | null,
  lpsRoundsRequired: number = DEFAULT_LPS_ROUNDS_REQUIRED
): { title: string; description: string; titleColorClass: string } {
  const titleColorClass = userWon ? 'text-green-400' : userLost ? 'text-red-400' : 'text-slate-100';

  if (isDraw) {
    return {
      title: '🤝 Draw!',
      description: 'The game ended in a stalemate with equal positions',
      titleColorClass,
    };
  }

  const winnerName = winner?.username || `Player ${winner?.playerNumber || '?'}`;

  const key = explanation?.uxCopy?.detailedSummaryKey ?? explanation?.uxCopy?.shortSummaryKey ?? '';

  // Prefer more specific copy variants based on uxCopy keys when available.
  // These keys follow patterns documented in UX_RULES_EXPLANATION_MODEL_SPEC
  // (e.g., game_end.lps.with_anm_fe.detailed, game_end.structural_stalemate.tiebreak.detailed).
  if (key.startsWith('game_end.lps.')) {
    const subject = userWon ? 'You' : winnerName;
    const verb = userWon ? 'were' : 'was';
    return {
      title: '👑 Last Player Standing',
      description: `${subject} ${verb} the only player able to make real moves (placements, movements, or captures) for ${lpsRoundsRequired} consecutive full rounds of turns. The other players either had no real moves or could only perform forced eliminations, which do not count as real moves for Last Player Standing even though they still remove caps and permanently eliminate rings.`,
      titleColorClass,
    };
  }

  if (key.startsWith('game_end.structural_stalemate.')) {
    return {
      title: '🧱 Structural Stalemate',
      description:
        'The game reached a structural stalemate: no player had any legal placements, movements, captures, or forced eliminations left. At that point the rules convert any rings in hand to eliminated rings and compute the final score in four steps: first by total Territory spaces, then by eliminated rings (including rings in hand), then by markers, and finally by who took the last real action. The winner is the player highest on this ladder of territory and eliminated rings.',
      titleColorClass,
    };
  }

  if (key.startsWith('game_end.territory_mini_region')) {
    return {
      title: `🏰 ${winnerName} Wins!`,
      description:
        'Victory by Territory Control after resolving the final disconnected mini-region. Once no further placements, movements, captures, or territory actions were possible, the rules compared Territory spaces, eliminated rings (including rings in hand), and markers to break the tie.',
      titleColorClass,
    };
  }

  // Fallback to legacy reason-based copy when no specific uxCopy key is recognised.
  switch (gameResult.reason) {
    case 'ring_elimination':
      return {
        title: `🏆 ${winnerName} Wins!`,
        // RR-CANON-R060/R061: Ring Elimination is threshold-based (depends on player count).
        description: 'Victory by Ring Elimination: eliminated rings reached the victory threshold.',
        titleColorClass,
      };
    case 'territory_control':
      return {
        title: `🏰 ${winnerName} Wins!`,
        description:
          'Victory by Territory Control: reached the territory target for this board and player count while holding more territory than all opponents combined.',
        titleColorClass,
      };
    case 'last_player_standing': {
      const subject = userWon ? 'You' : winnerName;
      const verb = userWon ? 'were' : 'was';
      return {
        title: '👑 Last Player Standing',
        description: `${subject} ${verb} the only player able to make real moves (placements, movements, or captures) for ${lpsRoundsRequired} consecutive full rounds of turns. The other players either had no real moves or could only perform forced eliminations, which do not count as real moves for Last Player Standing even though they still remove caps and permanently eliminate rings.`,
        titleColorClass,
      };
    }
    case 'game_completed':
      return {
        title: '🧱 Structural Stalemate',
        description:
          'The game reached a structural stalemate: no player had any legal placements, movements, captures, or forced eliminations left. At that point the rules convert any rings in hand to eliminated rings and compute the final score in four steps: first by total Territory spaces, then by eliminated rings (including rings in hand), then by markers, and finally by who took the last real action. The winner is the player highest on this ladder of territory and eliminated rings.',
        titleColorClass,
      };
    case 'timeout':
      return {
        title: `⏰ ${winnerName} Wins!`,
        description: 'Victory by opponent timeout',
        titleColorClass,
      };
    case 'resignation':
      return {
        title: `${winnerName} Wins!`,
        description: 'Victory by opponent resignation',
        titleColorClass,
      };
    case 'abandonment':
      return {
        title: 'Game Abandoned',
        description: 'The game was left in an unresolved state',
        titleColorClass,
      };
    default:
      return {
        title: `${winnerName} Wins!`,
        description: 'Game over',
        titleColorClass,
      };
  }
}
