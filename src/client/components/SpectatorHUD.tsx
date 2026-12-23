import { useState, useCallback } from 'react';
import type { BoardType, GamePhase, Move, Player } from '../../shared/types/game';
import type { PositionEvaluationPayload } from '../../shared/types/websocket';
import { getPlayerColors, PHASE_INFO } from '../adapters/gameViewModels';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { EvaluationGraph } from './EvaluationGraph';
import { MoveAnalysisPanel, type MoveAnalysis } from './MoveAnalysisPanel';
import { getPlayerIndicatorPatternClass } from '../utils/playerTheme';
import {
  isLegacyMoveType,
  normalizeLegacyMoveType,
} from '../../shared/engine/legacy/legacyMoveTypes';
import {
  TeachingOverlay,
  TeachingTopicButtons,
  useTeachingOverlay,
  type TeachingTopic,
} from './TeachingOverlay';
import { VictoryConditionsPanel } from './GameHUD';

export interface SpectatorHUDProps {
  /** Current game phase */
  phase: GamePhase;
  /** All players in the game */
  players: Player[];
  /** Current player number (whose turn it is) */
  currentPlayerNumber: number;
  /** Current turn number */
  turnNumber: number;
  /** Current move number */
  moveNumber: number;
  /** Move history for annotations */
  moveHistory: Move[];
  /** Evaluation history for the graph */
  evaluationHistory: PositionEvaluationPayload['data'][];
  /** Currently selected move index for analysis */
  selectedMoveIndex?: number;
  /** Callback when a move is selected */
  onMoveSelect?: (moveIndex: number) => void;
  /** Number of spectators watching */
  spectatorCount?: number;
  /** WebSocket connection status */
  connectionStatus?: 'connected' | 'connecting' | 'reconnecting' | 'disconnected';
  /** Active choice/decision being made (if any) */
  activeChoice?: {
    type: string;
    playerNumber: number;
    timeRemaining?: number;
  };
  /** Players who have disconnected but may reconnect */
  disconnectedPlayers?: Array<{
    id: string;
    username: string;
    disconnectedAt: number;
  }>;
  /** Board type for teaching overlay context */
  boardType?: BoardType;
  /** Show victory conditions panel for educational value */
  showVictoryConditions?: boolean;
  /** Additional CSS classes */
  className?: string;
}

/**
 * Get phase display info
 */
function getPhaseDisplay(phase: GamePhase): { label: string; colorClass: string; icon: string } {
  const info = Object.prototype.hasOwnProperty.call(PHASE_INFO, phase)
    ? PHASE_INFO[phase]
    : undefined;
  if (info) {
    return {
      label: info.label,
      colorClass: info.colorClass,
      icon: info.icon,
    };
  }
  return { label: phase, colorClass: 'bg-slate-600', icon: '' };
}

/**
 * Get a brief annotation for a move
 */
function getMoveAnnotation(move: Move, playerNumber: number): string {
  const prefix = `P${playerNumber}`;
  const isLegacy = isLegacyMoveType(move.type);
  const legacySuffix = isLegacy ? ' (legacy)' : '';

  if (move.type === 'line_formation') {
    return `${prefix} formed a line${legacySuffix}`;
  }
  if (move.type === 'territory_claim') {
    return `${prefix} claimed territory${legacySuffix}`;
  }

  const canonicalType = normalizeLegacyMoveType(move.type);

  switch (canonicalType) {
    case 'place_ring':
      return `${prefix} placed a ring${legacySuffix}`;
    case 'skip_placement':
    case 'no_placement_action':
      return `${prefix} skipped placement${legacySuffix}`;
    case 'move_stack':
    case 'no_movement_action':
      return `${prefix} moved a stack${legacySuffix}`;
    case 'overtaking_capture':
    case 'continue_capture_segment':
      return `${prefix} captured${legacySuffix}`;
    case 'skip_capture':
      return `${prefix} skipped capture${legacySuffix}`;
    case 'process_line':
    case 'choose_line_option':
    case 'no_line_action':
      return `${prefix} claimed line bonus${legacySuffix}`;
    case 'choose_territory_option':
    case 'eliminate_rings_from_stack':
    case 'skip_territory_processing':
    case 'no_territory_action':
      return `${prefix} processed territory${legacySuffix}`;
    case 'forced_elimination':
      return `${prefix} forced to eliminate${legacySuffix}`;
    case 'swap_sides':
      return `${prefix} swapped sides${legacySuffix}`;
    case 'recovery_slide':
      return `${prefix} performed recovery${legacySuffix}`;
    case 'skip_recovery':
      return `${prefix} skipped recovery${legacySuffix}`;
    default:
      return `${prefix} made a move${legacySuffix}`;
  }
}
/**
 * Get choice type display info
 */
function getChoiceDisplay(choiceType: string): { label: string; description: string } {
  const choiceLabels: Record<string, { label: string; description: string }> = {
    capture_direction: {
      label: 'Capture Direction',
      description: 'Choosing which direction to capture',
    },
    line_reward: {
      label: 'Line Reward',
      description: 'Selecting line formation reward',
    },
    territory_action: {
      label: 'Territory',
      description: 'Processing territory control',
    },
    collapse_option: {
      label: 'Stack Collapse',
      description: 'Choosing how to collapse stack',
    },
    elimination_choice: {
      label: 'Elimination',
      description: 'Selecting rings to eliminate',
    },
  };
  return Object.prototype.hasOwnProperty.call(choiceLabels, choiceType)
    ? choiceLabels[choiceType]
    : { label: choiceType, description: 'Making a decision' };
}

/**
 * Dedicated HUD for spectators watching a game.
 * Shows enhanced game state, move annotations, and integrated analysis.
 * Includes teaching overlays for educational value.
 */
export function SpectatorHUD({
  phase,
  players,
  currentPlayerNumber,
  turnNumber,
  moveNumber,
  moveHistory,
  evaluationHistory,
  selectedMoveIndex,
  onMoveSelect,
  spectatorCount = 0,
  connectionStatus = 'connected',
  activeChoice,
  disconnectedPlayers = [],
  boardType: _boardType = 'square8',
  showVictoryConditions = true,
  className = '',
}: SpectatorHUDProps) {
  const [showAnalysis, setShowAnalysis] = useState(true);
  const { colorVisionMode } = useAccessibility();

  // Teaching overlay for educational spectator experience
  const teaching = useTeachingOverlay();
  const handleTeachingTopic = useCallback(
    (topic: TeachingTopic) => {
      teaching.showTopic(topic);
    },
    [teaching]
  );
  const patternClassesForPlayer = (playerNumber: number) =>
    colorVisionMode === 'normal'
      ? ''
      : `${getPlayerIndicatorPatternClass(playerNumber)} text-black/30`;

  const currentPlayer = players.find((p) => p.playerNumber === currentPlayerNumber);
  const currentPlayerName = currentPlayer?.username || `Player ${currentPlayerNumber}`;
  const currentPlayerColors = getPlayerColors(currentPlayerNumber, colorVisionMode);

  const phaseDisplay = getPhaseDisplay(phase);
  const phaseInfo = Object.prototype.hasOwnProperty.call(PHASE_INFO, phase)
    ? PHASE_INFO[phase]
    : undefined;

  // Get recent moves for annotation display
  const recentMoves = moveHistory.slice(-5);

  // Build analysis for selected move
  const hasSelectedMove = selectedMoveIndex !== undefined && !!moveHistory[selectedMoveIndex];

  const evaluationForSelected =
    hasSelectedMove && selectedMoveIndex !== undefined
      ? evaluationHistory.find((e) => e.moveNumber === selectedMoveIndex + 1)
      : undefined;

  const prevEvaluationForSelected =
    hasSelectedMove && selectedMoveIndex !== undefined && selectedMoveIndex > 0
      ? evaluationHistory.find((e) => e.moveNumber === selectedMoveIndex)
      : undefined;

  const selectedAnalysis: MoveAnalysis | null =
    hasSelectedMove && selectedMoveIndex !== undefined
      ? {
          move: moveHistory[selectedMoveIndex],
          moveNumber: selectedMoveIndex + 1,
          playerNumber: moveHistory[selectedMoveIndex].player,
          ...(evaluationForSelected ? { evaluation: evaluationForSelected } : {}),
          ...(prevEvaluationForSelected ? { prevEvaluation: prevEvaluationForSelected } : {}),
        }
      : null;

  // Connection status styling
  const connectionStatusConfig = {
    connected: { color: 'text-emerald-400', bg: 'bg-emerald-500', label: 'Live' },
    connecting: { color: 'text-yellow-400', bg: 'bg-yellow-500', label: 'Connecting...' },
    reconnecting: { color: 'text-amber-400', bg: 'bg-amber-500', label: 'Reconnecting...' },
    disconnected: { color: 'text-red-400', bg: 'bg-red-500', label: 'Disconnected' },
  };
  const connConfig = Object.prototype.hasOwnProperty.call(connectionStatusConfig, connectionStatus)
    ? connectionStatusConfig[connectionStatus]
    : connectionStatusConfig.disconnected;

  const choiceTimeRemaining =
    typeof activeChoice?.timeRemaining === 'number' && Number.isFinite(activeChoice.timeRemaining)
      ? Math.max(0, activeChoice.timeRemaining)
      : undefined;

  // Active choice player info
  const choicePlayer = activeChoice
    ? players.find((p) => p.playerNumber === activeChoice.playerNumber)
    : null;
  const choicePlayerColors = activeChoice
    ? getPlayerColors(activeChoice.playerNumber, colorVisionMode)
    : null;
  const choiceDisplay = activeChoice ? getChoiceDisplay(activeChoice.type) : null;

  return (
    <div className={`space-y-3 ${className}`} data-testid="spectator-hud">
      {/* Connection Status Banner (when not connected) */}
      {connectionStatus !== 'connected' && (
        <div
          className={`flex items-center justify-center gap-2 px-3 py-2 rounded-lg border ${
            connectionStatus === 'disconnected'
              ? 'border-red-500/40 bg-red-900/30'
              : 'border-amber-500/40 bg-amber-900/30'
          }`}
          role="status"
          aria-live="polite"
        >
          <span className={`w-2 h-2 rounded-full ${connConfig.bg} animate-pulse`} />
          <span className={`text-sm font-medium ${connConfig.color}`}>{connConfig.label}</span>
        </div>
      )}

      {/* Disconnected Players Banner */}
      {disconnectedPlayers.length > 0 && (
        <div
          className="border border-orange-500/40 rounded-lg bg-orange-900/30 p-2"
          role="status"
          aria-live="polite"
          data-testid="disconnected-players-banner"
        >
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-orange-500 animate-pulse" aria-hidden="true" />
            <span className="text-sm text-orange-200">
              {disconnectedPlayers.map((p) => p.username).join(', ')}{' '}
              {disconnectedPlayers.length === 1 ? 'has' : 'have'} disconnected
            </span>
          </div>
          <p className="text-xs text-orange-200/60 mt-1 ml-4">Waiting to reconnect...</p>
        </div>
      )}

      {/* Active Choice/Decision Banner */}
      {activeChoice && choiceDisplay && choicePlayerColors && (
        <div
          className="border border-amber-500/50 rounded-lg bg-amber-900/30 p-3 animate-pulse"
          role="status"
          aria-live="polite"
          data-testid="spectator-choice-banner"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span
                className={`w-3 h-3 rounded-full ${choicePlayerColors.ring} ${patternClassesForPlayer(
                  activeChoice.playerNumber
                )}`}
                aria-hidden="true"
              />
              <span className="text-sm font-semibold text-amber-100">
                {choicePlayer?.username ?? `Player ${activeChoice.playerNumber}`}
              </span>
              <span className="text-xs text-amber-200/70">is deciding:</span>
              <span className="text-sm font-medium text-amber-200">{choiceDisplay.label}</span>
            </div>
            {choiceTimeRemaining !== undefined && (
              <span
                className={`text-sm font-mono ${
                  choiceTimeRemaining <= 10 ? 'text-red-400' : 'text-amber-300'
                }`}
              >
                {choiceTimeRemaining}s
              </span>
            )}
          </div>
          <p className="text-xs text-amber-200/60 mt-1">{choiceDisplay.description}</p>
        </div>
      )}

      {/* Spectator Mode Header - Always visible indicator for spectators */}
      <div
        className="border border-purple-500/40 rounded-lg bg-purple-900/30 p-3"
        role="banner"
        aria-label="Spectator Mode - You are watching this game"
        data-testid="spectator-mode-banner"
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            {/* Live indicator dot */}
            {connectionStatus === 'connected' && (
              <span className="relative flex h-2 w-2" aria-hidden="true">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500" />
              </span>
            )}
            <svg
              xmlns="http://www.w3.org/2000/svg"
              viewBox="0 0 20 20"
              fill="currentColor"
              className="w-4 h-4 text-purple-300"
              aria-hidden="true"
            >
              <path d="M10 12.5a2.5 2.5 0 100-5 2.5 2.5 0 000 5z" />
              <path
                fillRule="evenodd"
                d="M.664 10.59a1.651 1.651 0 010-1.186A10.004 10.004 0 0110 3c4.257 0 7.893 2.66 9.336 6.41.147.381.146.804 0 1.186A10.004 10.004 0 0110 17c-4.257 0-7.893-2.66-9.336-6.41zM14 10a4 4 0 11-8 0 4 4 0 018 0z"
                clipRule="evenodd"
              />
            </svg>
            <span className="text-sm font-semibold text-purple-100">Spectator Mode</span>
          </div>
          <div className="flex items-center gap-3">
            {spectatorCount > 0 && (
              <span
                className="text-xs text-purple-200/70"
                aria-label={`${spectatorCount} ${spectatorCount === 1 ? 'viewer' : 'viewers'} watching`}
              >
                {spectatorCount} {spectatorCount === 1 ? 'viewer' : 'viewers'}
              </span>
            )}
          </div>
        </div>
        <p className="text-xs text-purple-200/60 mt-2">
          Moves are disabled while spectating. Use the teaching topics below to learn game
          mechanics.
        </p>
      </div>

      {/* Game Status */}
      <div className="border border-slate-700 rounded-lg bg-slate-900/70 p-3">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <span
              className={`px-2 py-1 rounded text-xs font-medium ${phaseDisplay.colorClass} text-white`}
            >
              {phaseDisplay.icon} {phaseDisplay.label}
            </span>
          </div>
          <div className="text-xs text-slate-400">
            Turn {turnNumber} • Move #{moveNumber}
          </div>
        </div>

        {/* Current Player Indicator */}
        <div className="flex items-center gap-2 p-2 rounded bg-slate-800/60 border border-slate-700">
          <span
            className={`w-3 h-3 rounded-full ${currentPlayerColors.ring} ${patternClassesForPlayer(
              currentPlayerNumber
            )}`}
            aria-hidden="true"
          />
          <span className="text-sm font-semibold text-slate-100">{currentPlayerName}</span>
          <span className="text-xs text-slate-400">is playing</span>
        </div>

        {/* Phase Hint for Spectators */}
        {phaseInfo?.spectatorHint && (
          <div className="mt-2 text-[11px] text-slate-400 italic">{phaseInfo.spectatorHint}</div>
        )}
      </div>

      {/* Player Standings */}
      <div className="border border-slate-700 rounded-lg bg-slate-900/70 p-3">
        <h3 className="text-xs font-semibold text-slate-400 mb-2">Players</h3>
        <div className="space-y-2">
          {players.map((player) => {
            const isCurrentPlayer = player.playerNumber === currentPlayerNumber;
            const colors = getPlayerColors(player.playerNumber, colorVisionMode);
            const ringsInHand = player.ringsInHand ?? 0;
            const eliminated = player.eliminatedRings ?? 0;
            const territory = player.territorySpaces ?? 0;

            return (
              <div
                key={player.id}
                className={`flex items-center justify-between p-2 rounded ${
                  isCurrentPlayer ? 'bg-blue-900/30 border border-blue-500/40' : 'bg-slate-800/40'
                }`}
              >
                <div className="flex items-center gap-2">
                  <span
                    className={`w-2.5 h-2.5 rounded-full ${colors.ring} ${patternClassesForPlayer(
                      player.playerNumber
                    )}`}
                    aria-hidden="true"
                  />
                  <span
                    className={`text-sm ${isCurrentPlayer ? 'font-semibold text-slate-100' : 'text-slate-300'}`}
                  >
                    {player.username || `Player ${player.playerNumber}`}
                  </span>
                  {player.type === 'ai' && (
                    <span className="text-[10px] px-1 py-0.5 rounded bg-slate-700 text-slate-400">
                      AI
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-3 text-[11px] text-slate-400">
                  <span title="Rings in hand">{ringsInHand} hand</span>
                  <span title="Rings eliminated" className="text-red-400/70">
                    {eliminated} cap
                  </span>
                  {territory > 0 && (
                    <span title="Territory spaces" className="text-emerald-400/70">
                      {territory} terr
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Victory Conditions Panel - Educational for spectators */}
      {showVictoryConditions && <VictoryConditionsPanel className="mt-3" />}

      {/* Teaching Topics - Quick access for spectators to learn game mechanics */}
      <div
        className="border border-slate-700 rounded-lg bg-slate-900/70 p-3"
        role="region"
        aria-label="Learn game mechanics"
        data-testid="spectator-teaching-topics"
      >
        <h3 className="text-xs font-semibold text-slate-400 mb-2">Learn Game Mechanics</h3>
        <TeachingTopicButtons onSelectTopic={handleTeachingTopic} />
      </div>

      {/* Analysis Toggle */}
      <button
        type="button"
        aria-expanded={showAnalysis}
        onClick={() => setShowAnalysis((prev) => !prev)}
        className="w-full flex items-center justify-between px-3 py-2 rounded-lg border border-slate-700 bg-slate-800/60 text-xs text-slate-300 hover:bg-slate-800 transition-colors"
      >
        <span className="font-medium">Analysis & Insights</span>
        <svg
          className={`w-4 h-4 transition-transform ${showAnalysis ? 'rotate-180' : ''}`}
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </button>

      {/* Analysis Section (Collapsible) */}
      {showAnalysis && (
        <div className="space-y-3">
          {/* Evaluation Graph */}
          {evaluationHistory.length > 0 && (
            <EvaluationGraph
              evaluationHistory={evaluationHistory}
              players={players}
              {...(selectedMoveIndex !== undefined ? { currentMoveIndex: selectedMoveIndex } : {})}
              {...(onMoveSelect ? { onMoveClick: onMoveSelect } : {})}
            />
          )}

          {/* Move Analysis Panel */}
          <MoveAnalysisPanel analysis={selectedAnalysis} players={players} />

          {/* Recent Moves with Annotations */}
          <div className="border border-slate-700 rounded-lg bg-slate-900/70 p-3">
            <h3 className="text-xs font-semibold text-slate-400 mb-2">Recent Moves</h3>
            <div className="space-y-1">
              {recentMoves.length === 0 ? (
                <div className="text-[11px] text-slate-500">No moves yet.</div>
              ) : (
                recentMoves.map((move, idx) => {
                  const actualIndex = moveHistory.length - recentMoves.length + idx;
                  const isSelected = selectedMoveIndex === actualIndex;
                  const colors = getPlayerColors(move.player, colorVisionMode);

                  return (
                    <button
                      key={actualIndex}
                      type="button"
                      onClick={() => onMoveSelect?.(actualIndex)}
                      className={`w-full flex items-center gap-2 px-2 py-1.5 rounded text-left text-[11px] transition-colors ${
                        isSelected
                          ? 'bg-blue-900/40 border border-blue-500/40'
                          : 'hover:bg-slate-800/60'
                      }`}
                    >
                      <span className="text-slate-500 w-6">#{actualIndex + 1}</span>
                      <span
                        className={`w-2 h-2 rounded-full ${colors.ring} ${patternClassesForPlayer(
                          move.player
                        )}`}
                        aria-hidden="true"
                      />
                      <span className="text-slate-300 flex-1">
                        {getMoveAnnotation(move, move.player)}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}

      {/* Teaching Overlay for game mechanics education */}
      {teaching.currentTopic && (
        <TeachingOverlay
          topic={teaching.currentTopic}
          isOpen={teaching.isOpen}
          onClose={teaching.hideTopic}
          position="center"
        />
      )}
    </div>
  );
}
