import React from 'react';
import { BoardView, type MoveAnimationData } from '../BoardView';
import { VictoryConditionsPanel } from '../GameHUD';
import type { BoardState, BoardType, Position } from '../../../shared/types/game';
import type {
  BoardViewModel,
  BoardDecisionHighlightsViewModel,
} from '../../adapters/gameViewModels';

export interface BackendBoardSectionProps {
  /** Board type for rendering */
  boardType: BoardType;
  /** Board state for rendering */
  board: BoardState;
  /** Transformed view model for the board */
  viewModel: BoardViewModel;
  /** Selected cell position */
  selectedPosition: Position | undefined;
  /** Valid move target positions */
  validTargets: Position[];
  /** Whether user is a spectator (not a player) */
  isSpectator: boolean;
  /** Pending move animation */
  pendingAnimation: MoveAnimationData | undefined;
  /** Chain capture path for visualization */
  chainCapturePath: Position[] | undefined;
  /** Position key of cell currently shaking (invalid move feedback) */
  shakingCellKey: string | null;
  /** Pending ring placement for click-to-increment UI */
  pendingRingPlacement?: {
    positionKey: string;
    count: number;
    playerNumber: number;
    onConfirm: () => void;
    onCancel: () => void;
  } | null;
  turnStatus?: React.ReactNode;
  /** Whether to show movement grid overlay */
  showMovementGrid?: boolean;
  /** Whether to show coordinate labels (A-H, 1-8 for square boards) */
  showCoordinateLabels?: boolean;
  /** Whether to render square board ranks from bottom (1 at bottom) */
  squareRankFromBottom?: boolean;
  /** Whether to show line overlay visualization (debug) */
  showLineOverlays?: boolean;
  /** Whether to show territory region overlays (debug) */
  showTerritoryRegionOverlays?: boolean;
  /** Decision phase highlights (ring elimination, territory regions, capture direction, etc.) */
  decisionHighlights?: BoardDecisionHighlightsViewModel;

  // Decision phase status indicators
  /** Whether ring elimination choice is pending */
  isRingEliminationChoice?: boolean;
  /** Whether region order choice is pending */
  isRegionOrderChoice?: boolean;
  /** Whether chain capture continuation is active */
  isChainCaptureContinuationStep?: boolean;
  /** Board display subtitle (e.g., "Turn 5 • Active") */
  boardDisplaySubtitle?: string;
  /** Board display label (e.g., "8×8 Square") */
  boardDisplayLabel?: string;

  // Game state for info panel
  /** Current phase label */
  phaseLabel: string;
  /** Players list for display */
  players: Array<{
    playerNumber: number;
    username?: string;
    type: 'human' | 'ai';
  }>;
  /** Current player number */
  currentPlayerNumber: number;

  // Handlers
  onCellClick: (pos: Position) => void;
  onCellDoubleClick: (pos: Position) => void;
  onCellContextMenu: (pos: Position) => void;
  /** Long-press handler for touch devices (typically same as context menu) */
  onCellLongPress?: (pos: Position) => void;
  onAnimationComplete: () => void;
  onShowBoardControls: () => void;
}

// Player type styling
const PLAYER_TYPE_STYLES = {
  human: 'bg-emerald-900/40 text-emerald-200 border-emerald-700/50',
  ai: 'bg-sky-900/40 text-sky-200 border-sky-700/50',
};

/**
 * BackendBoardSection - Extracted board area component for the backend game host.
 *
 * Contains:
 * - Board header with phase indicator and help button
 * - BoardView rendering with all interaction handlers
 * - Board info panel with player indicators
 *
 * Updated to match sandbox styling for visual consistency.
 */
export const BackendBoardSection: React.FC<BackendBoardSectionProps> = ({
  boardType,
  board,
  viewModel,
  selectedPosition,
  validTargets,
  isSpectator,
  pendingAnimation,
  chainCapturePath,
  shakingCellKey,
  pendingRingPlacement,
  turnStatus,
  showMovementGrid = false,
  showCoordinateLabels = false,
  squareRankFromBottom = false,
  showLineOverlays = false,
  showTerritoryRegionOverlays = false,
  decisionHighlights,
  isRingEliminationChoice = false,
  isRegionOrderChoice = false,
  isChainCaptureContinuationStep = false,
  boardDisplaySubtitle,
  boardDisplayLabel,
  phaseLabel,
  players,
  currentPlayerNumber,
  onCellClick,
  onCellDoubleClick,
  onCellContextMenu,
  onCellLongPress,
  onAnimationComplete,
  onShowBoardControls,
}) => {
  return (
    <section className="min-w-0 flex-1">
      {/* Size the board to the free column after the sidebar, including on mobile. */}
      <div className="grid grid-cols-1 gap-2">
        {/* Board header with title, phase, and help */}
        <div className="p-2 sm:p-2.5 rounded-xl border border-slate-700 bg-slate-900/70 shadow-lg overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-1.5 sm:gap-2">
            <h1 className="text-sm sm:text-base font-bold text-white">
              <span className="text-[8px] sm:text-[9px] text-slate-400 font-medium">Game</span>
              <span className="mx-1.5 text-slate-600">–</span>
              {boardDisplayLabel}
            </h1>
            <div className="flex items-center gap-3">
              <span className="text-xs text-slate-400">Phase:</span>
              <span className="px-2 py-1 text-xs font-medium rounded-lg bg-slate-800/80 border border-slate-600 text-slate-200">
                {phaseLabel}
              </span>
              <button
                type="button"
                aria-label="Show board controls"
                onClick={onShowBoardControls}
                className="h-8 w-8 rounded-full border border-slate-600 text-[11px] leading-none text-slate-200 hover:bg-slate-800/80 transition"
                title="Keyboard shortcuts"
              >
                ?
              </button>
            </div>
          </div>
          {turnStatus}
        </div>

        {/* Board view - extra vertical padding for sq8 boards */}
        <div
          className="min-w-0 flex justify-center overflow-clip"
          style={boardType === 'square8' ? { paddingTop: 10, paddingBottom: 10 } : undefined}
        >
          <BoardView
            fitParent
            boardType={boardType}
            board={board}
            viewModel={viewModel}
            selectedPosition={selectedPosition}
            validTargets={Array.isArray(validTargets) ? validTargets : []}
            onCellClick={onCellClick}
            onCellDoubleClick={onCellDoubleClick}
            onCellContextMenu={onCellContextMenu}
            onCellLongPress={onCellLongPress}
            isSpectator={isSpectator}
            pendingAnimation={pendingAnimation}
            onAnimationComplete={onAnimationComplete}
            chainCapturePath={chainCapturePath}
            shakingCellKey={shakingCellKey}
            pendingRingPlacement={pendingRingPlacement}
            showMovementGrid={showMovementGrid}
            showCoordinateLabels={showCoordinateLabels}
            squareRankFromBottom={squareRankFromBottom}
            showLineOverlays={showLineOverlays}
            showTerritoryRegionOverlays={showTerritoryRegionOverlays}
            decisionHighlights={decisionHighlights}
            onShowKeyboardHelp={onShowBoardControls}
            onClearSelection={pendingRingPlacement?.onCancel}
            scaleAdjustment={boardType === 'square8' ? 0.8 : 1.0}
          />
        </div>

        {!isSpectator && pendingRingPlacement && (
          <div
            className="space-y-2 rounded-xl border border-emerald-700 bg-slate-900 p-3 text-sm text-slate-100"
            data-testid="placement-preview"
          >
            <p aria-live="polite" className="text-xs">
              {pendingRingPlacement.count === 1
                ? '1 ring selected.'
                : pendingRingPlacement.count + ' rings selected.'}{' '}
              Choose a landing to place and move, or select the stack again to change the count.
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                className="min-h-11 rounded-lg bg-emerald-300 px-3 font-semibold text-slate-950 hover:bg-emerald-200"
                onClick={pendingRingPlacement.onConfirm}
              >
                Place {pendingRingPlacement.count}{' '}
                {pendingRingPlacement.count === 1 ? 'ring' : 'rings'}
              </button>
              <button
                type="button"
                className="min-h-11 rounded-lg border border-slate-500 px-3 hover:bg-slate-800"
                onClick={pendingRingPlacement.onCancel}
              >
                Cancel
              </button>
            </div>
          </div>
        )}
        {/* Board info panel with status chips and player chips */}
        <section className="p-3 rounded-2xl border border-slate-700 bg-slate-900/70 shadow-lg flex flex-col gap-2 text-xs text-slate-200 overflow-x-auto">
          {/* Status chips row */}
          <div className="flex flex-wrap items-center gap-2">
            {(() => {
              let primarySubtitleText = boardDisplaySubtitle || `Phase: ${phaseLabel}`;
              let primarySubtitleClass =
                'px-2 py-1 rounded-full bg-slate-800/80 border border-slate-600';

              if (!isSpectator && isRingEliminationChoice) {
                primarySubtitleText =
                  '⚠️ SELF-ELIMINATION REQUIRED – Select stack cap to eliminate';
                primarySubtitleClass =
                  'px-2 py-1 rounded-full bg-amber-500 text-slate-950 font-semibold border border-amber-300 shadow-lg shadow-amber-500/50 animate-pulse';
              } else if (!isSpectator && isRegionOrderChoice) {
                primarySubtitleText = 'Territory claimed – choose region to process';
                primarySubtitleClass =
                  'px-2 py-1 rounded-full bg-amber-500 text-slate-950 font-semibold border border-amber-300 shadow-sm shadow-amber-500/40';
              } else if (!isSpectator && isChainCaptureContinuationStep) {
                primarySubtitleText = 'Continue Chain Capture';
                primarySubtitleClass =
                  'px-2 py-1 rounded-full bg-amber-500 text-slate-950 font-semibold border border-amber-300 shadow-sm shadow-amber-500/40';
              }

              return <span className={primarySubtitleClass}>{primarySubtitleText}</span>;
            })()}
            {(() => {
              const humanCount = players.filter((p) => p.type === 'human').length;
              const aiCount = players.filter((p) => p.type === 'ai').length;
              return (
                <span className="px-2 py-1 rounded-full bg-slate-800/80 border border-slate-600">
                  Players: {players.length} ({humanCount} human, {aiCount} AI)
                </span>
              );
            })()}
            <span className="px-2 py-1 rounded-full bg-slate-800/80 border border-slate-600 min-w-[10rem] inline-flex justify-center text-center">
              Phase: {phaseLabel}
            </span>
          </div>
          {/* Player chips row */}
          <div className="flex flex-wrap gap-2">
            {players.map((player) => {
              const isCurrent = player.playerNumber === currentPlayerNumber;
              const typeStyle =
                player.type === 'ai' ? PLAYER_TYPE_STYLES.ai : PLAYER_TYPE_STYLES.human;
              const trimmedUsername =
                typeof player.username === 'string' ? player.username.trim() : '';
              const nameLabel = trimmedUsername || `Player ${player.playerNumber}`;
              const typeLabel = player.type === 'ai' ? 'AI' : 'Human';

              return (
                <span
                  key={player.playerNumber}
                  className={`min-w-0 break-words px-3 py-1 rounded-full border transition ${
                    isCurrent ? 'border-white text-white bg-white/15 font-medium' : typeStyle
                  }`}
                >
                  P{player.playerNumber} • {nameLabel} ({typeLabel})
                </span>
              );
            })}
          </div>
        </section>

        {/* Victory Conditions - placed below game info panel */}
        <VictoryConditionsPanel className="" />
      </div>
    </section>
  );
};

export default BackendBoardSection;
