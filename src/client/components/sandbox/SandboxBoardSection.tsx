import React from 'react';
import { replayPassHighlights, reviewStepHighlights } from '../../adapters/decisionHistory';
import { BoardView, type MoveAnimationData } from '../BoardView';
import type { BoardClaim, BoardDeparture } from '../../utils/boardPlayback';
import type { PathStep } from '../board/geometry';
import type { StackDrag } from '../board/useStackDrag';
import type { RingToLeave } from '../../hooks/useRingToLeave';
import {
  isSquareBoard,
  type Move,
  type BoardState,
  type Position,
} from '../../../shared/types/game';
import type {
  BoardViewModel,
  BoardDecisionHighlightsViewModel,
} from '../../adapters/gameViewModels';

export interface SandboxBoardSectionProps {
  boardState: BoardState;
  liveSession?: object;
  /** A hold must end when the turn passes, even if the game stays open. */
  currentPlayerNumber?: number;
  boardViewModel: BoardViewModel;
  selectedPosition: Position | undefined;
  validTargets: Position[];
  /** Replays only show the board, so nothing on it can be pressed. */
  isInReplayMode: boolean;
  /** The sandbox history slider shows snapshots without move animations. */
  isViewingHistory?: boolean;
  pendingAnimation: MoveAnimationData | null;
  replayAnimation: MoveAnimationData | null;
  /** The recorded action stays selected after the board clears the animation. */
  replayMove?: Move | undefined;
  /** Only the moves through the current replay step. */
  replayMoves?: readonly Move[] | undefined;
  /** What the live game shows happening besides a move. */
  claim?: BoardClaim | undefined;
  leaving?: BoardDeparture | undefined;
  chainCapturePath: PathStep[] | undefined;
  /** The space that shakes because the last press did nothing. */
  shakingCellKey: string | null;
  overlays: {
    showMovementGrid: boolean;
    showLineOverlays: boolean;
    showTerritoryOverlays: boolean;
  };
  decisionHighlights?: BoardDecisionHighlightsViewModel | undefined;
  onCellClick: (pos: Position) => void;
  /** What the chosen stack will leave behind, when it has a choice. */
  ringToLeave?: RingToLeave | undefined;
  /** Left out whenever pressing a stack does not pick it up. */
  stackDrag?: StackDrag | undefined;
  onCellDoubleClick: ((pos: Position) => void) | undefined;
  onCellContextMenu: (pos: Position) => void;
  /** Long press on a touch screen, usually the same as the context menu. */
  onCellLongPress?: (pos: Position) => void;
  /** Escape puts a picked stack back. Left out when there is nothing to put back. */
  onClearSelection?: (() => void) | undefined;
  onAnimationComplete: () => void;
  onReplayAnimationComplete: () => void;
  onShowBoardControls: () => void;
}

/** The board of a game that runs in this browser, live or as a replay. */
export const SandboxBoardSection: React.FC<SandboxBoardSectionProps> = ({
  boardState,
  liveSession,
  currentPlayerNumber,
  boardViewModel,
  selectedPosition,
  validTargets,
  isInReplayMode,
  isViewingHistory = false,
  pendingAnimation,
  replayAnimation,
  replayMove,
  replayMoves,
  claim,
  leaving,
  chainCapturePath,
  shakingCellKey,
  overlays,
  decisionHighlights,
  onCellClick,
  ringToLeave,
  stackDrag,
  onCellDoubleClick,
  onCellContextMenu,
  onCellLongPress,
  onClearSelection,
  onAnimationComplete,
  onReplayAnimationComplete,
  onShowBoardControls,
}) => {
  const square = isSquareBoard(boardState.type);
  const mode = isViewingHistory ? 'history' : isInReplayMode ? 'replay' : 'live';
  const live = mode === 'live';
  const animation = live ? pendingAnimation : isViewingHistory ? null : replayAnimation;
  // The movement trace alone doesn't show a jumped cell, the stack that
  // paid for recovery, or which part of a line was scored.
  const recorded =
    !live &&
    // History has no animated trace, even on an ordinary move.
    ((isViewingHistory &&
      (replayMove?.type === 'move_stack' || replayMove?.type === 'place_ring')) ||
      replayMove?.type === 'process_line' ||
      replayMove?.type === 'choose_line_option' ||
      replayMove?.type === 'choose_territory_option' ||
      replayMove?.type === 'overtaking_capture' ||
      replayMove?.type === 'continue_capture_segment' ||
      replayMove?.type === 'recovery_slide' ||
      replayMove?.type === 'eliminate_rings_from_stack' ||
      replayMove?.type === 'forced_elimination')
      ? reviewStepHighlights(replayMove, boardState.type, boardState.edges === 'joined')
      : isInReplayMode && !isViewingHistory && replayMoves
        ? replayPassHighlights(replayMoves, boardState)
        : undefined;
  return (
    <div className="flex min-w-0 justify-center overflow-clip">
      <BoardView
        boardType={boardState.type}
        board={boardState}
        traceMode={mode}
        liveSession={liveSession}
        touchKey={
          live && currentPlayerNumber !== undefined ? () => String(currentPlayerNumber) : undefined
        }
        // Leave the live game's marks off the board during review.
        {...(live && { viewModel: boardViewModel })}
        {...(live && chainCapturePath && { chainCapturePath })}
        {...(live && decisionHighlights && { decisionHighlights })}
        {...(recorded && { decisionHighlights: recorded })}
        selectedPosition={live ? selectedPosition : undefined}
        validTargets={live ? validTargets : []}
        onCellClick={live ? onCellClick : undefined}
        ringToLeave={live ? ringToLeave : undefined}
        stackDrag={live ? stackDrag : undefined}
        onCellDoubleClick={live ? onCellDoubleClick : undefined}
        onCellContextMenu={live ? onCellContextMenu : undefined}
        onCellLongPress={live ? onCellLongPress : undefined}
        onClearSelection={live ? onClearSelection : undefined}
        onShowKeyboardHelp={onShowBoardControls}
        showMovementGrid={overlays.showMovementGrid}
        showCoordinateLabels={square}
        squareRankFromBottom={square}
        showLineOverlays={overlays.showLineOverlays}
        showTerritoryRegionOverlays={overlays.showTerritoryOverlays}
        pendingAnimation={animation ?? undefined}
        claim={live ? claim : undefined}
        leaving={live ? leaving : undefined}
        onAnimationComplete={live ? onAnimationComplete : onReplayAnimationComplete}
        shakingCellKey={live ? shakingCellKey : null}
      />
    </div>
  );
};

export default SandboxBoardSection;
