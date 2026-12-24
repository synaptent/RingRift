import React from 'react';
import { BoardView, type MoveAnimationData } from '../BoardView';
import type { BoardClaim, BoardDeparture } from '../../utils/boardPlayback';
import type { StackDrag } from '../board/useStackDrag';
import type { BoardState, Position } from '../../../shared/types/game';
import type {
  BoardViewModel,
  BoardDecisionHighlightsViewModel,
} from '../../adapters/gameViewModels';

export interface SandboxBoardSectionProps {
  boardState: BoardState;
  boardViewModel: BoardViewModel;
  selectedPosition: Position | undefined;
  validTargets: Position[];
  /** Replays only show the board, so nothing on it can be pressed. */
  isInReplayMode: boolean;
  pendingAnimation: MoveAnimationData | null;
  replayAnimation: MoveAnimationData | null;
  /** What the live game shows happening besides a move. */
  claim?: BoardClaim | undefined;
  leaving?: BoardDeparture | undefined;
  chainCapturePath: Position[] | undefined;
  /** The space that shakes because the last press did nothing. */
  shakingCellKey: string | null;
  overlays: {
    showMovementGrid: boolean;
    showLineOverlays: boolean;
    showTerritoryOverlays: boolean;
  };
  decisionHighlights?: BoardDecisionHighlightsViewModel | undefined;
  onCellClick: (pos: Position) => void;
  /** Left out whenever pressing a stack does not pick it up. */
  stackDrag?: StackDrag | undefined;
  onCellDoubleClick: (pos: Position) => void;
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
  boardViewModel,
  selectedPosition,
  validTargets,
  isInReplayMode,
  pendingAnimation,
  replayAnimation,
  claim,
  leaving,
  chainCapturePath,
  shakingCellKey,
  overlays,
  decisionHighlights,
  onCellClick,
  stackDrag,
  onCellDoubleClick,
  onCellContextMenu,
  onCellLongPress,
  onClearSelection,
  onAnimationComplete,
  onReplayAnimationComplete,
  onShowBoardControls,
}) => {
  const square = boardState.type === 'square8' || boardState.type === 'square19';
  const live = !isInReplayMode;
  return (
    <div className="flex min-w-0 justify-center overflow-clip">
      <BoardView
        boardType={boardState.type}
        board={boardState}
        // It also holds the live game's marks, and a replay's position needs no more than the board.
        viewModel={live ? boardViewModel : undefined}
        selectedPosition={live ? selectedPosition : undefined}
        validTargets={live ? validTargets : []}
        onCellClick={live ? onCellClick : undefined}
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
        pendingAnimation={(live ? pendingAnimation : replayAnimation) ?? undefined}
        claim={live ? claim : undefined}
        leaving={live ? leaving : undefined}
        onAnimationComplete={live ? onAnimationComplete : onReplayAnimationComplete}
        chainCapturePath={live ? chainCapturePath : undefined}
        shakingCellKey={live ? shakingCellKey : null}
        decisionHighlights={live ? decisionHighlights : undefined}
      />
    </div>
  );
};

export default SandboxBoardSection;
