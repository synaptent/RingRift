import { isSquareBoard, type GameResult, type GameState } from '../../../shared/types/game';
import { usesLandTarget } from '../../../shared/engine/core';
import { countsRealMoves } from '../../../shared/engine/realMoves';
import type { PositionEvaluationPayload } from '../../../shared/types/websocket';
import type { EventLogViewModel } from '../../adapters/gameViewModels';
import { liveHistoryRevision } from '../../utils/replayRead';
import { EvaluationPanel } from '../EvaluationPanel';
import { GameEventLog } from '../GameEventLog';
import { GameHistoryPanel } from '../GameHistoryPanel';
import { MoveHistory } from '../MoveHistory';
import { MorePanel, MoreSection } from '../game/MorePanel';
import { OptionList, type Option } from '../game/OptionList';
import { WaysToWin } from '../game/WaysToWin';

export interface BackendGameToolsProps {
  open: boolean;
  onToggle: (open: boolean) => void;
  gameId: string;
  viewerId?: string | undefined;
  gameState: GameState;
  victoryState: GameResult | null;
  ringGoal: number | undefined;
  pointsGoal: number | undefined;
  territoryGoal: number | undefined;
  boardOptions: Option[];
  eventLog: EventLogViewModel;
  showTechnicalNotes: boolean;
  onToggleTechnicalNotes: (show: boolean) => void;
  /** The computer's view of the game, for people who watch and after the game. */
  evaluationHistory: PositionEvaluationPayload['data'][] | null;
}

/** What a player of an online game rarely needs during a turn. */
export function BackendGameTools({
  open,
  onToggle,
  gameId,
  viewerId,
  gameState,
  victoryState,
  ringGoal,
  pointsGoal,
  territoryGoal,
  boardOptions,
  eventLog,
  showTechnicalNotes,
  onToggleTechnicalNotes,
  evaluationHistory,
}: BackendGameToolsProps) {
  const { boardType, moveHistory, players } = gameState;
  return (
    <MorePanel open={open} onToggle={onToggle} testId="backend-advanced-sidebar-panels">
      <MoreSection title="Three ways to win">
        <WaysToWin
          ringGoal={ringGoal}
          pointsGoal={pointsGoal}
          territoryGoal={territoryGoal}
          territoryAlone={usesLandTarget(gameState)}
          realMovesOnly={countsRealMoves(gameState)}
        />
      </MoreSection>

      {evaluationHistory && (
        <EvaluationPanel evaluationHistory={evaluationHistory} players={players} />
      )}

      <div className="grid gap-3">
        <MoveHistory
          moves={moveHistory}
          boardType={boardType}
          currentMoveIndex={moveHistory.length - 1}
          notationOptions={{
            squareRankFromBottom: isSquareBoard(boardType),
          }}
        />
        <GameEventLog viewModel={eventLog} />
        <OptionList
          options={[
            {
              label: 'Include technical notes',
              checked: showTechnicalNotes,
              onChange: onToggleTechnicalNotes,
            },
          ]}
        />
        <GameHistoryPanel
          viewerId={viewerId}
          gameId={gameId}
          boardType={boardType}
          historyRevision={liveHistoryRevision(gameState, victoryState)}
          roomState={gameState}
          roomReason={victoryState?.reason}
          roomScore={victoryState?.finalScore}
          roomWinner={victoryState ? (victoryState.winner ?? null) : gameState.winner}
          defaultCollapsed
          onError={(error) => console.warn('Failed to load game history:', error.message)}
        />
      </div>

      <MoreSection title="On the board">
        <OptionList options={boardOptions} />
      </MoreSection>
    </MorePanel>
  );
}
