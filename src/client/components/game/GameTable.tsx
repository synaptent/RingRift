import type { CSSProperties, ReactNode } from 'react';
import type { HUDViewModel, PlayerViewModel } from '../../adapters/gameViewModels';
import { useAccessibility } from '../../contexts/AccessibilityContext';
import { useMorePress } from '../../hooks/useRematchPress';
import { pieceColors } from '../board/pieces';
import { PlayerPanel } from './PlayerPanel';

export interface GameTableProps {
  viewModel: HUDViewModel;
  /** The player whose panel sits nearest the person at the screen. */
  nearPlayer: number;
  board: ReactNode;
  guide: ReactNode;
  /** Everything a player rarely needs, below the near player's panel. */
  tools: ReactNode;
}

/**
 * Lays out a game: the board, everyone across the table above it, what to do
 * now, and the near player below. On a phone the four stack in that order so
 * that a whole turn fits on one screen; on a wide screen the board has the left
 * and the rest stands beside it.
 */
export function GameTable({ viewModel, nearPlayer, board, guide, tools }: GameTableProps) {
  const { players, victoryProgress, lpsTracking, lpsRoundsRequired, connectionStatus, moveNumber } =
    viewModel;
  const near = players.find((p) => p.playerNumber === nearPlayer) ?? players[0];
  const others = players.filter((p) => p !== near);
  const compact = players.length > 2;
  const { colorVisionMode } = useAccessibility();
  const morePress = useMorePress();
  const turn = pieceColors(
    players.find((p) => p.isCurrentPlayer)?.playerNumber ?? 1,
    colorVisionMode
  );

  // R171 needs both the minimum and more than everyone else together, the land target (R064) only
  // the minimum.
  // Count even players who left (R185), using the scores currently shown
  // so an animation cannot reveal the next claim early.
  const minimum = victoryProgress?.territory.threshold ?? 0;
  const landTarget = victoryProgress?.territory.alone;
  const total = players.reduce((sum, player) => sum + player.territorySpaces, 0);

  const panel = (player: PlayerViewModel) => (
    <PlayerPanel
      key={player.playerNumber}
      player={player}
      serverQuiet={viewModel.isConnectionStale}
      ringGoal={victoryProgress?.ringElimination.threshold ?? 0}
      pointsGoal={victoryProgress?.points?.threshold}
      territoryGoal={
        players.length > 2 && minimum > 0 && !landTarget && !player.departure
          ? Math.max(minimum, total - player.territorySpaces + 1)
          : minimum
      }
      compact={compact}
      aloneRounds={
        lpsTracking?.consecutiveExclusivePlayer === player.playerNumber
          ? { count: lpsTracking.consecutiveExclusiveRounds, goal: lpsRoundsRequired ?? 3 }
          : null
      }
    />
  );

  return (
    <div
      {...morePress}
      className="game-table"
      style={{ '--turn': turn.face, '--on-turn': turn.on } as CSSProperties}
      data-testid="game-hud"
      data-connection={connectionStatus}
      data-moves={moveNumber}
    >
      <div className="game-table-others grid gap-1.5 lg:gap-2">{others.map(panel)}</div>
      <div className="game-table-board-area">
        <div className="game-table-board">{board}</div>
      </div>
      <div className="game-table-guide">{guide}</div>
      <div className="game-table-near">{near && panel(near)}</div>
      <div className="game-table-tools">{tools}</div>
    </div>
  );
}
