import { usePositionAction } from '../../hooks/usePositionAction';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import React from 'react';
import { ReplayPanel } from '../ReplayPanel';
import { HistoryPlaybackPanel } from '../HistoryPlaybackPanel';
import { MoveHistory } from '../MoveHistory';
import { GameEventLog } from '../GameEventLog';
import { SandboxDevTools } from '../SandboxDevTools';
import { MorePanel, MoreSection } from '../game/MorePanel';
import { OptionList, type Option } from '../game/OptionList';
import { WaysToWin } from '../game/WaysToWin';
import { Button } from '../ui/Button';
import { GameSyncService } from '../../services/GameSyncService';
import { getReplayService } from '../../services/ReplayService';
import { BEST_OF_TWO } from '../../utils/aiLevels';
import { usesLandTarget } from '../../../shared/engine/core';
import { countsRealMoves } from '../../../shared/engine/realMoves';
import { isKeptOutOfSaves } from '../../../shared/engine/standardRules';
import type { MoveNotationOptions } from '../../../shared/engine/notation';
import { isSquareBoard, type GameState } from '../../../shared/types/game';
import type { EventLogViewModel } from '../../adapters/gameViewModels';
import type { LocalConfig } from '../../contexts/SandboxContext';
import type { GameSaveStatus } from '../../hooks/useSandboxPersistence';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import type { MoveAnimationData } from '../BoardView';
import type { PositionEvaluationPayload } from '../../../shared/types/websocket';

export type SaveStatus = GameSaveStatus;

export interface SyncState {
  status: 'idle' | 'syncing' | 'offline' | 'error';
  lastSyncAt?: Date;
  nextRetryAt?: number | null;
  error?: string;
}

export interface SandboxGameToolsProps {
  /** Live practice session, even while another game is on the board. */
  gameState: GameState | null;
  /** A recording without rules options uses the standard rules. */
  reviewPosition?: GameState | null;
  /** Game configuration */
  config: LocalConfig;
  /** Board state for move history notation */
  boardState: { type: string; size?: number } | null;
  /** Whether user is logged in */
  isLoggedIn: boolean;
  /** Whether beginner mode is active */
  isBeginnerMode: boolean;
  /** Whether developer tools are enabled */
  developerToolsEnabled: boolean;
  /** What players call this board */
  boardName: string;
  /** What each way to win takes in this game */
  ringGoal?: number | undefined;
  pointsGoal?: number | undefined;
  territoryGoal?: number | undefined;

  // Overlay visibility
  overlays: {
    showMovementGrid: boolean;
    showValidTargets: boolean;
    showLineOverlays: boolean;
    showTerritoryOverlays: boolean;
  };

  // Replay state
  /** Whether in replay mode */
  isInReplayMode: boolean;
  /** Whether viewing history */
  isViewingHistory: boolean;
  /** Current history view index */
  historyViewIndex: number;
  /** Whether history snapshots are available */
  hasHistorySnapshots: boolean;

  // Sidebar panel state
  /** Whether advanced panels are shown */
  showAdvancedSidebarPanels: boolean;

  // Recording state
  /** Whether auto-save is enabled */
  autoSaveGames: boolean;
  /** Current save status */
  gameSaveStatus: SaveStatus;
  /** Number of pending local games */
  pendingLocalGames: number;
  /** Sync state */
  syncState: SyncState | null;

  // AI tracking state
  /** AI ladder health data */
  aiLadderHealth: Record<string, unknown> | null;
  /** AI ladder health error */
  aiLadderHealthError: string | null;
  /** AI ladder health loading state */
  aiLadderHealthLoading: boolean;

  // Evaluation state
  /** Evaluation history */
  evaluationHistory: PositionEvaluationPayload['data'][];
  /** Evaluation error */
  evaluationError: string | null;
  /** Whether evaluation is in progress */
  isEvaluating: boolean;

  // Event log
  /** Event log view model */
  eventLogViewModel: EventLogViewModel;

  // Sandbox engine reference (for dev tools)
  sandboxEngine: ClientSandboxEngine | null;

  // Handlers - Replay/History
  onReviewRequest?: (action?: 'play') => void;
  positionDialogOpen?: boolean;
  onReplayStateChange: (state: GameState | null) => void;
  onReplayModeChange: (mode: boolean) => void;
  onReplayAnimationChange: (animation: MoveAnimationData | null) => void;
  onForkFromReplay: (state: GameState) => void;
  forkRef?: React.Ref<HTMLButtonElement>;
  onHistoryIndexChange: (index: number) => void;
  onExitHistoryView: () => void;
  onPointerReturn?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  historyControl?: HTMLElement | null;
  onPointerPlay?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onEnterHistoryView: () => void;

  // Handlers - Overlay toggles
  onToggleMovementGrid: (show: boolean) => void;
  onToggleValidTargets: (show: boolean) => void;
  onToggleLineOverlays?: (show: boolean) => void;
  onToggleTerritoryOverlays?: (show: boolean) => void;

  // Handlers - Sidebar panel toggle
  onAdvancedPanelsToggle: (show: boolean) => void;

  // Handlers - Recording toggle
  onToggleAutoSave: (enabled: boolean) => void;
  onRetryGuestSave?: (() => void) | undefined;

  // Handlers - AI tracking
  onRefreshLadderHealth: () => void;
  onCopyLadderHealth: () => void;

  // Handlers - Diagnostics
  onCopyAiTrace: () => void;
  onCopyAiMeta: () => void;
  onExportScenario: () => void;
  onCopyTestFixture: () => void;

  // Handlers - Evaluation
  onRequestEvaluation: () => void;

  // Handlers - Saved positions
  showLatestPosition?: (() => void) | undefined;
  onSaveState: () => void;
  onLoadScenario: () => void;
  onDeveloperMode: (on: boolean) => void;
}

/**
 * What a player of a game in this browser rarely needs: the ways to win, the
 * moves so far, display settings, saving, replays and the developer tools.
 */
export const SandboxGameTools: React.FC<SandboxGameToolsProps> = ({
  gameState,
  reviewPosition,
  config,
  boardState,
  isLoggedIn,
  isBeginnerMode,
  developerToolsEnabled,
  boardName,
  ringGoal,
  pointsGoal,
  territoryGoal,
  overlays,
  isInReplayMode,
  isViewingHistory,
  historyViewIndex,
  hasHistorySnapshots,
  showAdvancedSidebarPanels,
  autoSaveGames,
  gameSaveStatus,
  pendingLocalGames,
  syncState,
  aiLadderHealth,
  aiLadderHealthError,
  aiLadderHealthLoading,
  evaluationHistory,
  evaluationError,
  isEvaluating,
  eventLogViewModel,
  sandboxEngine,
  onReviewRequest,
  positionDialogOpen = false,
  onReplayStateChange,
  onReplayModeChange,
  onReplayAnimationChange,
  onForkFromReplay,
  forkRef,
  onHistoryIndexChange,
  onExitHistoryView,
  onPointerReturn,
  historyControl,
  onPointerPlay,
  onEnterHistoryView,
  onToggleMovementGrid,
  onToggleValidTargets,
  onToggleLineOverlays,
  onToggleTerritoryOverlays,
  onAdvancedPanelsToggle,
  onToggleAutoSave,
  onRetryGuestSave,
  onRefreshLadderHealth,
  onCopyLadderHealth,
  onCopyAiTrace,
  onCopyAiMeta,
  onExportScenario,
  onCopyTestFixture,
  onRequestEvaluation,
  showLatestPosition,
  onSaveState,
  onLoadScenario,
  onDeveloperMode,
}) => {
  const rulesState = reviewPosition ?? gameState;
  // MorePanel only mounts its children while open. Avoid initializing the
  // replay client for hidden controls. This does not gate background saving.
  const panelOpen = showAdvancedSidebarPanels || isInReplayMode;
  const syncAvailable = panelOpen && isLoggedIn && getReplayService().isConfigured();
  // A failed first read can leave the count at its initial zero.
  const showSync = syncAvailable && (pendingLocalGames > 0 || syncState?.status === 'error');
  const retryHelpId = React.useId();
  const pausePlayback = React.useRef<(() => void) | null>(null);
  const pauseReplay = React.useRef<(() => void) | null>(null);
  const saveAction = usePositionAction(
    isInReplayMode ? (reviewPosition ?? null) : isViewingHistory ? historyViewIndex : 'live',
    () => (isInReplayMode ? pauseReplay : pausePlayback).current?.(),
    () => {
      // A moving stack can be between spaces. Save only a real board.
      showLatestPosition?.();
      onSaveState();
    }
  );
  const historyRegion = React.useRef<HTMLDivElement>(null);
  const syncFailed = showSync && syncState?.status === 'error';
  const retryAt = syncFailed ? syncState.nextRetryAt : null;
  const [now, setNow] = React.useState(Date.now);
  const waiting = retryAt != null && now < retryAt;

  // Refresh the button once when manual sync becomes available. Only the
  // service decides when to run an automatic upload.
  React.useEffect(() => {
    if (!waiting) return;
    const timer = window.setTimeout(() => setNow(Date.now()), Math.max(0, retryAt - Date.now()));
    return () => window.clearTimeout(timer);
  }, [waiting, retryAt, now]);

  // Say where this game runs and what leaves the browser.
  const humanSeatCount =
    gameState?.players.filter((p) => p.type === 'human').length ??
    config.playerTypes.slice(0, config.numPlayers).filter((t) => t === 'human').length;
  const aiSeatCount = (gameState?.players.length ?? config.numPlayers) - humanSeatCount;
  // The sandbox's debug switch also enables diagnostics. A display preference
  // must never opt a player into evaluation requests or change the legal moves.
  const [beginnerView, setBeginnerView] = React.useState(isBeginnerMode);
  const offerBeginnerView =
    !isInReplayMode &&
    !isViewingHistory &&
    gameState?.gameStatus === 'active' &&
    gameState.boardType === 'hex8' &&
    gameState.players.length === 2 &&
    humanSeatCount > 0;
  // Match useSandboxPersistence without turning off saving for the next game.
  const unrecorded = !isInReplayMode && gameSaveStatus === 'unrecorded';
  const savingUnavailable =
    !isInReplayMode && isKeptOutOfSaves(gameState?.boardType, gameState?.rulesOptions);
  const sandboxModeNotes = isInReplayMode
    ? ['This is a replay. Use the playback controls to step through it.']
    : [
        `${boardName} with ${humanSeatCount} ${humanSeatCount === 1 ? 'person' : 'people'} and ${aiSeatCount} ${aiSeatCount === 1 ? 'computer' : 'computers'}.`,
        'This game runs in your browser.',
      ];
  if (!isInReplayMode) {
    // A browser-hosted board can use a different opponent for each seat.
    // Only a live profile confirms that a seat switched to local play.
    const serviceSeats: string[] = [];
    if (gameState?.players.some((player) => player.username === BEST_OF_TWO)) {
      sandboxModeNotes.push(`${BEST_OF_TWO} chooses its moves in your browser.`);
    }
    for (const player of gameState?.players ?? []) {
      if (player.type !== 'ai' || player.username === BEST_OF_TWO) continue;
      const seat = `player ${player.playerNumber}`;
      if (player.aiProfile?.mode === 'local_heuristic') {
        sandboxModeNotes.push(
          `The computer in seat ${player.playerNumber} is the weaker one that runs in your browser.`
        );
      } else {
        serviceSeats.push(seat);
      }
    }
    if (serviceSeats.length) {
      sandboxModeNotes.push(
        `The game sends positions to our server to choose moves for ${serviceSeats.join(', ')}.`
      );
    }
    if (savingUnavailable || unrecorded || !autoSaveGames) {
      if (savingUnavailable)
        sandboxModeNotes.push('Automatic saving is unavailable for this board setup.');
      else if (unrecorded)
        sandboxModeNotes.push('Automatic saving only applies to games recorded from the start.');
      else sandboxModeNotes.push('Automatic saving is off.');
      if (syncAvailable && pendingLocalGames > 0) {
        sandboxModeNotes.push('Earlier recordings may still sync to the replay server.');
      }
    } else {
      // Signing in during a guest game does not change where it is saved.
      sandboxModeNotes.push('Automatic saving is on.');
      if (isLoggedIn) {
        sandboxModeNotes.push(
          syncAvailable
            ? 'Recordings can sync to the replay server when you’re signed in to the account you played with.'
            : 'Replay sync is unavailable. Recordings stay in this browser.'
        );
      }
      sandboxModeNotes.push('Guest recordings stay in this browser.');
    }
  }

  // Derive move history notation options
  const notationOptions = ((): MoveNotationOptions | undefined => {
    if (!gameState) return undefined;
    if (isSquareBoard(gameState.boardType)) {
      const size = boardState?.size ?? 0;
      return {
        boardType: gameState.boardType,
        ...(size > 0 ? { boardSizeOverride: size } : {}),
        squareRankFromBottom: true,
      };
    }
    return undefined;
  })();

  const display: Option[] = [
    {
      label: 'Mark the spaces I can use',
      checked: overlays.showValidTargets,
      onChange: onToggleValidTargets,
    },
    {
      label: 'Draw the lines stacks move along',
      checked: overlays.showMovementGrid,
      onChange: onToggleMovementGrid,
    },
    ...(developerToolsEnabled && onToggleLineOverlays && onToggleTerritoryOverlays
      ? [
          {
            label: 'Outline detected lines',
            checked: overlays.showLineOverlays,
            onChange: onToggleLineOverlays,
          },
          {
            label: 'Outline detected areas',
            checked: overlays.showTerritoryOverlays,
            onChange: onToggleTerritoryOverlays,
          },
        ]
      : []),
  ];

  const saveNote: Record<SaveStatus, string | null> = {
    idle: null,
    unrecorded: 'This game won’t be saved as a replay.',
    saving: 'Saving…',
    saved: 'Saved to the replay server.',
    'saved-local': 'Saved in this browser.',
    error: 'This game could not be saved.',
  };
  const games = `${pendingLocalGames} game${pendingLocalGames === 1 ? '' : 's'}`;

  return (
    <MorePanel
      open={panelOpen}
      onToggle={(open) => {
        // A replay opens the panel by itself. Keep the player's own choice for afterwards.
        if (!isInReplayMode) onAdvancedPanelsToggle(open);
      }}
      testId="sandbox-advanced-sidebar-panels"
    >
      <MoreSection title="Three ways to win">
        <WaysToWin
          ringGoal={ringGoal}
          territoryGoal={territoryGoal}
          territoryAlone={!!rulesState && usesLandTarget(rulesState)}
          realMovesOnly={!!rulesState && countsRealMoves(rulesState)}
          pointsGoal={pointsGoal}
        />
      </MoreSection>

      {!isInReplayMode && gameState && (
        <div ref={historyRegion} className="grid gap-3">
          {gameState.moveHistory.length > 0 && (
            <HistoryPlaybackPanel
              totalMoves={gameState.moveHistory.length}
              currentMoveIndex={isViewingHistory ? historyViewIndex : gameState.moveHistory.length}
              isViewingHistory={isViewingHistory}
              onMoveIndexChange={(index) => {
                onHistoryIndexChange(index);
                if (index >= gameState.moveHistory.length) {
                  onExitHistoryView();
                }
              }}
              onManualNavigation={onReviewRequest}
              onExitHistoryView={onExitHistoryView}
              onPointerReturn={onPointerReturn}
              historyControl={historyControl}
              onPointerPlay={onPointerPlay}
              onEnterHistoryView={onEnterHistoryView}
              hasSnapshots={hasHistorySnapshots}
              pauseRef={pausePlayback}
              historyRegionRef={historyRegion}
            />
          )}
          <MoveHistory
            moves={gameState.moveHistory}
            boardType={gameState.boardType}
            currentMoveIndex={
              isViewingHistory ? historyViewIndex - 1 : gameState.moveHistory.length - 1
            }
            onMoveClick={
              hasHistorySnapshots
                ? (index) => {
                    pausePlayback.current?.();
                    onReviewRequest?.();
                    onEnterHistoryView();
                    onHistoryIndexChange(index + 1);
                  }
                : undefined
            }
            notationOptions={notationOptions}
          />
          <GameEventLog viewModel={eventLogViewModel} />
        </div>
      )}

      <MoreSection title="On the board">
        {offerBeginnerView && (
          <>
            <OptionList
              options={[
                { label: 'Beginner view', checked: beginnerView, onChange: setBeginnerView },
              ]}
            />
            {beginnerView && (
              <p className="text-soft">
                The turn guide shows your choices as they come up. Turn this off to adjust board
                markings.
              </p>
            )}
          </>
        )}
        {(!offerBeginnerView || !beginnerView) && <OptionList options={display} />}
      </MoreSection>

      <MoreSection title="Saving">
        <OptionList
          options={[
            {
              label: savingUnavailable
                ? 'Save finished games on supported boards'
                : unrecorded
                  ? 'Save future games'
                  : 'Save finished games',
              checked: autoSaveGames,
              onChange: onToggleAutoSave,
            },
          ]}
        />
        {/* Only the sandbox game owns this receipt. The sync queue spans games. */}
        {!isInReplayMode && saveNote[gameSaveStatus] && (
          <p className="text-base">{saveNote[gameSaveStatus]}</p>
        )}
        {!isInReplayMode && onRetryGuestSave && (
          <Button variant="secondary" onClick={onRetryGuestSave}>
            Try saving this game again
          </Button>
        )}
        {isLoggedIn && pendingLocalGames > 0 && !syncAvailable && (
          <p className="text-base">{games} saved on this device</p>
        )}
        {showSync && (
          <div className="flex items-center justify-between gap-3 text-base">
            <p>
              {pendingLocalGames > 0
                ? `${games} ${
                    syncState?.status === 'syncing'
                      ? 'syncing…'
                      : syncState?.status === 'offline'
                        ? 'waiting for a connection'
                        : 'pending'
                  }`
                : 'Pending count unavailable.'}
              {syncFailed && (
                <span id={retryHelpId} className="block text-red-300">
                  Sync failed.{' '}
                  {waiting
                    ? `Retry available at ${new Date(retryAt).toLocaleTimeString()}.`
                    : 'Retry now.'}
                </span>
              )}
            </p>
            <Button
              variant="secondary"
              onClick={() => GameSyncService.triggerSync()}
              disabled={
                waiting || syncState?.status === 'syncing' || syncState?.status === 'offline'
              }
              aria-describedby={syncFailed ? retryHelpId : undefined}
            >
              Sync
            </Button>
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          <Button variant="secondary" {...saveAction}>
            {showLatestPosition ? 'Save latest position' : 'Save this position'}
          </Button>
          <Button variant="secondary" onClick={onLoadScenario} onKeyDown={preventHeldEnter}>
            Load a position
          </Button>
        </div>
      </MoreSection>

      <ReplayPanel
        onManualNavigation={(action) => {
          // A timer tick must not look like a new seek during the download.
          pausePlayback.current?.();
          onReviewRequest?.(action);
        }}
        onStateChange={onReplayStateChange}
        onReplayModeChange={onReplayModeChange}
        hostInReplayMode={isInReplayMode}
        hostSession={sandboxEngine}
        positionDialogOpen={positionDialogOpen}
        hostGame={gameState}
        hostHistoryIndex={isViewingHistory ? historyViewIndex : undefined}
        onForkFromPosition={onForkFromReplay}
        forkRef={forkRef}
        pauseRef={pauseReplay}
        onAnimationChange={onReplayAnimationChange}
        defaultCollapsed={true}
      />

      <MoreSection title="About this game">
        <div className="grid gap-1 text-base text-soft">
          {sandboxModeNotes.map((note) => (
            <p key={note}>{note}</p>
          ))}
        </div>
      </MoreSection>

      {(developerToolsEnabled || process.env.NODE_ENV === 'development') && (
        <MoreSection title="Developer tools">
          <OptionList
            options={[
              {
                label: 'Show developer tools',
                checked: !isBeginnerMode,
                onChange: onDeveloperMode,
              },
            ]}
          />
          {!isBeginnerMode && (
            <SandboxDevTools
              aiLadderHealth={aiLadderHealth}
              aiLadderHealthError={aiLadderHealthError}
              aiLadderHealthLoading={aiLadderHealthLoading}
              onRefreshLadderHealth={onRefreshLadderHealth}
              onCopyLadderHealth={onCopyLadderHealth}
              onCopyAiTrace={onCopyAiTrace}
              onCopyAiMeta={onCopyAiMeta}
              onExportScenario={onExportScenario}
              onCopyTestFixture={onCopyTestFixture}
              isReviewing={isInReplayMode || isViewingHistory}
              evaluationHistory={evaluationHistory}
              evaluationError={evaluationError}
              isEvaluating={isEvaluating}
              onRequestEvaluation={onRequestEvaluation}
              gameState={gameState}
              sandboxEngine={sandboxEngine}
              aiDifficulties={config.aiDifficulties}
            />
          )}
        </MoreSection>
      )}
    </MorePanel>
  );
};
