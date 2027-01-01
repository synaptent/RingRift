import { scoreEnding } from '../utils/scoreEnding';
import { WaitingRoom } from '../components/backend/WaitingRoom';
import { canOfferReview, loadOnlineReview } from '../services/gameReview';
import { isFinalBoard } from '../services/GameConnection';
import React, { useEffect, useLayoutEffect, useMemo, useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { isInTopDialog } from '../components/ui/Dialog';
import { useRematchFocus } from '../hooks/useRematchFocus';
import { RematchNotice, VictoryModal, type RematchStatus } from '../components/VictoryModal';
import { BoardControlsOverlay } from '../components/BoardControlsOverlay';
import { RingPlacementCountDialog } from '../components/RingPlacementCountDialog';
import { useDisplayPreference } from '../hooks/useDisplayPreference';
import { useBoardDialogs } from '../hooks/useLastStackWarning';
import { useRecoveryChoice } from '../hooks/useRecoveryChoice';
import { LastStackDialog } from '../components/LastStackDialog';
import { RecoveryLineChoiceDialog } from '../components/RecoveryLineChoiceDialog';
import { TerritoryRegionChoiceDialog } from '../components/TerritoryRegionChoiceDialog';
import { Button } from '../components/ui/Button';
import { StatusBanner } from '../components/ui/StatusBanner';
import { OpponentNotice } from '../components/OpponentNotice';
import {
  BackendDecisionClock,
  useCurrentDecision,
  DecisionAnnouncements,
  TimedChoiceDialog,
} from '../components/backend/BackendDecisionClock';
import { BackendGameTools } from '../components/backend/BackendGameTools';
import { BackendTurnGuide, isAnsweredOnPage } from '../components/backend/BackendTurnGuide';
import { BoardView } from '../components/BoardView';
import { BOARD_CHOICES } from '../components/BoardPicker';
import Layout from '../components/Layout';
import { ResignButton } from '../components/ResignButton';
import { departedSeats, playsOnAfterDeparture } from '../../shared/engine/departures';
import { ChatPanel } from '../components/game/ChatPanel';
import { GameTable } from '../components/game/GameTable';
import { GameTopBar } from '../components/game/GameTopBar';
import { namePlayers } from '../components/game/playerNames';
import {
  GAME_ENDED_GUIDE,
  LAST_MOVE_GUIDE,
  endedByMove,
  whoIsMissing,
  type OptionalStep,
} from '../components/game/turnGuide';
import { type GameStateAnnouncementOptions } from '../components/ScreenReaderAnnouncer';
import { GameResult, isSquareBoard, Position, positionToString } from '../../shared/types/game';
import {
  toBoardViewModel,
  toEventLogViewModel,
  toHUDViewModel,
  toVictoryViewModel,
  resultHeadline,
  deriveBoardDecisionHighlights,
} from '../adapters/gameViewModels';
import { hasFinalScore, roomSupportsRematch } from '../utils/roomResult';
import { useAuth } from '../contexts/AuthContext';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { useGame } from '../contexts/GameContext';
import {
  buildGameEndExplanationFromEngineView,
  type GameEndEngineView,
  type GameEndExplanation,
  type GameEndPlayerScoreBreakdown,
  type GameEndRulesContextTag,
  type GameEndWeirdStateContext,
} from '../../shared/engine/gameEndExplanation';
import { getWeirdStateReasonForGameResult } from '../../shared/engine/weirdStateReasons';
import { shouldOfferSwapSides } from '../../shared/engine/swapSidesHelpers';
import { useGameState } from '../hooks/useGameState';
import { useGameConnection } from '../hooks/useGameConnection';
import { useGameActions, useChatMessages, type PartialMove } from '../hooks/useGameActions';
import { useBoardPlayback, withShownTotals } from '../hooks/useBoardPlayback';
import {
  canPickStacks,
  missedDropReason,
  useInvalidMoveFeedback,
} from '../hooks/useInvalidMoveFeedback';
import { useGameSoundEffects } from '../hooks/useGameSoundEffects';
import { useGlobalGameShortcuts } from '../hooks/useKeyboardNavigation';
import { useSoundOptional } from '../contexts/SoundContext';

// Import extracted hooks
import { useBackendBoardSelection } from '../hooks/useBackendBoardSelection';
import { returnPlacementFocus, usePlacementGesture } from '../hooks/usePlacementGesture';
import { useBackendBoardHandlers } from '../hooks/useBackendBoardHandlers';
import {
  onlineBoardCell,
  onlineChoiceForHighlights,
  onlinePlacementTargets,
} from '../utils/onlineChoice';
import { useBackendGameStatus } from '../hooks/useBackendGameStatus';
import { useBackendChat } from '../hooks/useBackendChat';
import { useBackendTelemetry } from '../hooks/useBackendTelemetry';
import { useBackendConnectionShell } from '../hooks/useBackendConnectionShell';
import { useBackendDiagnosticsLog } from '../hooks/useBackendDiagnosticsLog';
import { usePressGuard } from '../hooks/useRematchPress';
import { usePassControls } from '../hooks/useAutoAdvancePhases';
import { PAYMENT_PREVIEW_MS, solePayment } from '../hooks/solePayment';

/** How long the board may take to catch up once a player's clock is running. */
const TURN_LIMIT_MS = 2000;

export interface BackendGameHostProps {
  /** Game id from the route (e.g. /game/:gameId or /spectate/:gameId) */
  gameId: string;
}
/**
 * BackendGameHost
 *
 * Host component for server-backed games (play + spectate). Owns:
 * - WebSocket lifecycle via GameContext
 * - Board interaction wiring for backend-valid moves
 * - Turn guide, player panels, event log, chat and result
 *
 * Rules semantics remain in the shared TS engine + orchestrator; this host
 * only orchestrates UI and backend integration.
 */
export const BackendGameHost: React.FC<BackendGameHostProps> = (props) => (
  <BackendDecisionClock>
    <BackendGameContent {...props} />
  </BackendDecisionClock>
);

const BackendGameContent: React.FC<BackendGameHostProps> = ({ gameId: routeGameId }) => {
  const navigate = useNavigate();
  const { user } = useAuth();
  const {
    boardSession,
    isSendingMove,
    choiceUnavailable,
    respondToAIFallback,
    pendingRematchRequest,
    rematchReply,
    rematchRequestStatus,
    requestRematch,
    acceptRematch,
    declineRematch,
    rematchGameId,
    rematchLastStatus,
    aiFallbackStatus,
  } = useGame();

  // ConnectionShell: own connection lifecycle & status for the backend game
  const connection = useBackendConnectionShell(routeGameId);

  // Opponent disconnection signals (from useGameConnection, separate from shell)
  const { disconnectedOpponents, gameEndedByAbandonment } = useGameConnection();

  // GameStateController: subscribe to backend GameState and actions
  const {
    gameId,
    gameState,
    validMoves,
    victoryState: announcedResult,
    decisionAutoResolved,
    aiFallback,
    decisionPhaseTimeoutWarning,
    evaluationHistory,
  } = useGameState();
  // TurnEngineAdapter reports a stalemate tiebreak as a draw with a winner.
  // GameConnection verifies the seat against the same final board. Show
  // the stalemate here but keep the original reason for recording checks.
  const victoryState = useMemo<GameResult | null>(
    () =>
      announcedResult?.reason === 'draw' && announcedResult.winner !== undefined
        ? { ...announcedResult, reason: 'game_completed' }
        : announcedResult,
    [announcedResult]
  );
  const { submitMove, submitMoveById } = useGameActions();
  const { messages: backendChatMessages, sendMessage: sendChatMessage } = useChatMessages();

  const { colorVisionMode } = useAccessibility();
  const { pendingChoice, choiceDeadline, respondToChoice } = useCurrentDecision();

  // What the board shows runs a little behind the game, so each move can be followed.
  const playback = useBoardPlayback(gameState, {
    over: !!victoryState || (!!gameState && isFinalBoard(gameState)),
    localSeats: (gameState?.players ?? [])
      .filter((p) => !!user && p.id === user.id)
      .map((p) => p.playerNumber),
    connected: connection.connectionStatus === 'connected',
    asked: !!pendingChoice,
    turnLimitMs: (gameState?.timeControl?.initialTime ?? 0) > 0 ? TURN_LIMIT_MS : undefined,
    endedByMove: endedByMove(victoryState?.reason),
  });

  // Invalid move feedback - shake animation, and the reason in the turn guide
  const { shakingCellKey, triggerInvalidMove, invalidMoveMessage, clearInvalidMoveMessage } =
    useInvalidMoveFeedback({ showToast: false });

  // DiagnosticsPanel: phase/player/choice + connection status logs
  const { eventLog, showSystemEventsInLog, setShowSystemEventsInLog } = useBackendDiagnosticsLog(
    gameState,
    pendingChoice,
    connection.connectionStatus,
    decisionAutoResolved,
    decisionPhaseTimeoutWarning,
    victoryState
  );

  const connectionStatus = connection.connectionStatus;
  const { isConnecting, error, lastHeartbeatAt } = connection;

  // ================== Extracted Hook: Board Selection ==================
  const boardSelection = useBackendBoardSelection(gameState, validMoves, isSendingMove);
  const {
    selected,
    validTargets,
    mustMoveFrom: backendMustMoveFrom,
    chainCapturePath,
    setSelected,
    setValidTargets,
  } = boardSelection;

  // ================== Extracted Hook: Telemetry ==================
  const telemetry = useBackendTelemetry(gameState, announcedResult, routeGameId, user?.id);

  // ================== Extracted Hook: Game Status ==================
  const gameStatus = useBackendGameStatus({
    boardSession,
    gameId,
    viewerId: user?.id,
    gameState,
    victoryState,
    routeGameId,
    weirdStateType: telemetry.weirdStateType,
    weirdStateFirstSeenAt: telemetry.weirdStateFirstSeenAt,
    weirdStateResignReported: telemetry.weirdStateResignReported,
    markWeirdStateResignReported: telemetry.markWeirdStateResignReported,
  });
  const {
    fatalGameError,
    setFatalGameError,
    isVictoryModalDismissed,
    dismissVictoryModal,
    showVictoryModal,
    canResign,
    watchingAfterElimination,
    isResigning,
    hasResigned,
    isResignConfirmOpen,
    setIsResignConfirmOpen,
    handleResign,
  } = gameStatus;

  // ================== Extracted Hook: Chat ==================
  // A transport retry retains the joined room. Access denial clears it
  // even when the route and viewer stay the same.
  const chat = useBackendChat(
    backendChatMessages,
    sendChatMessage,
    gameId === routeGameId ? { gameId, viewerId: user?.id } : undefined
  );
  const { chatInput, setChatInput, messages: chatMessages, handleSubmit: handleChatSubmit } = chat;

  // Help / controls overlay
  const controlsPress = usePressGuard();
  const [showBoardControls, setShowBoardControls] = useState(false);

  const { recoveryChoices, requestRecoveryChoice, resolveRecoveryChoice } = useRecoveryChoice(
    boardSession,
    [
      routeGameId,
      user?.id,
      connectionStatus,
      gameState?.gameStatus,
      gameState?.currentPlayer,
      gameState?.currentPhase,
      gameState?.moveHistory?.length,
    ].join('|')
  );

  const { value: showAdvancedSidebarPanels, change: setShowAdvancedSidebarPanels } =
    useDisplayPreference('ringrift_backend_sidebar_show_advanced', false);
  const { value: showMovementGrid, change: setShowMovementGrid } = useDisplayPreference(
    'ringrift_backend_show_movement_grid',
    false
  );
  const { value: showValidTargets, change: setShowValidTargets } = useDisplayPreference(
    'ringrift_backend_show_valid_targets',
    true
  );
  const { value: showCoordinateLabels, change: setShowCoordinateLabels } = useDisplayPreference(
    'ringrift_backend_show_coord_labels',
    true
  );

  // Derive current player info for announcements
  const currentPlayerForAnnouncements = gameState?.players.find(
    (p) => p.playerNumber === gameState.currentPlayer
  );
  const currentPlayerName =
    currentPlayerForAnnouncements?.username || `Player ${gameState?.currentPlayer ?? 1}`;
  const playing = gameState?.gameStatus === 'active' && !victoryState;
  // A retained board can still look active while the room reconnects.
  // An open computer offer also pauses play until the host replies.
  const liveTurn = playing && gameId === routeGameId && connectionStatus === 'connected';
  // The connection banner may be above a phone's viewport while the player
  // is looking at their next move. Offer the same retry there, once needed.
  const retryAtBoard =
    playing && gameId === routeGameId && connectionStatus === 'disconnected' && !isConnecting
      ? connection.reconnect
      : undefined;

  const announceTurn = liveTurn && !aiFallback?.offerId;

  const finalScoring = scoreEnding(victoryState, gameState);
  const announcements: Omit<GameStateAnnouncementOptions, 'announce' | 'timeRemaining'> = {
    ...(announceTurn && {
      currentPlayerName,
      isYourTurn: currentPlayerForAnnouncements?.id === user?.id,
      phase: gameState.currentPhase,
    }),
    isGameOver: !!victoryState,
    scoreEnding: finalScoring,
    winnerName:
      victoryState?.winner !== undefined
        ? gameState?.players.find((p) => p.playerNumber === victoryState.winner)?.username ||
          `Player ${victoryState.winner}`
        : undefined,
    victoryCondition: victoryState?.reason,
    isWinner:
      victoryState?.winner !== undefined &&
      gameState?.players.find((p) => p.playerNumber === victoryState.winner)?.id === user?.id,
  };

  // Derived HUD state
  const currentPlayer = gameState?.players.find((p) => p.playerNumber === gameState.currentPlayer);
  const myPlayer = gameState?.players.find((p) => p.id === user?.id);
  const isPlayer = !!myPlayer;
  // In a game that continues after a departure, the server can hand the
  // opponent decision to another person. Use the host named on this offer.
  const fallbackHost = aiFallback?.hostId
    ? gameState?.players.find((p) => p.id === aiFallback.hostId && p.type === 'human')
    : undefined;
  // Resigning during someone else's turn takes effect when that turn ends.
  const hasLeft =
    !!gameState &&
    !!myPlayer &&
    ((hasResigned && playsOnAfterDeparture(gameState)) ||
      departedSeats(gameState).includes(myPlayer.playerNumber));
  // Nobody waits for a player who has left the game.
  const left = gameState ? departedSeats(gameState) : [];
  const awaitedOpponents = gameState
    ? disconnectedOpponents.filter(
        ({ id }) => !gameState.players.some((p) => p.id === id && left.includes(p.playerNumber))
      )
    : [];
  const isMyTurn = playing && !!user && currentPlayer?.id === user.id;

  // Hide the search timer while someone answers a choice or fallback offer.
  const thinkingAI =
    gameState?.gameStatus === 'active' &&
    currentPlayer?.type === 'ai' &&
    currentPlayer.aiProfile?.mode !== 'local_heuristic' &&
    !pendingChoice &&
    !aiFallback?.offerId
      ? currentPlayer
      : null;

  // The result can arrive before the first roster. Until then a losing
  // player would hear the spectator victory sound, then their own defeat.
  useGameSoundEffects({
    gameState,
    victoryState: gameState && gameId === routeGameId && !playback.ending ? victoryState : null,
    currentUserId: user?.id,
    myPlayerNumber: myPlayer?.playerNumber,
  });
  const sound = useSoundOptional();
  const isConnectionActive = connectionStatus === 'connected';
  // Search stops until the host answers. A notice about an earlier
  // weaker move has no offer and must not replace the live turn.
  const opponentPrompt = (() => {
    if (!liveTurn || !aiFallback?.offerId) return null;
    if (!fallbackHost || fallbackHost.id !== user?.id)
      return (fallbackHost?.username || 'The host') + ' needs to choose';
    if (aiFallbackStatus === 'sending') return 'Waiting for confirmation';
    if (aiFallbackStatus === 'failed') return 'Check your choice above';
    return aiFallback.retryOnly
      ? 'Retry level ' + aiFallback.aiTier + ' to continue'
      : 'Choose how to continue';
  })();

  // The question can precede its board update. Answer the server's exact
  // offer, never send a second board move for the highlighted stack.
  const canAnswerPayment =
    playing &&
    !hasLeft &&
    gameId === routeGameId &&
    isConnectionActive &&
    !playback.playing &&
    !choiceUnavailable &&
    !aiFallback?.offerId;
  const seat = myPlayer?.playerNumber;
  useEffect(() => {
    if (!canAnswerPayment || !pendingChoice || !seat) return;
    const option = solePayment(pendingChoice, routeGameId, seat);
    if (!option) return;
    const timer = window.setTimeout(
      () => respondToChoice(pendingChoice, option),
      PAYMENT_PREVIEW_MS
    );
    return () => window.clearTimeout(timer);
  }, [canAnswerPayment, pendingChoice, routeGameId, seat, respondToChoice]);

  useGlobalGameShortcuts({
    onShowHelp: () => {
      setShowBoardControls((prev) => !prev);
    },
    onResign: () => {
      if (!isPlayer || hasLeft || !canResign) {
        return;
      }
      // Keep the current decision or Controls in front, even during a focus change.
      if (document.querySelector('[aria-modal="true"], dialog[open]')) return;
      setIsResignConfirmOpen(true);
    },
    onToggleMute: () => {
      if (!sound) {
        return;
      }
      const nextMuted = !sound.muted;
      sound.toggleMute();
      toast(nextMuted ? 'Muted' : 'Sound on', { id: 'mute-toggle' });
    },
    onToggleFullscreen: () => {
      if (typeof document === 'undefined') return;

      if (document.fullscreenElement) {
        void document.exitFullscreen?.();
        return;
      }

      void document.documentElement.requestFullscreen?.();
    },
  });
  // Placeholder hook for future game_error events (kept for parity with previous GamePage logic)
  useEffect(() => {
    if (!routeGameId) return;

    const handleGameError = (data: { data?: { message?: string; technical?: string } }) => {
      if (data && data.data) {
        setFatalGameError({
          message: data.data.message || 'An error occurred during the game.',
          technical: data.data.technical,
        });

        if (process.env.NODE_ENV === 'development' && data.data.technical) {
          console.error('[Game Error]', data.data.technical);
        }
      }
    };

    void handleGameError;

    return () => {
      // no-op cleanup; placeholder for future wiring
    };
  }, [routeGameId, setFatalGameError]);

  const { titleRef: boardTitleRef, trackRematch } = useRematchFocus();
  useEffect(() => {
    // Dialog restores a surviving opener first. The result can also open
    // automatically or replace the very button that opened it.
    const title = boardTitleRef.current;
    if (
      isVictoryModalDismissed &&
      title &&
      document.activeElement === document.body &&
      isInTopDialog(title)
    ) {
      title.focus();
    }
  }, [isVictoryModalDismissed, boardTitleRef]);

  // Rematch events go to the whole room, including spectators. Only a
  // seated player still viewing the original game should follow the offer.
  const isRematchPlayer = !!user?.id && isPlayer && gameId === routeGameId;
  const canRematch = isRematchPlayer && isConnectionActive;
  // An acceptance is broadcast to the entire room. With more than two
  // seats, two other players can start a rematch while I review the result.
  const destination =
    isRematchPlayer && rematchGameId && rematchGameId !== routeGameId ? rematchGameId : null;
  const twoPlayerRoom = gameState?.maxPlayers === 2 && gameState.players.length === 2;
  useEffect(() => {
    if (destination && twoPlayerRoom) {
      navigate(`/game/${destination}`);
    }
  }, [destination, twoPlayerRoom, navigate]);
  const availableRematch =
    canRematch && destination && !twoPlayerRoom
      ? { gameId: destination, open: () => navigate(`/game/${destination}`) }
      : undefined;
  const showRematchActions = canRematch && (!availableRematch || !!pendingRematchRequest);

  // Diagnostics for phase / choice / connection are handled by useBackendDiagnosticsLog.
  // Choice countdown is owned by useBackendDecisionUI.

  // ================== Memoized values (must be before early returns) ==================
  // Game end explanation - builds explanation from victory state
  const finalScoreAvailable =
    !!victoryState && !!gameState && hasFinalScore(victoryState, gameState.players.length);
  const gameEndExplanation: GameEndExplanation | null = useMemo(() => {
    if (!victoryState || !gameState || !finalScoreAvailable) {
      return null;
    }

    const mapOutcomeType = (reason: GameResult['reason']) => {
      switch (reason) {
        case 'ring_elimination':
          return 'ring_elimination' as const;
        case 'territory_control':
          return 'territory_control' as const;
        case 'last_player_standing':
          return 'last_player_standing' as const;
        case 'game_completed':
          return 'structural_stalemate' as const;
        case 'timeout':
          return 'timeout' as const;
        case 'resignation':
          return 'resignation' as const;
        case 'abandonment':
          return 'abandonment' as const;
        default:
          return null;
      }
    };

    const mapVictoryReasonCode = (reason: GameResult['reason']) => {
      switch (reason) {
        case 'ring_elimination':
          return 'victory_ring_majority' as const;
        case 'territory_control':
          return 'victory_territory_majority' as const;
        case 'last_player_standing':
          return 'victory_last_player_standing' as const;
        case 'game_completed':
          return 'victory_structural_stalemate_tiebreak' as const;
        case 'timeout':
          return 'victory_timeout' as const;
        case 'resignation':
          return 'victory_resignation' as const;
        case 'abandonment':
          return 'victory_abandonment' as const;
        default:
          return null;
      }
    };

    const outcomeType = mapOutcomeType(victoryState.reason);
    const victoryReasonCode = mapVictoryReasonCode(victoryState.reason);
    if (!outcomeType || !victoryReasonCode) {
      return null;
    }

    // Map numeric winner → player id (or null for draws/abandonment).
    const winnerPlayerId =
      victoryState.winner !== undefined
        ? (gameState.players.find((p) => p.playerNumber === victoryState.winner)?.id ?? null)
        : null;

    // Build per-player score breakdown from finalScore + board markers.
    const markersByPlayerNumber: Record<number, number> = {};
    for (const marker of gameState.board.markers.values()) {
      const key = marker.player;
      markersByPlayerNumber[key] = (markersByPlayerNumber[key] ?? 0) + 1;
    }

    const scoreBreakdown: Record<string, GameEndPlayerScoreBreakdown> = {};
    for (const player of gameState.players) {
      const num = player.playerNumber;
      const playerId = player.id;
      scoreBreakdown[playerId] = {
        playerId,
        eliminatedRings: victoryState.finalScore.ringsEliminated[num] ?? 0,
        territorySpaces: victoryState.finalScore.territorySpaces[num] ?? 0,
        markers: markersByPlayerNumber[num] ?? 0,
      };
    }

    // Derive weird-state context and rules-context tags using shared helpers.
    const weirdInfo = getWeirdStateReasonForGameResult(victoryState);
    let weirdStateContext: GameEndWeirdStateContext | undefined;
    let telemetryTags: GameEndRulesContextTag[] | undefined;

    if (weirdInfo) {
      weirdStateContext = {
        reasonCodes: [weirdInfo.reasonCode],
        primaryReasonCode: weirdInfo.reasonCode,
        rulesContextTags: [weirdInfo.rulesContext],
      };
      telemetryTags = [weirdInfo.rulesContext];
    }

    const engineView: GameEndEngineView = {
      gameId: gameId ?? undefined,
      boardType: gameState.boardType,
      numPlayers: gameState.players.length,
      winnerPlayerId,
      outcomeType,
      victoryReasonCode,
      scoreBreakdown,
    };

    if (weirdStateContext) {
      engineView.weirdStateContext = weirdStateContext;
    }

    return buildGameEndExplanationFromEngineView(engineView, {
      teaching: undefined,
      telemetryTags,
      uxCopy: {
        shortSummaryKey: `game_end.${victoryState.reason}.short`,
        detailedSummaryKey: undefined,
      },
    });
  }, [victoryState, gameState, gameId, finalScoreAvailable]);

  // Rematch status - derives status from pending request or last status
  const rematchStatus: RematchStatus | undefined = useMemo(() => {
    if (rematchRequestStatus) return { isPending: false, status: rematchRequestStatus };

    if (pendingRematchRequest) {
      const isRequester = user?.id === pendingRematchRequest.requesterId;
      return {
        isPending: true,
        requestId: pendingRematchRequest.id,
        requesterId: pendingRematchRequest.requesterId,
        ...(rematchReply && { reply: rematchReply }),
        requesterUsername: pendingRematchRequest.requesterUsername,
        isRequester,
        expiresAt: pendingRematchRequest.expiresAt,
        status: 'pending',
      };
    }

    if (rematchLastStatus) {
      return {
        isPending: false,
        status: rematchLastStatus,
      };
    }

    return undefined;
  }, [pendingRematchRequest, rematchReply, rematchRequestStatus, rematchLastStatus, user?.id]);

  // One move at a time. A new board, a refusal or a lost connection ends the wait,
  // and a decision the server asks for meanwhile can still be answered.
  const holdsPresses = isSendingMove && !pendingChoice;
  const unlessHeld =
    <T extends unknown[]>(act: (...args: T) => void) =>
    (...args: T) => {
      if (!holdsPresses) act(...args);
    };

  // ================== Extracted Hook: Board Handlers ==================
  const { retryPass, submitBoardMove, movingAutomatically } = usePassControls(
    gameState,
    validMoves,
    isMyTurn && !hasLeft && gameId === routeGameId,
    submitMove,
    !isConnectionActive ||
      !!pendingChoice ||
      choiceUnavailable ||
      !!aiFallback?.offerId ||
      isSendingMove
  );

  const placementGesture = usePlacementGesture(submitBoardMove);
  const boardHandlers = useBackendBoardHandlers({
    gameState,
    validMoves,
    selected,
    validTargets,
    mustMoveFrom: backendMustMoveFrom,
    setSelected,
    setValidTargets,
    submitMove: placementGesture.submit,
    submitMoveById,
    isPlayer,
    isConnectionActive,
    isMyTurn,
    triggerInvalidMove,
    requestRecoveryChoice,
    pendingChoice,
    choiceUnavailable,
    onRespondToChoice: respondToChoice,
  });
  const {
    ringPlacementCountPrompt,
    territoryRegionPrompt,
    handleCellClick: handleBackendCellClick,
    handleCellDoubleClick: handleBackendCellDoubleClick,
    handleCellContextMenu: handleBackendCellContextMenu,
    handleConfirmRingPlacementCount,
    closeRingPlacementPrompt,
    handleConfirmTerritoryRegion,
    closeTerritoryRegionPrompt,
    pendingRingPlacement,
    confirmPendingRingPlacement,
    clearPendingRingPlacement,
    choosePlacementCount,
    ringToLeave,
  } = boardHandlers;

  // A different stack or ring count changes legal landings within the same turn.
  useLayoutEffect(clearInvalidMoveMessage, [
    clearInvalidMoveMessage,
    gameState?.id,
    gameState?.currentPlayer,
    gameState?.currentPhase,
    gameState?.moveHistory.length,
    pendingChoice?.id,
    selected?.x,
    selected?.y,
    pendingRingPlacement?.positionKey,
    pendingRingPlacement?.currentCount,
    isMyTurn,
    isConnectionActive,
  ]);

  const boardDialogs = useBoardDialogs(controlsPress, {
    state: gameState,
    canAct: isPlayer && isMyTurn && isConnectionActive,
    pendingChoice,
    from: selected,
    ringsAdded: pendingRingPlacement?.currentCount,
    landings: validTargets,
    validMoves,
    ringToLeave,
    play: (to, leaving) =>
      gameState && handleBackendCellClick(to, gameState.board, leaving ?? ringToLeave.now()),
  });
  const controls = boardDialogs.controls(setShowBoardControls, showValidTargets);

  useEffect(() => {
    if (!pendingRingPlacement) return;

    const handleRingPlacementKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Enter' && event.key !== 'Escape') return;
      // A lesson handles Escape even when it isn't modal. Don't cancel rings
      // or submit on page Enter behind it. Focused cells handle their own keys.
      if (
        event.defaultPrevented ||
        event.repeat ||
        event.isComposing ||
        event.keyCode === 229 ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        event.shiftKey ||
        document.querySelector('[aria-modal="true"], dialog[open], [role="dialog"]')
      )
        return;

      const target = event.target as HTMLElement | null;
      if (target) {
        const tagName = target.tagName;
        const isEditableTag = tagName === 'INPUT' || tagName === 'TEXTAREA' || tagName === 'SELECT';
        if (isEditableTag || target.isContentEditable) return;
      }

      // Enter on Help, Cancel or any other focused control must keep
      // its native action. The board handles its own focused cells.
      if (
        event.key === 'Enter' &&
        (target === document.body || target === document.documentElement)
      ) {
        event.preventDefault();
        confirmPendingRingPlacement();
      } else if (event.key === 'Escape') {
        event.preventDefault();
        returnPlacementFocus(target);
        clearPendingRingPlacement();
      }
    };

    window.addEventListener('keydown', handleRingPlacementKeyDown);
    return () => {
      window.removeEventListener('keydown', handleRingPlacementKeyDown);
    };
  }, [pendingRingPlacement, confirmPendingRingPlacement, clearPendingRingPlacement]);

  // ================== Skip Action Memos (must be before early returns) ==================
  // Extract currentPhase to avoid optional chaining in dependency arrays
  const currentPhase = gameState?.currentPhase;

  // Skip action availability - derive from validMoves when skip is available
  // but not the only option (auto-advance handles single-option skips)
  const canSkipCapture = useMemo(() => {
    if (!Array.isArray(validMoves) || validMoves.length <= 1) return false;
    if (currentPhase !== 'capture') return false;
    const hasSkip = validMoves.some((m) => m.type === 'skip_capture');
    const hasOther = validMoves.some((m) => m.type !== 'skip_capture');
    return hasSkip && hasOther;
  }, [validMoves, currentPhase]);

  const canSkipRecovery = useMemo(() => {
    if (!Array.isArray(validMoves) || validMoves.length <= 1) return false;
    // Recovery skip is available during movement phase when recovery slide is an option
    if (currentPhase !== 'movement') return false;
    const hasSkip = validMoves.some((m) => m.type === 'skip_recovery');
    const hasOther = validMoves.some((m) => m.type !== 'skip_recovery');
    return hasSkip && hasOther;
  }, [validMoves, currentPhase]);

  const canSkipTerritory = useMemo(() => {
    if (!Array.isArray(validMoves) || validMoves.length <= 1) return false;
    if (currentPhase !== 'territory_processing') return false;
    const hasSkip = validMoves.some((m) => m.type === 'skip_territory_processing');
    const hasOther = validMoves.some((m) => m.type !== 'skip_territory_processing');
    return hasSkip && hasOther;
  }, [validMoves, currentPhase]);

  // Skip action handlers
  const handleSkipCapture = useCallback(() => {
    submitMove({ type: 'skip_capture', to: { x: 0, y: 0 } } as PartialMove);
  }, [submitMove]);

  const handleSkipRecovery = useCallback(() => {
    submitMove({ type: 'skip_recovery', to: { x: 0, y: 0 } } as PartialMove);
  }, [submitMove]);

  const handleSkipTerritory = useCallback(() => {
    submitMove({ type: 'skip_territory_processing', to: { x: 0, y: 0 } } as PartialMove);
  }, [submitMove]);

  // A result can arrive before the first board or leave an older position visible.
  const retryFinalBoard = gameId === routeGameId &&
    isConnectionActive &&
    victoryState &&
    (!gameState || !isFinalBoard(gameState)) && (
      <DelayedEndingAction key={`retry-board-${gameId}`}>
        <Button
          type="button"
          ref={trackRematch}
          variant="secondary"
          size="sm"
          className="justify-self-start"
          onClick={connection.reconnect}
        >
          Retry final board
        </Button>
      </DelayedEndingAction>
    );
  const canRetryJoin =
    !victoryState || (gameId === routeGameId && connectionStatus === 'disconnected');
  const problemPage = (title: string, text?: string) => (
    <Layout>
      <h1 className="text-3xl">{title}</h1>
      {text && <p className="mt-2 text-soft">{text}</p>}
      <div className="mt-5 flex flex-wrap gap-2">
        {retryFinalBoard}
        {!isConnecting && routeGameId && canRetryJoin && (
          <Button type="button" onClick={connection.reconnect}>
            Retry
          </Button>
        )}
        <Button type="button" variant="secondary" onClick={() => navigate('/lobby')}>
          Lobby
        </Button>
      </div>
    </Layout>
  );

  if (!gameState && victoryState && gameId === routeGameId) {
    return problemPage(
      resultHeadline(victoryState),
      isConnecting ? 'Reconnecting to the final board…' : 'The final board is unavailable.'
    );
  }
  if (isConnecting && !gameState) return problemPage('Connecting to game…');
  if (error && !gameState) return problemPage('Unable to load game', error);
  if (!gameState || !gameId) {
    return problemPage(
      'Game not available',
      'It may have ended, or the link may be wrong. Try again, or pick a game in the lobby.'
    );
  }

  const reconnectionBanner =
    connectionStatus !== 'connected' ? (
      <StatusBanner
        variant="warning"
        actions={
          <>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={connection.reconnect}
              disabled={isConnecting}
            >
              Retry
            </Button>
            <Button type="button" variant="ghost" size="sm" onClick={() => navigate('/lobby')}>
              Lobby
            </Button>
          </>
        }
      >
        {connectionStatus === 'reconnecting'
          ? 'Connection lost. Reconnecting…'
          : connectionStatus === 'connecting'
            ? 'Connecting to the game…'
            : 'You are not connected, so you cannot move.'}
      </StatusBanner>
    ) : null;

  const { board, boardType } = gameState;
  const boardName = BOARD_CHOICES.find(({ value }) => value === boardType)?.name ?? boardType;
  const isSquare = isSquareBoard(boardType);

  if (gameState.gameStatus === 'waiting') {
    return (
      <Layout>
        {reconnectionBanner}
        <WaitingRoom
          key={gameId}
          gameId={gameId}
          players={gameState.players}
          userId={user?.id}
          connected={isConnectionActive}
          boardLabel={boardName}
        />
      </Layout>
    );
  }

  // A result can close the game before we receive its last position.
  const showingLastPosition = !!victoryState && !isFinalBoard(gameState);

  const aiLevels = gameState.players
    .filter((p) => p.type === 'ai')
    .map((p) => p.aiProfile?.difficulty ?? p.aiDifficulty ?? 0);
  const helpContext = {
    boardType,
    numPlayers: gameState.players.length,
    aiDifficulty: Math.max(0, ...aiLevels) || undefined,
  };

  // Derive decision-phase board highlights (if any) from the current GameState
  // and pending PlayerChoice, then feed them into the BoardViewModel so the
  // BoardView can render consistent geometry overlays for all roles.
  const baseDecisionHighlights =
    boardHandlers.territoryMoves?.marks ??
    deriveBoardDecisionHighlights(
      gameState,
      onlineChoiceForHighlights(pendingChoice, gameState.board)
    );

  // Optional-capture visibility (backend): when the game is in capture phase
  // with no explicit PlayerChoice but canonical overtaking_capture moves
  // exist for the current player, synthesise a lightweight capture_direction
  // highlight model so both the over-taken stack and landing cells pulse
  // clearly, mirroring the sandbox host semantics.
  let decisionHighlights = baseDecisionHighlights;
  if (
    !decisionHighlights &&
    gameState.gameStatus === 'active' &&
    gameState.currentPhase === 'capture' &&
    Array.isArray(validMoves) &&
    validMoves.length > 0
  ) {
    const captureMoves = validMoves.filter((m) => m.type === 'overtaking_capture');
    if (captureMoves.length > 0) {
      type CaptureHighlight = { positionKey: string; intensity: 'primary' | 'secondary' };
      const highlights: CaptureHighlight[] = [];
      const seenPrimary = new Set<string>();
      const seenAny = new Set<string>();

      for (const move of captureMoves) {
        const target = move.captureTarget as Position | undefined;
        const landing = move.to as Position | undefined;

        if (landing) {
          const key = positionToString(onlineBoardCell(landing, boardType));
          if (!seenPrimary.has(key)) {
            seenPrimary.add(key);
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'primary' });
          }
        }

        if (target) {
          const key = positionToString(onlineBoardCell(target, boardType));
          if (!seenAny.has(key)) {
            seenAny.add(key);
            highlights.push({ positionKey: key, intensity: 'secondary' });
          }
        }
      }

      if (highlights.length > 0) {
        decisionHighlights = {
          choiceKind: 'capture_direction',
          highlights,
        };
      }
    }
  }

  if (
    !decisionHighlights &&
    gameState.gameStatus === 'active' &&
    boardHandlers.eliminationMoves.length > 0
  ) {
    const seen = new Set<string>();
    const highlights = boardHandlers.eliminationMoves.flatMap((move) => {
      const positionKey = positionToString(onlineBoardCell(move.to, boardType));
      if (seen.has(positionKey)) return [];
      seen.add(positionKey);
      return [{ positionKey, intensity: 'primary' as const }];
    });

    if (highlights.length > 0) {
      decisionHighlights = {
        choiceKind: 'ring_elimination',
        highlights,
      };
    }
  }

  // A picked stack that cannot move leaves the places for a new ring marked.
  const placing = isPlayer && isMyTurn && gameState.currentPhase === 'ring_placement';
  const boardTargets =
    placing && selected && !pendingRingPlacement && validTargets.length === 0
      ? onlinePlacementTargets(gameState, validMoves)
      : validTargets;
  const stackDrag =
    isPlayer &&
    isMyTurn &&
    isConnectionActive &&
    !holdsPresses &&
    gameState.gameStatus === 'active' &&
    canPickStacks(gameState.currentPhase) &&
    !pendingChoice
      ? {
          player: gameState.currentPlayer,
          targets: validTargets,
          onMiss: (to: Position) =>
            triggerInvalidMove(to, missedDropReason(gameState.currentPhase, validTargets)),
        }
      : undefined;

  // Escape puts a picked stack back, except once a ring is down and has to move.
  const canUnpick =
    !!pendingRingPlacement ||
    (!!selected &&
      isMyTurn &&
      !pendingChoice &&
      !backendMustMoveFrom &&
      (placing || gameState.currentPhase === 'movement'));

  // What a player can do belongs to the real position, so it waits for the board.
  const shownBoard = playback.shown?.board ?? board;
  const boardMarks = playback.playing
    ? { selected: undefined, targets: [], highlights: undefined }
    : {
        selected: selected || backendMustMoveFrom,
        targets: holdsPresses || !showValidTargets ? [] : boardTargets,
        highlights: decisionHighlights,
      };
  const boardViewModel = toBoardViewModel(shownBoard, {
    selectedPosition: boardMarks.selected,
    validTargets: boardMarks.targets,
    decisionHighlights: boardMarks.highlights,
    colorVisionMode,
  });

  const baseHudViewModel = toHUDViewModel(gameState, {
    connectionStatus,
    lastHeartbeatAt,
    isSpectator: !isPlayer,
    currentUserId: user?.id,
    colorVisionMode,
    pendingChoice,
    choiceDeadline,
    victoryState,
    // Pass LPS tracking from server GameState for UI display (RR-CANON-R172)
    lpsTracking: gameState.lpsTracking,
  });
  const isTimed = gameState.timeControl?.initialTime > 0;
  const namedHudViewModel = {
    ...baseHudViewModel,
    players: namePlayers(baseHudViewModel.players, myPlayer?.playerNumber).map(
      ({ timeRemaining, ...player }) => (isTimed ? { ...player, timeRemaining } : player)
    ),
  };
  const hudViewModel = playback.playing
    ? withShownTotals(namedHudViewModel, playback.shown)
    : namedHudViewModel;

  const victoryViewModel = toVictoryViewModel(victoryState, gameState.players, gameState, {
    finalScoreAvailable,
    currentUserId: user?.id,
    colorVisionMode,
  });

  const territorySkip =
    pendingChoice?.type === 'region_order'
      ? pendingChoice.options.find((option) => option.regionId === 'skip')
      : undefined;
  const optionalStep: OptionalStep | null = territorySkip
    ? 'territory'
    : pendingChoice || choiceUnavailable || !isPlayer || !isMyTurn
      ? null
      : canSkipCapture
        ? 'capture'
        : canSkipTerritory
          ? 'territory'
          : canSkipRecovery
            ? 'recovery'
            : null;
  const declineOptionalStep = () => {
    if (pendingChoice?.type === 'region_order' && territorySkip) {
      respondToChoice(pendingChoice, territorySkip);
    } else if (optionalStep === 'capture') handleSkipCapture();
    else if (optionalStep === 'territory') handleSkipTerritory();
    else if (optionalStep === 'recovery') handleSkipRecovery();
  };

  const canSwapColours =
    isMyTurn &&
    isConnectionActive &&
    myPlayer?.playerNumber === 2 &&
    !pendingChoice &&
    !choiceUnavailable &&
    !isSendingMove &&
    !aiFallback?.offerId &&
    gameState.rulesOptions?.swapRuleEnabled === true &&
    shouldOfferSwapSides(gameState);

  // Warnings can arrive without a choice. One that names a choice must never
  // stand in for a later one.
  const timeWarning = decisionPhaseTimeoutWarning?.data;
  const isTimeNearlyUp =
    isMyTurn &&
    !!timeWarning &&
    timeWarning.gameId === gameId &&
    timeWarning.phase === gameState.currentPhase &&
    timeWarning.playerNumber === currentPlayer?.playerNumber &&
    timeWarning.choiceId === undefined;

  const turnStatus = (() => {
    if (playback.ending) {
      return endedByMove(victoryState?.reason) ? LAST_MOVE_GUIDE : GAME_ENDED_GUIDE;
    }
    if (opponentPrompt) return { title: opponentPrompt, text: '', onShow: undefined };
    if (playing) return null;
    // A result may arrive without replacing the last paused board.
    if (gameState.gameStatus === 'paused' && !victoryState) {
      return { title: 'Game paused', text: 'Wait for play to resume.', onShow: undefined };
    }
    return {
      title: victoryViewModel?.title ?? 'Game over',
      text: victoryViewModel?.description ?? '',
      onShow: victoryState && isVictoryModalDismissed ? showVictoryModal : undefined,
    };
  })();

  const serverQuiet = playing && hudViewModel.isConnectionStale;
  const showChat =
    !isPlayer ||
    chatMessages.length > 0 ||
    gameState.players.filter((p) => p.type === 'human').length > 1;

  return (
    <div className="min-h-screen bg-ground text-ink">
      <GameTopBar
        title={boardName}
        serverQuiet={serverQuiet}
        pressGuard={controlsPress.guard}
        onShowControls={controls.open}
      >
        {!isPlayer && <span className="text-base text-soft">Watching</span>}
        {(!isPlayer || !playing || watchingAfterElimination) && (
          <Button
            variant="secondary"
            size="sm"
            className="min-h-11!"
            onClick={() => navigate('/lobby')}
          >
            Back to lobby
          </Button>
        )}
        {isPlayer && !hasLeft && canResign && (
          <ResignButton
            guardDismiss={controlsPress.guardDismiss}
            othersPlayOn={playsOnAfterDeparture(gameState)}
            onResign={handleResign}
            disabled={!isConnectionActive}
            isResigning={isResigning}
            isConfirmOpen={isResignConfirmOpen}
            onConfirmOpenChange={setIsResignConfirmOpen}
          />
        )}
      </GameTopBar>

      <div className="grid gap-2 px-3 empty:hidden lg:px-[max(1rem,4vw)]">
        {/* Drop queued turns and timer warnings on pause or while awaiting a result. */}
        {(announceTurn || victoryState) && <DecisionAnnouncements {...announcements} />}

        {reconnectionBanner}
        {gameId === routeGameId &&
          !victoryState &&
          isFinalBoard(gameState) &&
          isConnectionActive && (
            <MissingResultNotice key={`missing-result-${gameId}`} onRetry={connection.reconnect} />
          )}
        {victoryState && isVictoryModalDismissed && gameId === routeGameId && !playback.ending && (
          <h2
            key={`board-${gameId}`}
            ref={boardTitleRef}
            tabIndex={-1}
            aria-live="polite"
            className={
              showingLastPosition ? 'text-base font-semibold' : 'sr-only focus:not-sr-only'
            }
          >
            {showingLastPosition ? 'Last known position' : 'Final board'}
          </h2>
        )}
        {isVictoryModalDismissed && !playback.ending && retryFinalBoard}
        {victoryState &&
          isVictoryModalDismissed &&
          showRematchActions &&
          !playback.ending &&
          pendingRematchRequest &&
          pendingRematchRequest.requesterId !== user?.id && (
            <RematchNotice
              key={`offer-${pendingRematchRequest.id}`}
              offer={pendingRematchRequest}
              reply={rematchReply}
              buttonRef={trackRematch}
              onReview={showVictoryModal}
            />
          )}

        {/* A held click must not answer a replacement offer. Keep the same
            controls when the server repeats the original offer. */}
        {!victoryState &&
          gameId === routeGameId &&
          aiFallback &&
          (!aiFallback.offerId || liveTurn) && (
            <OpponentNotice
              key={aiFallback.offerId}
              fallback={aiFallback}
              hostName={fallbackHost?.username}
              name={
                hudViewModel.players.find((p) => p.playerNumber === aiFallback.playerNumber)
                  ?.username ?? 'The computer'
              }
              status={aiFallbackStatus}
              userId={fallbackHost ? user?.id : undefined}
              respond={respondToAIFallback}
            />
          )}

        {gameEndedByAbandonment && (
          <StatusBanner
            variant="error"
            title="The game ended early"
            actions={
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => navigate('/lobby')}
              >
                Lobby
              </Button>
            }
          >
            A player lost their connection and did not come back in time.
          </StatusBanner>
        )}

        {victoryState && isVictoryModalDismissed && !playback.ending && availableRematch && (
          <StatusBanner
            variant="success"
            actions={
              <Button
                key={availableRematch.gameId}
                ref={trackRematch}
                type="button"
                size="sm"
                className="min-h-11"
                onClick={availableRematch.open}
              >
                {pendingRematchRequest ? 'Open previous rematch' : 'Open rematch'}
              </Button>
            }
          >
            A rematch is ready.
          </StatusBanner>
        )}

        {fatalGameError && (
          <StatusBanner
            variant="error"
            title={fatalGameError.message}
            actions={
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={() => setFatalGameError(null)}
              >
                Dismiss
              </Button>
            }
          >
            {process.env.NODE_ENV === 'development' && fatalGameError.technical ? (
              <div className="font-mono text-xs">Technical: {fatalGameError.technical}</div>
            ) : null}
          </StatusBanner>
        )}
      </div>

      <VictoryModal
        isOpen={!!victoryState && !playback.ending && !isVictoryModalDismissed}
        gameResult={announcedResult}
        viewModel={victoryViewModel}
        gameEndExplanation={gameEndExplanation}
        key={routeGameId}
        reviewPosition={gameState}
        onReview={
          // The result can arrive first. A retained live board cannot
          // verify the last move or the final position of this recording.
          victoryState &&
          gameId === routeGameId &&
          canOfferReview(gameState, victoryState, 'hosted') &&
          isFinalBoard(gameState)
            ? (signal) =>
                loadOnlineReview(
                  {
                    ...gameState,
                    // A corrected draw or abandonment can clear a previous winner.
                    winner: victoryState.winner,
                  },
                  signal,
                  announcedResult?.reason,
                  announcedResult?.finalScore,
                  user?.id
                )
            : undefined
        }
        onClose={dismissVictoryModal}
        onReturnToLobby={() => navigate('/lobby')}
        {...(availableRematch && { availableRematch })}
        {...(showRematchActions && {
          ...(roomSupportsRematch(gameState) && { onRequestRematch: requestRematch }),
          onAcceptRematch: acceptRematch,
          onDeclineRematch: declineRematch,
        })}
        {...(showRematchActions && rematchStatus && { rematchStatus })}
        {...(user?.id && { currentUserId: user.id })}
      />

      {isPlayer && (
        <TimedChoiceDialog
          boardType={boardType}
          choice={
            // First let the move that led to the question arrive. It takes under a second.
            pendingChoice && !playback.playing && !isAnsweredOnPage(pendingChoice)
              ? pendingChoice
              : null
          }
          deadline={choiceDeadline}
          onSelectOption={(choice, option) => respondToChoice(choice, option)}
        />
      )}

      <main {...boardDialogs.tableGuard} id="main-content" data-online-game="">
        <GameTable
          viewModel={hudViewModel}
          nearPlayer={myPlayer?.playerNumber ?? 1}
          board={
            <div className="flex min-w-0 justify-center overflow-clip">
              <BoardView
                boardType={boardType}
                board={shownBoard}
                viewModel={boardViewModel}
                selectedPosition={boardMarks.selected}
                validTargets={boardMarks.targets}
                dispatchCellClick={placementGesture.dispatchCellClick}
                touchKey={
                  holdsPresses || playback.playing ? undefined : boardHandlers.placementTouchKey
                }
                onCellClick={unlessHeld(boardDialogs.press)}
                stackDrag={stackDrag}
                ringToLeave={holdsPresses ? undefined : ringToLeave.shown}
                onCellDoubleClick={unlessHeld((pos) => handleBackendCellDoubleClick(pos, board))}
                onCellContextMenu={unlessHeld((pos) => handleBackendCellContextMenu(pos, board))}
                onCellLongPress={unlessHeld((pos) => handleBackendCellContextMenu(pos, board))}
                onClearSelection={canUnpick ? clearPendingRingPlacement : undefined}
                onShowKeyboardHelp={() => setShowBoardControls(true)}
                isSpectator={!isPlayer}
                pendingAnimation={playback.animation}
                claim={playback.claim}
                leaving={playback.leaving}
                onAnimationComplete={playback.onAnimationComplete}
                chainCapturePath={playback.playing ? undefined : chainCapturePath}
                shakingCellKey={shakingCellKey}
                pendingRingPlacement={
                  pendingRingPlacement && {
                    positionKey: pendingRingPlacement.positionKey,
                    count: pendingRingPlacement.currentCount,
                    playerNumber: gameState.currentPlayer,
                  }
                }
                showMovementGrid={showMovementGrid}
                showCoordinateLabels={showCoordinateLabels}
                squareRankFromBottom={isSquare}
                decisionHighlights={boardMarks.highlights}
              />
            </div>
          }
          guide={
            <BackendTurnGuide
              gameState={gameState}
              viewModel={hudViewModel}
              helpContext={helpContext}
              mySeat={myPlayer?.playerNumber}
              isMyTurn={isMyTurn}
              isConnected={isConnectionActive}
              isSendingMove={isSendingMove}
              onReconnect={retryAtBoard}
              onRetryPass={retryPass}
              movingAutomatically={movingAutomatically}
              result={turnStatus}
              validMoves={Array.isArray(validMoves) ? validMoves : []}
              pendingChoice={pendingChoice}
              onChoose={respondToChoice}
              selected={selected || backendMustMoveFrom}
              landings={validTargets}
              showValidTargets={showValidTargets}
              placement={pendingRingPlacement}
              ringToLeave={ringToLeave.shown}
              onPlacementCount={choosePlacementCount}
              onCancelPlacement={clearPendingRingPlacement}
              mustPay={!pendingChoice && decisionHighlights?.choiceKind === 'ring_elimination'}
              optionalStep={optionalStep}
              onDecline={unlessHeld(declineOptionalStep)}
              controlsOpen={showBoardControls}
              guardDismiss={controlsPress.guardDismiss}
              onSwapColours={
                canSwapColours
                  ? unlessHeld(() =>
                      submitMove({ type: 'swap_sides', to: { x: 0, y: 0 } } as PartialMove)
                    )
                  : undefined
              }
              warning={holdsPresses ? null : invalidMoveMessage}
              isTimeNearlyUp={isTimeNearlyUp}
              autoResolved={decisionAutoResolved}
              thinkingAI={thinkingAI}
            />
          }
          tools={
            <>
              {/* A late check must not move a different cell under a tap. */}
              {serverQuiet && (
                <StatusBanner variant="warning" className="mb-2">
                  The game server has been quiet for a while, so this picture may be out of date.
                </StatusBanner>
              )}
              {awaitedOpponents.length > 0 && !gameEndedByAbandonment && !victoryState && (
                <StatusBanner variant="warning" className="mb-2 [overflow-wrap:anywhere]">
                  {awaitedOpponents.length === 1
                    ? `${awaitedOpponents[0].username || 'A player'} has lost their connection. Waiting for them to come back…`
                    : `${awaitedOpponents.length} players have lost their connection. Waiting for them to come back…`}
                </StatusBanner>
              )}
              {showChat && (
                <ChatPanel
                  messages={chatMessages}
                  draft={chatInput}
                  onDraftChange={setChatInput}
                  onSend={handleChatSubmit}
                />
              )}
              <BackendGameTools
                viewerId={user?.id}
                open={showAdvancedSidebarPanels}
                onToggle={setShowAdvancedSidebarPanels}
                gameId={gameId}
                gameState={gameState}
                victoryState={victoryState}
                ringGoal={hudViewModel.victoryProgress?.ringElimination.threshold}
                pointsGoal={hudViewModel.victoryProgress?.points?.threshold}
                territoryGoal={hudViewModel.victoryProgress?.territory.threshold}
                boardOptions={[
                  {
                    label: 'Mark the spaces I can use',
                    checked: showValidTargets,
                    onChange: setShowValidTargets,
                  },
                  {
                    label: 'Draw the lines stacks move along',
                    checked: showMovementGrid,
                    onChange: setShowMovementGrid,
                  },
                  {
                    label: 'Show the names of rows and columns',
                    checked: showCoordinateLabels,
                    onChange: setShowCoordinateLabels,
                  },
                ]}
                eventLog={toEventLogViewModel(
                  gameState.history,
                  showSystemEventsInLog ? eventLog : [],
                  victoryState,
                  {
                    boardType,
                    rulesOptions: gameState.rulesOptions,
                    scoreEnding: finalScoring,
                    squareRankFromBottom: isSquare,
                  }
                )}
                showTechnicalNotes={showSystemEventsInLog}
                onToggleTechnicalNotes={setShowSystemEventsInLog}
                evaluationHistory={!isPlayer || victoryState ? evaluationHistory : null}
              />
            </>
          }
        />
      </main>

      <RingPlacementCountDialog
        isOpen={!!ringPlacementCountPrompt}
        maxCount={ringPlacementCountPrompt?.maxCount ?? 1}
        legalCounts={ringPlacementCountPrompt?.placeMovesAtPos.map((m) => m.placementCount ?? 1)}
        onDismissPress={controlsPress.rememberDismiss}
        isStackPlacement={ringPlacementCountPrompt?.hasStack ?? false}
        onClose={closeRingPlacementPrompt}
        onConfirm={handleConfirmRingPlacementCount}
      />

      <LastStackDialog {...boardDialogs.lastStack} />

      <RecoveryLineChoiceDialog
        boardType={boardType}
        choices={recoveryChoices}
        onChoose={resolveRecoveryChoice}
      />

      <TerritoryRegionChoiceDialog
        {...boardDialogs.areas(territoryRegionPrompt)}
        boardType={boardType}
        reasonFor={(spaces) =>
          whoIsMissing(
            gameState.board,
            spaces,
            (seat) =>
              hudViewModel.players.find((p) => p.playerNumber === seat)?.username ??
              `Player ${seat}`
          )
        }
        onClose={closeTerritoryRegionPrompt}
        onConfirm={handleConfirmTerritoryRegion}
      />

      {showBoardControls && (
        <BoardControlsOverlay mode={isPlayer ? 'backend' : 'spectator'} {...controls.dialog} />
      )}
    </div>
  );
};

function DelayedEndingAction({ children }: { children: React.ReactNode }) {
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    // Normally both messages arrive together. Never retry automatically.
    const timer = window.setTimeout(() => setVisible(true), 2000);
    return () => window.clearTimeout(timer);
  }, []);
  return visible ? children : null;
}

function MissingResultNotice({ onRetry }: { onRetry: () => void }) {
  return (
    <DelayedEndingAction>
      <StatusBanner
        variant="warning"
        actions={
          <Button type="button" variant="secondary" size="sm" onClick={onRetry}>
            Retry result
          </Button>
        }
      >
        The game has ended, but the result hasn’t arrived.
      </StatusBanner>
    </DelayedEndingAction>
  );
}
