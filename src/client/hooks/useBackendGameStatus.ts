/**
 * @fileoverview useBackendGameStatus Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for backend game status state.
 * It manages UI state for game status, modals, and resignation, not rules logic.
 *
 * Canonical SSoT:
 * - Victory conditions: `src/shared/engine/aggregates/Victory.ts`
 * - Orchestrator: `src/shared/engine/orchestration/turnOrchestrator.ts`
 *
 * This adapter:
 * - Tracks fatal game error state
 * - Tracks victory modal dismissal state
 * - Manages resignation confirmation state
 * - Handles resignation API calls with telemetry
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/BACKEND_GAME_HOST_DECOMPOSITION_PLAN.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { useState, useEffect, useCallback, useLayoutEffect, useMemo, useRef } from 'react';
import { toast } from 'react-hot-toast';
import { gameApi } from '../services/api';
import { isPlayerEliminated } from '../../shared/engine/aggregates/VictoryAggregate';
import type { GameState, GameResult } from '../../shared/types/game';
import { departureOf, playsOnAfterDeparture } from '../../shared/engine/departures';
import type { RulesUxWeirdStateType } from '../../shared/telemetry/rulesUxEvents';
import { placesFor } from '../adapters/finalPlaces';
import { hasFinalScore } from '../utils/roomResult';
import { finalPointTable, scoreEnding } from '../utils/scoreEnding';
import { sendRulesUxEvent } from '../utils/rulesUxTelemetry';

/**
 * Fatal game error state.
 */
export interface FatalGameError {
  message: string;
  technical?: string;
}

/**
 * Dependencies required by the game status hook.
 */
export interface UseBackendGameStatusDeps {
  /** Game ID from the backend */
  gameId: string | null;
  /** Current uninterrupted connection with a confirmed board. */
  boardSession: AbortSignal | null;
  /** Current game state */
  gameState: GameState | null;
  /** Victory/end state */
  victoryState: GameResult | null;
  /** Route game ID (from URL params) */
  routeGameId: string;
  /** Account that can confirm resignation on this screen. */
  viewerId?: string | undefined;
  /** Current weird state type (for telemetry) */
  weirdStateType: RulesUxWeirdStateType | 'none';
  /** Timestamp when weird state was first seen (for telemetry) */
  weirdStateFirstSeenAt: number | null;
  /** Set of weird state types already reported for resignation */
  weirdStateResignReported: Set<string>;
  /** Mark a weird state type as reported */
  markWeirdStateResignReported: (type: string) => void;
}

/**
 * Return type for useBackendGameStatus hook.
 */
export interface UseBackendGameStatusReturn {
  /** Fatal error state */
  fatalGameError: FatalGameError | null;
  /** Set fatal error */
  setFatalGameError: (error: FatalGameError | null) => void;
  /** Whether the victory modal has been dismissed */
  isVictoryModalDismissed: boolean;
  /** Dismiss the victory modal */
  dismissVictoryModal: () => void;
  /** Bring the dismissed result back */
  showVictoryModal: () => void;
  /** Whether this session can still offer resignation. */
  canResign: boolean;
  /** An eliminated seat may watch a continuing room or return to the lobby. */
  watchingAfterElimination: boolean;
  /** Whether a resignation is in progress */
  isResigning: boolean;
  /** Whether the server took the resignation, though the game may go on. */
  hasResigned: boolean;
  /** Whether the resign confirmation dialog is open */
  isResignConfirmOpen: boolean;
  /** Set whether the resign confirmation dialog is open */
  setIsResignConfirmOpen: (open: boolean) => void;
  /** Handle resignation */
  handleResign: () => Promise<void>;
}

/**
 * Custom hook for managing backend game status state.
 *
 * Handles:
 * - Fatal game error state
 * - Victory modal dismissal
 * - Resignation flow with telemetry
 *
 * Extracted from BackendGameHost to reduce component complexity.
 *
 * @param deps - Dependencies including game state and telemetry callbacks
 * @returns Object with status state and actions
 */
export function useBackendGameStatus(deps: UseBackendGameStatusDeps): UseBackendGameStatusReturn {
  const {
    boardSession,
    gameId,
    gameState,
    victoryState,
    routeGameId,
    viewerId,
    weirdStateType,
    weirdStateFirstSeenAt,
    weirdStateResignReported,
    markWeirdStateResignReported,
  } = deps;

  // Fatal game error state
  const [fatalGameError, setFatalGameError] = useState<FatalGameError | null>(null);

  // Victory modal dismissal state
  const [isVictoryModalDismissed, setIsVictoryModalDismissed] = useState(false);

  // Route changes can precede the socket's new board. Only a matching active
  // game may own a confirmation, including when returning to the same room.
  const playing = gameId === routeGameId && gameState?.gameStatus === 'active' && !victoryState;
  const viewer = gameState?.players.find((player) => player.id === viewerId);
  const multiplayer = playing && gameState.players.length > 2;
  const eliminated = multiplayer && !!viewer && isPlayerEliminated(gameState, viewer.playerNumber);
  const departure = playing && viewer ? departureOf(gameState, viewer.playerNumber) : undefined;
  const eligible = playing && !!viewerId && viewer?.type === 'human' && !eliminated && !departure;
  // A recorded departure retires the button but can still confirm this
  // player's in-flight request. Changing rooms or viewers retires both.
  const room = useMemo(() => ({ routeGameId, viewerId }), [routeGameId, viewerId]);
  const leftByResignation =
    departure === 'resign' && !!gameState && playsOnAfterDeparture(gameState);
  const session = useMemo(
    () => ({ room, eligible, leftByResignation }),
    [room, eligible, leftByResignation]
  );
  const confirmed = !!boardSession && !boardSession.aborted;
  const active = useRef<typeof session | null>(null);
  const submitted = useRef<typeof session | null>(null);
  const [resigning, setResigning] = useState<typeof session | null>(null);
  const [resigned, setResigned] = useState<typeof session | null>(null);
  // An in-flight HTTP request outlives a reconnect. Unsubmitted intent does not.
  const confirmation = useMemo(() => ({ session, boardSession }), [session, boardSession]);
  const [confirming, setConfirming] = useState<typeof confirmation | null>(null);
  useLayoutEffect(() => {
    active.current = session;
    return () => {
      active.current = null;
    };
  }, [session]);
  const setIsResignConfirmOpen = useCallback(
    (open: boolean) => {
      if (active.current !== session || !session.eligible || submitted.current === session) return;
      if (open && (!boardSession || boardSession.aborted)) return;
      setConfirming(open ? confirmation : null);
    },
    [session, boardSession, confirmation]
  );

  // Rejoining can repeat game_over in a new object. Only reopen for a
  // changed result. Multiplier totals arrive separately on the board and
  // must follow seat numbers even when the new roster is in another order.
  const scores = useMemo(() => {
    if (!victoryState) return null;
    const board = gameState?.id === routeGameId ? gameState : undefined;
    const table = finalPointTable(victoryState, board);
    const score = victoryState.finalScore;
    // Older results get their places from the board. Compare what the
    // player sees, including whether a departure is now known to be a timeout.
    const places =
      !board || hasFinalScore(victoryState, board.players.length)
        ? placesFor(victoryState, board)
        : undefined;
    const departures = [...(places?.left ?? [])]
      .sort()
      .map((seat) => [seat, !!board && departureOf(board, seat) === 'timeout']);
    return JSON.stringify([
      score?.ringsEliminated,
      score?.territorySpaces,
      score?.ringsRemaining,
      places?.ranks,
      departures,
      [...(places?.eliminationOrderUnknown ?? [])].sort(),
      table?.target,
      table && Object.fromEntries(table.totals),
      scoreEnding(victoryState, board),
    ]);
  }, [gameState, routeGameId, victoryState]);
  useEffect(() => {
    setIsVictoryModalDismissed(false);
  }, [routeGameId, victoryState?.reason, victoryState?.winner, scores]);

  // Dismiss victory modal
  const dismissVictoryModal = useCallback(() => {
    setIsVictoryModalDismissed(true);
  }, []);
  const showVictoryModal = useCallback(() => setIsVictoryModalDismissed(false), []);

  // Handle resignation with telemetry
  const handleResign = useCallback(async () => {
    if (!boardSession || boardSession.aborted) return;
    if (!gameId || !session.eligible || active.current !== session || submitted.current === session)
      return;

    // Lock before the next render so two clicks cannot submit twice.
    submitted.current = session;
    setConfirming(null);
    setResigning(session);
    const submittedAt = Date.now();
    try {
      await gameApi.leaveGame(gameId, 'active', session.room.viewerId);
    } catch (err) {
      if (active.current !== session) return;
      submitted.current = null;
      const message = err instanceof Error ? err.message : 'Failed to resign';
      toast.error(message);
      setResigning(null);
      return;
    }
    const current = active.current;
    if (current?.room !== session.room) return;
    if (current === session || current.leftByResignation) {
      setResigned(current);
      toast.success(
        gameState && playsOnAfterDeparture(gameState)
          ? 'You have left the game. The others play on.'
          : 'You have resigned from the game.'
      );
    }

    // The final socket snapshot can precede a successful reply. Count that
    // resignation for this room without showing a toast over the result.
    if (
      !gameState?.boardType ||
      !gameState.players.length ||
      !weirdStateType ||
      weirdStateType === 'none' ||
      weirdStateResignReported.has(weirdStateType)
    )
      return;

    let aiDifficulty = 0;
    for (const player of gameState.players) {
      if (player.type !== 'ai') continue;
      const difficulty = player.aiProfile?.difficulty ?? player.aiDifficulty;
      if (
        typeof difficulty === 'number' &&
        Number.isFinite(difficulty) &&
        difficulty > aiDifficulty
      ) {
        aiDifficulty = difficulty;
      }
    }
    const secondsSinceWeirdState =
      typeof weirdStateFirstSeenAt === 'number'
        ? Math.max(0, Math.round((submittedAt - weirdStateFirstSeenAt) / 1000))
        : undefined;
    markWeirdStateResignReported(weirdStateType);
    void sendRulesUxEvent(
      {
        type: 'rules_weird_state_resign',
        boardType: gameState.boardType,
        numPlayers: gameState.players.length,
        ...(aiDifficulty > 0 && { aiDifficulty }),
        weirdStateType,
        ...(secondsSinceWeirdState !== undefined && { secondsSinceWeirdState }),
      },
      session.room.viewerId
    );
  }, [
    boardSession,
    gameId,
    session,
    gameState,
    weirdStateType,
    weirdStateFirstSeenAt,
    weirdStateResignReported,
    markWeirdStateResignReported,
  ]);

  return {
    fatalGameError,
    setFatalGameError,
    isVictoryModalDismissed,
    dismissVictoryModal,
    showVictoryModal,
    canResign: eligible && confirmed,
    watchingAfterElimination: eliminated && confirmed,
    isResigning: resigning === session,
    hasResigned: resigned === session || leftByResignation,
    isResignConfirmOpen: eligible && confirmed && confirming === confirmation,
    setIsResignConfirmOpen,
    handleResign,
  };
}

export default useBackendGameStatus;
