import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { toast } from 'react-hot-toast';
import { v4 as uuid } from 'uuid';
import { GameIdParamSchema } from '../../shared/validation/schemas';
import { edgesOf } from '../../shared/engine/joinedEdges';
import { rematchIdForAttempt } from '../../shared/validation/websocketSchemas';
import { isValidPosition } from '../../shared/engine/validators/utils';
import {
  reportClientError,
  isErrorReportingEnabled,
  extractErrorMessage,
} from '../utils/errorReporting';
import { roomResult, roomSupportsRematch } from '../utils/roomResult';
import { SocketGameConnection } from '../services/GameConnection';
import { automaticStep } from '../hooks/useAutoAdvancePhases';
import { matchesChoiceWarning } from '../hooks/useDecisionCountdown';
import { useOpponentPresence, type DisconnectedPlayer } from '../hooks/useOpponentPresence';
import { ServerUnreachableError } from '../services/socketSession';
import type {
  GameConnection,
  GameEventHandlers,
  ConnectionStatus as DomainConnectionStatus,
} from '../domain/GameAPI';
import {
  BoardState,
  GameState,
  Move,
  PlayerChoice,
  LineRewardChoice,
  RingEliminationChoice,
  Position,
  GameResult,
  RingStack,
  MarkerInfo,
  Territory,
} from '../../shared/types/game';
import type {
  WebSocketErrorPayload,
  GameStateUpdateMessage,
  GameOverMessage,
  ChatMessageServerPayload,
  ChatMessagePersisted,
  ChatHistoryPayload,
  AIFallbackMeta,
  DecisionAutoResolvedMeta,
  DecisionPhaseTimeoutWarningPayload,
  RematchRequestPayload,
  RematchResponsePayload,
  PositionEvaluationPayload,
  PlayerDisconnectedPayload,
  PlayerReconnectedPayload,
} from '../../shared/types/websocket';

export type ConnectionStatus = DomainConnectionStatus;

export type { DisconnectedPlayer };

export type AIFallbackStatus = 'idle' | 'sending' | 'failed';

// This bounds confirmation of the host's choice, not the AI's thinking time.
const FALLBACK_CONFIRMATION_MS = 30_000;
// The board ignores presses while a move is on its way. A lost answer must not lock it.
const MOVE_CONFIRMATION_MS = 10_000;
interface LiveFallback {
  offer: AIFallbackMeta;
  timer: ReturnType<typeof setTimeout> | null;
}

function cancelFallbackWait(pending: LiveFallback | null) {
  if (pending?.timer == null) return;
  clearTimeout(pending.timer);
  pending.timer = null;
}

// Give the server one offer lifetime to confirm a request. Never resend on timeout.
const REMATCH_CONFIRMATION_MS = 30_000;
type RematchRequestStatus = 'requesting' | 'unconfirmed' | null;

interface ActiveRematch {
  offer: RematchRequestPayload;
  reply: 'accept' | 'decline' | 'waiting' | null;
}

type DiscardReason = 'failed' | 'superseded';
type MoveDiscard = (reason: DiscardReason) => void;

interface PendingSend {
  board: GameState;
  onDiscard: MoveDiscard | undefined;
  passKey: string | null;
}

interface GameContextType {
  gameId: string | null;
  gameState: GameState | null;
  /** Active snapshots since the last successful join. Aborted immediately on loss. */
  boardSession: AbortSignal | null;
  /**
   * Optional list of valid moves for the current player, as provided by the
   * backend GameEngine in the latest game_state payload. Currently this is
   * primarily intended for highlighting legal targets in the UI.
   */
  validMoves: Move[] | null;
  isConnecting: boolean;
  error: string | null;
  /**
   * When defined, contains the terminal GameResult for the current game.
   * This is set in response to the server-emitted game_over event.
   */
  victoryState: GameResult | null;
  connectToGame: (gameId: string) => Promise<void>;
  disconnect: () => void;

  // Choice handling
  pendingChoice: PlayerChoice | null;
  /** The server still expects a decision but its options could not be displayed. */
  choiceUnavailable: boolean;
  /**
   * Deadline timestamp (ms since epoch) when the current choice will time out,
   * or null if no explicit timeout was provided by the server.
   */
  choiceDeadline: number | null;
  respondToChoice: (choice: PlayerChoice, selectedOption: unknown) => void;

  // The callback stays on the client. Only a failed submission can offer
  // another try. A newer board or an ignored tap retires the old intent.
  submitMove: (
    partialMove: Omit<Move, 'id' | 'timestamp' | 'thinkTime' | 'moveNumber'>,
    onDiscard?: MoveDiscard
  ) => void;
  submitMoveById: (moveId: string) => void;
  /** The player's move has left, and the server has neither shown its result nor refused it. */
  isSendingMove: boolean;

  // Chat
  sendChatMessage: (text: string) => boolean;
  chatMessages: { sender: string; text: string }[];
  connectionStatus: ConnectionStatus;
  firstBoardAttempt: number;
  /** Timestamp of the most recent game_state heartbeat (ms since epoch). */
  lastHeartbeatAt: number | null;
  /** Summary of the most recently auto-resolved decision, if any, for the latest update. */
  decisionAutoResolved: DecisionAutoResolvedMeta | null;
  /** Set while the latest AI move came from a weaker engine than its level promises. */
  aiFallback: AIFallbackMeta | null;
  aiFallbackStatus: AIFallbackStatus;
  respondToAIFallback: (offerId: string, action: 'local' | 'retry') => void;
  /**
   * Optional payload for an in-progress decision-phase timeout warning, if the
   * server has indicated that a pending decision is approaching auto-resolution.
   */
  decisionPhaseTimeoutWarning: DecisionPhaseTimeoutWarningPayload | null;

  // Rematch
  /** Pending rematch request, if any. */
  pendingRematchRequest: RematchRequestPayload | null;
  rematchReply: ActiveRematch['reply'];
  rematchRequestStatus: RematchRequestStatus;
  /** Request a rematch for the current completed game. */
  requestRematch: () => void;
  /** Accept a pending rematch request. */
  acceptRematch: (requestId: string) => void;
  /** Decline a pending rematch request. */
  declineRematch: (requestId: string) => void;
  /** ID of the new game created from an accepted rematch, if any. */
  rematchGameId: string | null;
  /** Last terminal status received for a rematch request, if any. */
  rematchLastStatus: 'accepted' | 'declined' | 'expired' | null;
  /** Streaming AI evaluation history for the current game (analysis mode). */
  evaluationHistory: PositionEvaluationPayload['data'][];

  // Opponent connection state (Wave 2.2)
  /**
   * List of players who have disconnected from the game but may still reconnect.
   * Cleared on room connection loss, game end, or the player returning to the room.
   */
  disconnectedOpponents: DisconnectedPlayer[];
  /**
   * Derived flag: true if the game ended due to abandonment (reconnection timeout).
   * Consumers can use this to show appropriate game-over messaging.
   */
  gameEndedByAbandonment: boolean;
}

const GameContext = createContext<GameContextType | null>(null);

// Analysis requests run independently of gameplay. Keep one response per
// move in board order even when a slower, earlier evaluation finishes last.
function mergeEvaluation(
  history: PositionEvaluationPayload[],
  incoming: PositionEvaluationPayload
) {
  const move = incoming.data.moveNumber;
  const index = history.findIndex((sample) => sample.data.moveNumber >= move);
  if (index === -1) return [...history, incoming];

  const prior = history[index];
  const duplicate = prior.data.moveNumber === move;
  if (duplicate) {
    const before = Date.parse(prior.timestamp);
    const after = Date.parse(incoming.timestamp);
    if (Number.isFinite(before) && (!Number.isFinite(after) || after < before)) return history;
  }
  const next = history.slice();
  next.splice(index, duplicate ? 1 : 0, incoming);
  return next;
}

// Validate socket rows before reserving an ID. A later history or live event may repair it.
function isNonBlankId(id: unknown): id is string {
  return typeof id === 'string' && id.trim().length > 0;
}

// A payment can arrive before the jump appears on the board. Check the
// offer itself. Older prompts without a cost or move ID allow a manual press.
function validPayment(
  option: RingEliminationChoice['options'][number],
  context: RingEliminationChoice['eliminationContext']
): boolean {
  const { moveId, capHeight, totalHeight, ringsToEliminate: cost } = option;
  if (moveId !== undefined && !isNonBlankId(moveId)) return false;
  if (!Number.isSafeInteger(capHeight) || capHeight < 1) return false;
  if (!Number.isSafeInteger(totalHeight) || totalHeight < capHeight) return false;
  switch (context) {
    case 'line':
    case 'recovery':
      return cost === undefined || cost === 1;
    case 'territory':
    case 'forced':
      return cost === undefined || cost === capHeight;
    case undefined:
      return cost === undefined || cost === 1 || cost === capHeight;
    default:
      return false;
  }
}

// A press identifies a cell. The server looks up the move by ID first,
// then falls back to x,y. Both lookups must identify just one option.
function hasDistinctPaymentTargets(
  options: RingEliminationChoice['options'],
  board?: BoardState
): boolean {
  const ids = new Set<string>();
  const cells = new Set<string>();
  for (const { moveId, stackPosition: pos } of options) {
    if (moveId !== undefined) {
      if (ids.has(moveId)) return false;
      ids.add(moveId);
    }
    if (board) {
      const hex = board.type === 'hex8' || board.type === 'hexagonal';
      if (!hex && pos.z !== undefined) return false;
      if (!isValidPosition(pos, board.type, board.size)) return false;
    }
    // Axial and cube coordinates can refer to the same hex.
    const key = `${pos.x},${pos.y}`;
    if (cells.has(key)) return false;
    cells.add(key);
  }
  return true;
}

const point = (p: Position) =>
  Number.isInteger(p?.x) && Number.isInteger(p.y) && (p.z === undefined || Number.isInteger(p.z));
const points = (list: Position[]) => Array.isArray(list) && list.every(point);

// The server resolves the move ID before the reward type. Each free segment
// must have its own ID even though all of them use the same rules option.
function hasUsableLineReward({ options, segments, linePositions }: LineRewardChoice): boolean {
  if (linePositions !== undefined && !points(linePositions)) return false;
  if (segments === undefined || (Array.isArray(segments) && segments.length === 0)) {
    return options.every((option) => typeof option === 'string');
  }
  if (!Array.isArray(segments) || segments.length !== options.length) return false;
  const ids = new Set<string>();
  for (const [index, segment] of segments.entries()) {
    if (!isNonBlankId(segment?.optionId) || ids.has(segment.optionId)) return false;
    ids.add(segment.optionId);
    if (!points(segment.positions) || !segment.positions.length) return false;
    if (typeof segment.isCollapseAll !== 'boolean') return false;
    const reward = segment.isCollapseAll
      ? 'option_1_collapse_all_and_eliminate'
      : 'option_2_min_collapse_no_elimination';
    if (options[index] !== reward) return false;
  }
  return true;
}

// The board highlights and dialog must use the same complete offer. Filtering
// out a broken alternative could make a different move look compulsory.
function hasUsableOptions(choice: PlayerChoice, board?: BoardState): boolean {
  if (
    !Array.isArray(choice.options) ||
    choice.options.length === 0 ||
    choice.options.some((option) => option == null)
  )
    return false;
  switch (choice.type) {
    case 'line_order':
      return choice.options.every((option) => points(option.markerPositions));
    case 'line_reward_option':
      return hasUsableLineReward(choice);
    case 'region_order':
      return choice.options.every(
        (option) =>
          point(option.representativePosition) &&
          (option.spaces === undefined || points(option.spaces))
      );
    case 'ring_elimination':
      return (
        choice.options.every(
          (option) => point(option.stackPosition) && validPayment(option, choice.eliminationContext)
        ) && hasDistinctPaymentTargets(choice.options, board)
      );
    case 'capture_direction':
      return choice.options.every(
        (option) => point(option.targetPosition) && point(option.landingPosition)
      );
    default:
      return true;
  }
}

function isReadableChat(row: ChatMessagePersisted) {
  return (
    isNonBlankId(row.id) && typeof row.username === 'string' && typeof row.message === 'string'
  );
}

function chatEntry(timestamp: unknown, sender: string, text: string) {
  const time = typeof timestamp === 'string' ? Date.parse(timestamp) : NaN;
  return { time: Number.isFinite(time) ? time : Infinity, message: { sender, text } };
}

// Hydrate a BoardState coming over the wire, where Maps have been
// serialized to plain objects.
function hydrateBoardState(rawBoard: Record<string, unknown> | null | undefined): BoardState {
  if (!rawBoard) {
    // RR-FIX-2026-01-15: Log when returning empty fallback board - this can cause blank board display.
    console.error(
      '[GameContext] hydrateBoardState received null/undefined rawBoard, returning empty fallback'
    );
    // Fallback empty board; callers should guard against this.
    return {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 0,
      type: 'square8',
    };
  }

  const rawStacks = (rawBoard.stacks || {}) as Record<string, RingStack>;
  const rawMarkers = (rawBoard.markers || {}) as Record<string, MarkerInfo>;
  const rawCollapsed = (rawBoard.collapsedSpaces || {}) as Record<string, number>;
  const rawTerritories = (rawBoard.territories || {}) as Record<string, Territory>;

  const stacks = new Map<string, RingStack>(Object.entries(rawStacks));
  const markers = new Map<string, MarkerInfo>(Object.entries(rawMarkers));
  const collapsedSpaces = new Map<string, number>(Object.entries(rawCollapsed));
  const territories = new Map<string, Territory>(Object.entries(rawTerritories));

  // RR-DEBUG-2026-01-15: Log hydration details to diagnose blank board issues
  const boardSize = rawBoard.size as number;
  if (!boardSize || boardSize < 1) {
    console.error('[GameContext] hydrateBoardState: Invalid board size after hydration:', {
      size: boardSize,
      type: rawBoard.type,
      stacksCount: stacks.size,
      markersCount: markers.size,
      collapsedCount: collapsedSpaces.size,
      rawBoardKeys: Object.keys(rawBoard),
    });
  }

  return {
    stacks,
    markers,
    collapsedSpaces,
    territories,
    formedLines: (rawBoard.formedLines || []) as BoardState['formedLines'],
    eliminatedRings: (rawBoard.eliminatedRings || {}) as BoardState['eliminatedRings'],
    size: rawBoard.size as number,
    type: rawBoard.type as BoardState['type'],
    ...edgesOf(rawBoard as Partial<BoardState>),
  };
}

function hydrateGameState(rawState: GameState | Record<string, unknown>): GameState {
  // Handle both wire-serialized payloads and already-typed GameState objects
  const state = rawState as GameState & Record<string, unknown>;
  return {
    ...state,
    board: hydrateBoardState(state.board as unknown as Record<string, unknown>),
  } as GameState;
}

export function GameProvider({
  children,
  viewerId,
}: {
  children: React.ReactNode;
  viewerId?: string | null;
}) {
  const [gameId, setGameId] = useState<string | null>(null);
  const [gameState, setGameState] = useState<GameState | null>(null);
  // Submissions belong to the rendered board. The socket is reused across
  // rooms and can receive another snapshot before React renders it.
  const activeBoard = useRef<GameState | null>(null);
  // A second press can arrive before React renders the pending move.
  const pendingSend = useRef<PendingSend | null>(null);
  const shortcutInterrupted = useRef(false);
  const [awaitingMove, setAwaitingMove] = useState<PendingSend | null>(null);
  const cancelMove = useCallback((reason: DiscardReason) => {
    const pending = pendingSend.current;
    pendingSend.current = null;
    setAwaitingMove(null);
    pending?.onDiscard?.(reason);
  }, []);
  // The socket connects before join_game returns. Keep the previous board
  // visible, but retire its actions even if React batches the whole reconnect.
  const liveSession = useRef<AbortController | null>(null);
  const [boardSession, setBoardSession] = useState<AbortSignal | null>(null);
  const retireSession = useCallback(() => {
    liveSession.current?.abort();
    liveSession.current = null;
    setBoardSession(null);
  }, []);
  const [validMoves, setValidMoves] = useState<Move[] | null>(null);
  const { disconnectedOpponents, presence } = useOpponentPresence();
  const [isConnecting, setIsConnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pendingChoice, setPendingChoice] = useState<PlayerChoice | 'unavailable' | null>(null);
  const choiceUnavailable = pendingChoice === 'unavailable';
  // The server can ask for a decision before it shows the move. Thinking time does not count.
  const isAsked = pendingChoice !== null && !choiceUnavailable;
  useEffect(() => {
    if (!choiceUnavailable) return;
    const id = 'incomplete-choice';
    toast.error('The choices did not load. Reload the page if they do not return.', { id });
    return () => {
      toast.dismiss(id);
    };
  }, [choiceUnavailable]);
  // Losing a reply may offer Retry pass. Only a player can send it again.
  useEffect(() => {
    if (!awaitingMove || isAsked) return;
    const timer = setTimeout(() => {
      if (pendingSend.current === awaitingMove) cancelMove('failed');
    }, MOVE_CONFIRMATION_MS);
    return () => clearTimeout(timer);
  }, [awaitingMove, isAsked, cancelMove]);
  const [choiceDeadline, setChoiceDeadline] = useState<number | null>(null);
  const [decisionPhaseTimeoutWarning, setDecisionPhaseTimeoutWarning] =
    useState<DecisionPhaseTimeoutWarningPayload | null>(null);
  // Events and clicks can arrive before the next render. A reissued prompt
  // has its own object even when the server reuses its choice ID.
  const liveChoice = useRef<{
    choice: PlayerChoice;
    sending: boolean;
    unavailable: boolean;
  } | null>(null);
  const updateChoice = useCallback((choice: PlayerChoice | null) => {
    const previous = liveChoice.current?.choice;
    if (previous && previous !== choice) {
      // The HUD reads the warning independently of the dialog countdown.
      // Clear only the retiring prompt's alert, including older events without an ID.
      setDecisionPhaseTimeoutWarning((warning) => {
        const data = warning?.data;
        return data && data.gameId === previous.gameId && matchesChoiceWarning(previous, data)
          ? null
          : warning;
      });
    }
    // Keep the identity for cancellation, but immediately retire every old
    // answer, even if the resend reused its ID in this same render batch.
    const unavailable = !!choice && !hasUsableOptions(choice, activeBoard.current?.board);
    liveChoice.current = choice ? { choice, sending: false, unavailable } : null;
    setPendingChoice(unavailable ? 'unavailable' : choice);
    setChoiceDeadline(!unavailable && choice?.timeoutMs ? Date.now() + choice.timeoutMs : null);
  }, []);
  const [victoryState, setVictoryState] = useState<GameResult | null>(null);
  const receivedChat = useRef(new Set<string>());
  const legacyMirror = useRef<ChatMessagePersisted | null>(null);
  const [chatEntries, setChatEntries] = useState<ReturnType<typeof chatEntry>[]>([]);
  // Reconnect history can overlap both older messages and live arrivals.
  // Stable sorting keeps the received order when timestamps tie.
  const chatMessages = useMemo(
    () => [...chatEntries].sort((a, b) => a.time - b.time).map((entry) => entry.message),
    [chatEntries]
  );
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>('disconnected');
  const [firstBoardAttempt, setFirstBoardAttempt] = useState(0);
  const [lastHeartbeatAt, setLastHeartbeatAt] = useState<number | null>(null);
  const [decisionAutoResolved, setDecisionAutoResolved] = useState<DecisionAutoResolvedMeta | null>(
    null
  );
  const [aiFallback, setAiFallback] = useState<AIFallbackMeta | null>(null);
  const [aiFallbackStatus, setAiFallbackStatus] = useState<AIFallbackStatus>('idle');
  // Socket updates and clicks can share a render batch. Keep the pending
  // decision across retransmissions, but retire it when the offer changes.
  const liveFallback = useRef<LiveFallback | null>(null);
  const updateFallback = useCallback((offer: AIFallbackMeta | null) => {
    const prior = liveFallback.current;
    if (prior && offer?.offerId && prior.offer.offerId === offer.offerId) {
      // A repeated snapshot creates a new object. Keep the one held by the
      // visible buttons until the offer actually changes, even before render.
      const shown = prior.offer;
      if (
        shown.hostId === offer.hostId &&
        shown.playerNumber === offer.playerNumber &&
        shown.aiTier === offer.aiTier &&
        shown.retryOnly === offer.retryOnly &&
        shown.reason === offer.reason
      )
        return;
      prior.offer = offer;
    } else {
      cancelFallbackWait(prior);
      liveFallback.current = offer?.offerId ? { offer, timer: null } : null;
      setAiFallbackStatus('idle');
    }
    setAiFallback(offer);
  }, []);
  // Leave the board visible on reconnect, but cancel automatic passes and
  // manual actions until the server sends the next authoritative snapshot.
  const retireLiveBoard = useCallback(() => {
    activeBoard.current = null;
    cancelMove('failed');
    retireSession();
    setValidMoves(null);
    // A return can be missed while offline.
    presence.clear();
    // Do not let an old click queue a response during reconnection.
    // The server reissues any surviving choice after its fresh snapshot.
    updateChoice(null);
    setDecisionPhaseTimeoutWarning(null);
  }, [cancelMove, presence, retireSession, updateChoice]);
  // A click and a room event can share a render. Use the same snapshot for both.
  const [rematch, setRematch] = useState<ActiveRematch | null>(null);
  const pendingRematchRequest = rematch?.offer ?? null;
  const activeRematch = useRef<ActiveRematch | null>(null);
  const rematchRequestBlocked = useRef(true);
  const updateRematch = useCallback((next: ActiveRematch | null) => {
    activeRematch.current = next;
    setRematch(next);
  }, []);
  const [rematchRequestStatus, setRematchRequestStatus] = useState<RematchRequestStatus>(null);
  const rematchWait = useRef<ReturnType<typeof setTimeout> | null>(null);
  const finishRematchRequest = useCallback(() => {
    if (rematchWait.current !== null) clearTimeout(rematchWait.current);
    rematchWait.current = null;
    setRematchRequestStatus(null);
  }, []);
  // A transport loss clears the buttons, but the answer may still arrive on rejoin.
  const rematchRequestId = useRef<string | undefined>(undefined);
  const retiredRematches = useRef(new Set<string>());
  const [rematchGameId, setRematchGameId] = useState<string | null>(null);
  const [rematchLastStatus, setRematchLastStatus] = useState<
    'accepted' | 'declined' | 'expired' | null
  >(null);
  const [evaluations, setEvaluations] = useState<PositionEvaluationPayload[]>([]);
  const evaluationHistory = useMemo(() => evaluations.map((sample) => sample.data), [evaluations]);
  const connectionRef = useRef<GameConnection | null>(null);
  const retryRef = useRef<'join' | 'rejoin' | null>(null);
  const joinedRoom = useRef<'waiting' | 'started' | null>(null);
  const startedSeats = useRef<number | undefined>(undefined);
  // A join starts before the server supplies the first board. Track the
  // request separately from the displayed game, including same-room retries.
  const requestedGame = useRef<{
    gameId: string;
    viewerId: string | null | undefined;
    failed: boolean;
  } | null>(null);

  const disconnect = useCallback(() => {
    retireLiveBoard();
    requestedGame.current = null;
    joinedRoom.current = null;
    retryRef.current = null;
    startedSeats.current = undefined;
    if (connectionRef.current) {
      connectionRef.current.disconnect();
    }
    setGameId(null);
    rematchRequestBlocked.current = true;
    setGameState(null);
    setIsConnecting(false);
    setError(null);
    setVictoryState(null);
    receivedChat.current.clear();
    legacyMirror.current = null;
    setChatEntries([]);
    setConnectionStatus('disconnected');
    setLastHeartbeatAt(null);
    setDecisionAutoResolved(null);
    updateFallback(null);
    updateRematch(null);
    finishRematchRequest();
    retiredRematches.current.clear();
    rematchRequestId.current = undefined;
    setRematchGameId(null);
    setRematchLastStatus(null);
    setEvaluations([]);
  }, [updateFallback, retireLiveBoard, updateRematch, finishRematchRequest]);

  const getConnection = useCallback((): GameConnection => {
    if (connectionRef.current) {
      return connectionRef.current;
    }

    const isCurrentGame = (id: string | undefined) => !!id && id === requestedGame.current?.gameId;

    // Once joined, only an active board can receive a decision. Read the
    // latest snapshot synchronously because socket events can share a render.
    // Keep accepting early prompts on the initial join.
    const acceptsDecision = () => !joinedRoom.current || activeBoard.current !== null;

    // Older result messages can omit the board ID. If the server supplies
    // both identities, they must agree before we touch the current room.
    const matchesRoom = (data: GameStateUpdateMessage['data'] | GameOverMessage['data']) =>
      isCurrentGame(data?.gameId) &&
      (data.gameState?.id === undefined || data.gameState.id === data.gameId);

    // Keep the latest roster and room status across result-only events.
    // A completed room can still have abandonment as its outcome.
    const receiveBoard = (board: GameState) => {
      rematchRequestBlocked.current = !roomSupportsRematch(board);
      if (rematchRequestBlocked.current) finishRematchRequest();
      setGameState(board);
    };

    let rejoinNotice: string | undefined;
    const handlers: GameEventHandlers = {
      onGameState: (payload: GameStateUpdateMessage) => {
        const { data } = payload || ({} as GameStateUpdateMessage);
        if (!data?.gameState || !matchesRoom(data)) return;

        setGameId(data.gameId);
        const board = hydrateGameState(data.gameState);
        joinedRoom.current = board.gameStatus === 'waiting' ? 'waiting' : 'started';
        startedSeats.current = board.gameStatus === 'waiting' ? undefined : board.players?.length;
        activeBoard.current = board.gameStatus === 'active' ? board : null;
        // A repeated offer (even with a new ID) is not confirmation. Keep
        // the original deadline until the server advances the decision.
        const passKey = pendingSend.current?.passKey;
        if (!passKey || passKey !== automaticStep(board, data.validMoves).key) {
          // With an empty hand, a chosen landing starts with the same
          // no_placement_action as an automatic pass. Keep that destination
          // until the board hook checks the recorded move and legal landings.
          const fromPlacement = pendingSend.current?.board.currentPhase === 'ring_placement';
          if (
            !shortcutInterrupted.current &&
            (!passKey || fromPlacement) &&
            activeBoard.current &&
            board.currentPhase === 'movement'
          ) {
            pendingSend.current = null;
            setAwaitingMove(null);
          } else cancelMove('superseded');
        }
        if (!activeBoard.current) {
          retireSession();
        } else if (!liveSession.current) {
          liveSession.current = new AbortController();
          setBoardSession(liveSession.current.signal);
        }
        if (activeBoard.current) presence.reconcile(activeBoard.current);
        else if (['completed', 'finished', 'abandoned'].includes(board.gameStatus))
          presence.clear();
        receiveBoard(board);
        setValidMoves(
          activeBoard.current && Array.isArray(data.validMoves) ? data.validMoves : null
        );
        setIsConnecting(false);
        setError(null);
        setConnectionStatus('connected');
        setLastHeartbeatAt(Date.now());
        // Any fresh game_state snapshot is treated as authoritative and
        // clears any previously pending choices/deadlines so the HUD does
        // not display stale decision banners after a reconnect or resync.
        updateChoice(null);
        // Each fresh game_state diff summary replaces any prior auto-resolve
        // metadata and clears outstanding timeout warnings.
        setDecisionAutoResolved(data.meta?.diffSummary?.decisionAutoResolved ?? null);
        const fallback = data.meta?.aiFallback;
        updateFallback(
          fallback?.offerId && data.gameState.gameStatus !== 'active' ? null : (fallback ?? null)
        );
        setDecisionPhaseTimeoutWarning(null);
      },
      onGameOver: (payload: GameOverMessage) => {
        const { data } = payload || ({} as GameOverMessage);
        if (!matchesRoom(data)) return;

        retireLiveBoard();
        joinedRoom.current = 'started';
        setGameId(data.gameId);
        if (data.gameState) {
          startedSeats.current = data.gameState.players?.length ?? startedSeats.current;
          receiveBoard(hydrateGameState(data.gameState));
        } else if (data.gameResult) {
          // A waiting room is neither a playable board nor a final roster.
          // Show the result alone until the terminal snapshot arrives.
          setGameState((board) => (board?.gameStatus === 'waiting' ? null : board));
        }
        if (data.gameResult) {
          const seats = startedSeats.current;
          setVictoryState((previous) => roomResult(previous, data.gameResult, seats));
        }
        setIsConnecting(false);
        setError(null);
        updateFallback(null);
        setDecisionAutoResolved(null);
      },
      onChoiceRequired: (choice: PlayerChoice) => {
        if (!acceptsDecision()) return;
        if (!isCurrentGame(choice?.gameId)) return;
        // One connection object serves successive viewers. Match the current
        // join and roster, never the account that created the handlers.
        const viewer = requestedGame.current?.viewerId;
        const board = activeBoard.current;
        if (board && viewer !== undefined) {
          const seat = board.players.find((player) => player.playerNumber === choice.playerNumber);
          if (
            !viewer ||
            seat?.type !== 'human' ||
            seat.id !== viewer ||
            board.spectators?.includes(viewer)
          )
            return;
        }
        const recipient = liveChoice.current?.choice.playerNumber;
        if (recipient !== undefined && choice.playerNumber !== recipient) return;
        // A question can be followed by the next board before React paints.
        // Keep the send pending, but do not carry a shortcut across the question.
        if (pendingSend.current) shortcutInterrupted.current = true;
        updateChoice(choice);
      },
      onChoiceCanceled: (choiceId: string) => {
        if (liveChoice.current?.choice.id === choiceId) updateChoice(null);
      },
      onChatMessage: (payload: ChatMessageServerPayload) => {
        if (typeof payload?.sender !== 'string' || typeof payload.text !== 'string') return;
        const mirror = legacyMirror.current;
        legacyMirror.current = null;
        if (isNonBlankId(payload.id)) {
          if (receivedChat.current.has(payload.id)) return;
          receivedChat.current.add(payload.id);
        } else if (
          mirror &&
          mirror.username === payload.sender &&
          mirror.message === payload.text &&
          mirror.createdAt === payload.timestamp
        ) {
          // Pre-ID servers mirror a persisted line immediately with the exact same timestamp.
          return;
        }
        const entry = chatEntry(payload.timestamp, payload.sender, payload.text);
        setChatEntries((prev) => [...prev, entry]);
      },
      onError: (payload: WebSocketErrorPayload | unknown) => {
        const requestedId = requestedGame.current?.gameId ?? null;
        let message: string;
        // Type guard for extracting optional properties from unknown payloads
        const asRecord = payload as Record<string, unknown> | null | undefined;
        // Older refusals name the move without a type. A failed save can
        // reach the whole room as a typed error without an event.
        if (
          asRecord?.event === 'player_move' ||
          asRecord?.event === 'player_move_by_id' ||
          (asRecord?.type === 'error' && asRecord.code && !asRecord.event)
        ) {
          cancelMove('failed');
        }

        if (
          payload &&
          (payload as WebSocketErrorPayload).type === 'error' &&
          (payload as WebSocketErrorPayload).code
        ) {
          const err = payload as WebSocketErrorPayload;
          // A rejoin refusal sets disconnected before this callback. Ignore
          // a late refusal for a room that already has a newer snapshot.
          if (
            err.event === 'join_game' &&
            (err.code === 'ACCESS_DENIED' ||
              (err.code === 'GAME_NOT_FOUND' && joinedRoom.current !== 'started')) &&
            (!joinedRoom.current || connectionRef.current?.status === 'disconnected')
          ) {
            // Retire the socket too. A buffered roster must not restore an
            // invitation after the room disappeared or access was denied.
            disconnect();
          }
          if (err.event === 'rematch_request') {
            // A manual retry can overtake a slow failure from the first request.
            if (
              err.rematchRequestId !== undefined &&
              err.rematchRequestId !== rematchRequestId.current
            ) {
              return;
            }
            finishRematchRequest();
          }
          if (err.event === 'rematch_respond') {
            // The previous vote can fail after another invitation has arrived.
            const current = activeRematch.current;
            if (err.rematchRequestId !== undefined && err.rematchRequestId !== current?.offer.id) {
              return;
            }
            if (current?.reply && current.reply !== 'waiting') {
              updateRematch({ offer: current.offer, reply: null });
            }
          }
          if (err.event === 'ai_fallback_response') {
            // No outstanding reply means this error belongs to a retired offer.
            if (liveFallback.current?.timer == null) return;
            cancelFallbackWait(liveFallback.current);
            setAiFallbackStatus('failed');
          }
          console.warn('Game socket error', err.code, err.event, err.message);
          message = err.message || 'Game error';
        } else {
          console.error('Game socket error', payload);
          message =
            (typeof asRecord?.message === 'string' ? asRecord.message : null) || 'Game error';
        }

        // The game page already shows a lost connection, and the status update
        // that follows says whether it is still being retried.
        const unreachable = payload instanceof ServerUnreachableError;
        setError(message);
        if (!unreachable) {
          // The same refusal again replaces its note instead of adding another.
          toast.error(message, { id: `game-error:${message}` });
          setIsConnecting(false);
        }

        if (isErrorReportingEnabled()) {
          void reportClientError(unreachable ? payload.original : payload, {
            type: 'game_socket_error',
            code: typeof asRecord?.code === 'string' ? asRecord.code : undefined,
            event: typeof asRecord?.event === 'string' ? asRecord.event : undefined,
            gameId: requestedId,
            message,
          });
        }
      },
      onDisconnect: (reason: string) => {
        console.warn('Socket disconnected:', reason);
        retireLiveBoard();
        if (liveFallback.current) updateFallback(null);
        // We can miss an answer during a disconnect. The server restores
        // a still-pending offer on rejoin, potentially with the same ID.
        updateRematch(null);
        finishRematchRequest();
        setLastHeartbeatAt(null);
        if (reason !== 'io client disconnect' && isErrorReportingEnabled()) {
          void reportClientError(new Error(`Socket disconnected: ${reason}`), {
            type: 'socket_disconnect',
            gameId: requestedGame.current?.gameId ?? null,
            reason,
          });
        }
      },
      // A board has to arrive first: until then the page is still joining.
      onHeartbeat: () => setLastHeartbeatAt((prior) => (prior === null ? prior : Date.now())),
      onConnectionStatusChange: (status: ConnectionStatus) => {
        // Remember whether we had a room before Socket.IO flushes buffered events.
        const retry = retryRef.current;
        retryRef.current =
          status === 'reconnecting' ? (joinedRoom.current ? 'rejoin' : 'join') : null;
        if (status !== 'connected') {
          // The toast outlives the room. Remove it before showing a new
          // offline warning, even when both events share a render.
          if (rejoinNotice) toast.remove(rejoinNotice);
          rejoinNotice = undefined;
          retireLiveBoard();
        }

        setConnectionStatus(status);
        setIsConnecting(status === 'connecting' || status === 'reconnecting');

        // The game page's own banner says when the connection is lost.
        if (status === 'connected') {
          // A batched disconnect and return can render as connected throughout.
          if (!joinedRoom.current) setFirstBoardAttempt((attempt) => attempt + 1);
          // Clear any connection-related error when we successfully reconnect.
          // While onGameState will also clear the error, this provides more
          // immediate feedback and handles edge cases where game_state may
          // be delayed after reconnection.
          if (retry) {
            setError(null);
          }
          if (retry === 'rejoin') {
            rejoinNotice = toast.success('Reconnected!', {
              id: 'reconnecting',
              className: 'room-reconnected',
            });
          }
        }
      },
      onDecisionPhaseTimeoutWarning: (payload) => {
        if (!acceptsDecision() || !isCurrentGame(payload?.data?.gameId)) return;
        // Surface the latest timeout warning; BackendGameHost and other
        // consumers can use this for HUD banners and diagnostics logs.
        setDecisionPhaseTimeoutWarning(payload);
      },
      onDecisionPhaseTimedOut: (payload) => {
        const timeout = payload?.data;
        if (!isCurrentGame(timeout?.gameId)) return;
        // Timeouts are broadcast to the room. A later decision may already
        // have its own warning, even in the same batch of socket events.
        setDecisionPhaseTimeoutWarning((warning) => {
          const data = warning?.data;
          return data &&
            data.gameId === timeout.gameId &&
            data.playerNumber === timeout.playerNumber &&
            (data.phase === undefined || data.phase === timeout.phase)
            ? null
            : warning;
        });
      },
      onChatMessagePersisted: (payload: ChatMessagePersisted) => {
        if (!isCurrentGame(payload?.gameId)) return;
        if (!isReadableChat(payload)) {
          legacyMirror.current = null;
          return;
        }
        legacyMirror.current = payload;
        if (receivedChat.current.has(payload.id)) return;
        receivedChat.current.add(payload.id);
        const entry = chatEntry(payload.createdAt, payload.username, payload.message);
        setChatEntries((prev) => [...prev, entry]);
      },
      onChatHistory: (payload: ChatHistoryPayload) => {
        if (!isCurrentGame(payload?.gameId) || !Array.isArray(payload.messages)) return;
        const fresh = payload.messages
          .filter((m) => {
            if (
              m?.gameId !== payload.gameId ||
              !isReadableChat(m) ||
              receivedChat.current.has(m.id)
            )
              return false;
            receivedChat.current.add(m.id);
            return true;
          })
          .map((m) => chatEntry(m.createdAt, m.username, m.message));
        if (fresh.length) setChatEntries((prev) => [...prev, ...fresh]);
      },
      getRematchRequestId: () => rematchRequestId.current,
      onRematchRequested: (payload: RematchRequestPayload) => {
        if (
          !isCurrentGame(payload?.gameId) ||
          !isNonBlankId(payload.id) ||
          !isNonBlankId(payload.requesterId) ||
          typeof payload.expiresAt !== 'string' ||
          retiredRematches.current.has(payload.id)
        )
          return;
        const deadline = Date.parse(payload.expiresAt);
        if (!Number.isFinite(deadline)) return;
        const now = Date.now();
        const live = deadline > now;
        const prior = activeRematch.current?.offer;
        if (prior && prior.id !== payload.id) {
          // A delayed rejoin lookup can arrive after a live replacement.
          // Retiring the replacement would also discard its acceptance.
          if (!live && Date.parse(prior.expiresAt) > now) return;
          retiredRematches.current.add(prior.id);
        }
        const offer = {
          ...payload,
          requesterUsername:
            typeof payload.requesterUsername === 'string' ? payload.requesterUsername : '',
        };
        // A rejoin lookup can refresh the inviter's name while our reply is in flight.
        // Only a seat-specific confirmation can turn a pending reply into a saved vote.
        const sameOffer =
          live &&
          prior?.id === offer.id &&
          prior.gameId === offer.gameId &&
          prior.requesterId === offer.requesterId;
        const reply = sameOffer ? (activeRematch.current?.reply ?? null) : null;
        const confirmed = live && offer.alreadyAccepted === true;
        if (
          sameOffer &&
          prior.requesterUsername === offer.requesterUsername &&
          prior.expiresAt === offer.expiresAt &&
          (!confirmed || reply === 'waiting')
        )
          return;
        // An expired offer may be repeated while its replacement is in flight.
        if (live) {
          rematchRequestId.current = offer.id;
          finishRematchRequest();
        }
        updateRematch({ offer, reply: confirmed ? 'waiting' : reply });
        // Another offer does not revoke the last accepted room. Multiplayer
        // seats may still be reviewing the result before opening it.
        setRematchLastStatus(null);
      },
      onRematchResponse: (payload: RematchResponsePayload) => {
        if (!isCurrentGame(payload?.gameId)) return;
        const { requestId, status } = payload;
        if (!isNonBlankId(requestId) || retiredRematches.current.has(requestId)) return;

        let nextGame: string | undefined;
        if (status === 'accepted') {
          // Only expose a valid destination. Leave this offer open for a corrected event.
          const destination = GameIdParamSchema.safeParse({ gameId: payload.newGameId });
          if (!destination.success || destination.data.gameId === payload.gameId) return;
          nextGame = destination.data.gameId;
        } else if (status !== 'declined' && status !== 'expired') {
          return;
        }

        // A retry can precede the old answer on rejoin. Keep a missed acceptance
        // available, but never let another invitation's decline end the retry.
        retiredRematches.current.add(requestId);
        if (rematchRequestId.current === requestId) rematchRequestId.current = undefined;
        else if (rematchRequestId.current && !nextGame) return;
        if (activeRematch.current !== null && activeRematch.current.offer.id !== requestId) return;
        // A late expiry or decline of the old offer does not confirm a new request.
        if (!activeRematch.current || nextGame !== undefined) finishRematchRequest();
        if (nextGame !== undefined) {
          setRematchGameId(nextGame);
          setRematchLastStatus('accepted');
          toast.success('Rematch accepted!');
        } else if (status === 'declined') {
          setRematchLastStatus('declined');
          toast('The rematch was declined');
        } else {
          setRematchLastStatus('expired');
          toast('The rematch request ran out of time');
        }
        updateRematch(null);
      },
      onPlayerJoined: (payload) => {
        // After grace expires the server announces an ordinary join. Clear
        // a matching absence silently, including when other seats are away.
        if (!isCurrentGame(payload?.data?.gameId)) return;
        const id = payload.data.player?.id;
        if (!isNonBlankId(id)) return;
        presence.forget(id);
      },
      onPositionEvaluation: (payload: PositionEvaluationPayload) => {
        const { data } = payload || ({} as PositionEvaluationPayload);
        if (!data?.gameId || data.gameId !== requestedGame.current?.gameId) return;
        if (!Number.isSafeInteger(data.moveNumber) || data.moveNumber < 0) return;
        setEvaluations((prev) => mergeEvaluation(prev, payload));
      },
      onPlayerDisconnected: (payload: PlayerDisconnectedPayload) => {
        if (!isCurrentGame(payload?.data?.gameId)) return;
        const { player, reconnectionWindowMs } = payload.data;
        if (!presence.disconnected(activeBoard.current, player)) return;
        const windowSecs = reconnectionWindowMs ? Math.round(reconnectionWindowMs / 1000) : 30;
        toast(
          `${player.username ?? 'A player'} lost their connection. They have ${windowSecs} seconds to return.`,
          {
            id: `disconnect-${player.id}`,
            className: 'opponent-connection',
            duration: 5000,
          }
        );
      },
      onPlayerReconnected: (payload: PlayerReconnectedPayload) => {
        if (!isCurrentGame(payload?.data?.gameId)) return;
        const { player } = payload.data;
        if (!presence.reconnected(activeBoard.current, player.id)) return;
        toast.success(`${player.username ?? 'Player'} reconnected`, {
          id: `disconnect-${player.id}`,
          className: 'opponent-connection',
        });
      },
    };

    const connection = new SocketGameConnection(handlers);
    connectionRef.current = connection;
    return connection;
  }, [
    cancelMove,
    disconnect,
    presence,
    updateChoice,
    updateFallback,
    retireLiveBoard,
    retireSession,
    updateRematch,
    finishRematchRequest,
  ]);

  const connectToGame = useCallback(
    async (targetGameId: string) => {
      const connection = getConnection();

      const previous = requestedGame.current;
      const sameGame = previous?.gameId === targetGameId;
      if (
        sameGame &&
        !previous.failed &&
        connection.status !== 'disconnected' &&
        !connection.canRetryResult
      )
        return;

      // A retry for this game preserves chat, the board and evaluation history.
      if (!sameGame) disconnect();
      else retireLiveBoard();
      const request = { gameId: targetGameId, viewerId, failed: false };
      requestedGame.current = request;

      setIsConnecting(true);
      setError(null);
      setConnectionStatus('connecting');

      try {
        if (viewerId === undefined) await connection.connect(targetGameId);
        else await connection.connect(targetGameId, viewerId);
      } catch (error: unknown) {
        if (requestedGame.current !== request) return;
        // Setup can throw before the transport resets its own status.
        request.failed = true;
        // Any connection errors should also surface via onError, but we
        // defensively set local state here as well.

        console.error('Failed to connect to game', error);
        setError(extractErrorMessage(error, 'Failed to connect to game'));
        setIsConnecting(false);
        setConnectionStatus('disconnected');
      }
    },
    [disconnect, getConnection, retireLiveBoard, viewerId]
  );
  // Clean up on unmount
  useEffect(() => {
    return () => {
      if (rematchWait.current !== null) clearTimeout(rematchWait.current);
      rematchWait.current = null;
      cancelFallbackWait(liveFallback.current);
      liveFallback.current = null;
      activeBoard.current = null;
      cancelMove('failed');
      liveSession.current?.abort();
      liveSession.current = null;
      requestedGame.current = null;
      if (connectionRef.current) {
        connectionRef.current.disconnect();
      }
    };
  }, [cancelMove]);

  // Show toast when a decision is auto-resolved due to timeout
  useEffect(() => {
    if (decisionAutoResolved) {
      const why = {
        timeout: 'Time ran out, so the game',
        disconnected: 'The connection was lost, so the game',
      }[decisionAutoResolved.reason as string];
      toast(`${why ?? 'The game'} made the choice.`, {
        id: 'decision-auto-resolved',
        duration: 4000,
      });
    }
  }, [decisionAutoResolved]);

  const respondToChoice = useCallback(
    (choice: PlayerChoice, selectedOption: unknown) => {
      const connection = connectionRef.current;
      if (!connection || !gameId) {
        console.warn('respondToChoice called without active connection/game');
        return;
      }

      const current = liveChoice.current;
      if (
        !current ||
        current.choice !== choice ||
        current.unavailable ||
        current.sending ||
        choice.gameId !== gameId ||
        requestedGame.current?.gameId !== gameId
      )
        return;

      current.sending = true;
      let sent: boolean;
      try {
        sent = connection.respondToChoice(choice, selectedOption);
      } finally {
        current.sending = false;
      }
      // A synchronous replacement belongs to the next decision.
      if (liveChoice.current !== current) return;
      // Never replay a dropped choice. Only the server can reissue it.
      updateChoice(null);
      if (sent === false) {
        toast.error('Choice not sent. Check the board after reconnecting.', {
          id: 'choice-offline',
        });
      }
    },
    [gameId, updateChoice]
  );

  // A send can retire the viewer synchronously. Never show the old room's
  // failure on a replacement board or retry a move on the player's behalf.
  const handleMoveSend = useCallback(
    (send: () => boolean, onDiscard?: MoveDiscard, passKey: string | null = null) => {
      // A prompt can arrive in the same render batch as a pass or a press.
      // Only a response to that choice may proceed until it clears.
      if (
        !gameState ||
        activeBoard.current !== gameState ||
        pendingSend.current ||
        liveChoice.current ||
        (passKey && liveFallback.current)
      ) {
        onDiscard?.('superseded');
        return;
      }

      const pending = { board: gameState, onDiscard, passKey };
      shortcutInterrupted.current = false;
      pendingSend.current = pending;
      let sent = false;
      try {
        sent = send();
      } finally {
        if (!sent && pendingSend.current === pending) cancelMove('failed');
      }
      if (sent && pendingSend.current === pending) {
        setAwaitingMove(pending);
      } else if (!sent && activeBoard.current === gameState) {
        toast.error('Move not sent. Check the board after reconnecting.', { id: 'move-offline' });
      }
    },
    [cancelMove, gameState]
  );

  const submitMove = useCallback<GameContextType['submitMove']>(
    (partialMove, onDiscard) => {
      const connection = connectionRef.current;
      if (!connection || !gameId) {
        console.warn('submitMove called without active connection/game');
        onDiscard?.('superseded');
        return;
      }

      // Spread all fields from partialMove (includes placementCount, placedOnStack,
      // captureTarget, recoveryOption, etc.) and override auto-generated fields
      const move: Move = {
        ...partialMove,
        id:
          partialMove.type === 'recovery_slide' &&
          'id' in partialMove &&
          typeof partialMove.id === 'string'
            ? partialMove.id
            : '',
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: (gameState?.moveHistory.length ?? 0) + 1,
      };

      const { pass, key } = automaticStep(gameState, validMoves);
      handleMoveSend(
        () => connection.submitMove(move),
        onDiscard,
        move.type === pass?.type ? key : null
      );
    },
    [gameId, gameState, validMoves, handleMoveSend]
  );

  const submitMoveById = useCallback(
    (moveId: string) => {
      const connection = connectionRef.current;
      if (!connection || !gameId) {
        console.warn('submitMoveById called without active connection/game');
        return;
      }

      handleMoveSend(() => connection.submitMoveById(moveId));
    },
    [gameId, handleMoveSend]
  );

  const sendChatMessage = useCallback(
    (text: string) => {
      const connection = connectionRef.current;
      if (!connection || !gameId || requestedGame.current?.gameId !== gameId) {
        console.warn('sendChatMessage called without active connection/game');
        return false;
      }

      const sent = connection.sendChatMessage(text);
      if (sent === false) {
        toast.error('Message not sent. Reconnect and try again.', { id: 'chat-offline' });
      }
      return sent;
    },
    [gameId]
  );

  const requestRematch = useCallback(() => {
    const connection = connectionRef.current;
    if (!connection || !gameId) {
      console.warn('requestRematch called without active connection/game');
      return;
    }

    const offer = activeRematch.current?.offer;
    if (
      requestedGame.current?.gameId !== gameId ||
      rematchRequestBlocked.current ||
      rematchWait.current !== null ||
      (offer && Date.now() < Date.parse(offer.expiresAt))
    )
      return;

    // Guard the emit itself. Another click or the room broadcast can arrive
    // before React has replaced the request button.
    const timer = setTimeout(() => {
      if (rematchWait.current !== timer) return;
      rematchWait.current = null;
      setRematchRequestStatus('unconfirmed');
    }, REMATCH_CONFIRMATION_MS);
    rematchWait.current = timer;
    setRematchRequestStatus('requesting');
    let sent = false;
    try {
      // Remember a lookup key only. Never replay the request on reconnect.
      // A broadcast, including one from an older server, supplies the actual ID.
      const requester = requestedGame.current.viewerId;
      const attemptId = requester ? uuid() : undefined;
      sent = connection.requestRematch(attemptId);
      if (sent && requester && attemptId && rematchWait.current === timer) {
        rematchRequestId.current = rematchIdForAttempt(requester, attemptId);
      }
    } finally {
      if (!sent && rematchWait.current === timer) finishRematchRequest();
    }
    if (sent === false) {
      toast.error('Rematch request not sent. Reconnect and try again.', { id: 'rematch-offline' });
    }
  }, [gameId, finishRematchRequest]);

  // Receiving a terminal event can be valid without an offer. Answering
  // requires the displayed offer to still be active in this room.
  const answerRematch = useCallback(
    (requestId: string, accept: boolean) => {
      const connection = connectionRef.current;
      if (!connection) {
        console.warn(
          accept
            ? 'acceptRematch called without active connection'
            : 'declineRematch called without active connection'
        );
        return;
      }
      const active = activeRematch.current;
      if (
        !pendingRematchRequest ||
        pendingRematchRequest.gameId !== requestedGame.current?.gameId ||
        pendingRematchRequest.id !== requestId ||
        active?.offer !== pendingRematchRequest ||
        active.reply
      )
        return;

      // A duplicate offer is not an acknowledgement. Only undo this send
      // if it failed before any newer room event arrived.
      const sending: ActiveRematch = {
        offer: pendingRematchRequest,
        reply: accept ? 'accept' : 'decline',
      };
      updateRematch(sending);
      let sent = false;
      try {
        sent = connection.respondToRematch(requestId, accept);
      } finally {
        if (!sent && activeRematch.current === sending) updateRematch(active);
      }
      if (sent === false && activeRematch.current === active) {
        toast.error('Rematch reply not sent. Try again if the offer is still open.', {
          id: 'rematch-offline',
        });
      }
    },
    [pendingRematchRequest, updateRematch]
  );

  const acceptRematch = useCallback(
    (requestId: string) => answerRematch(requestId, true),
    [answerRematch]
  );
  const declineRematch = useCallback(
    (requestId: string) => answerRematch(requestId, false),
    [answerRematch]
  );

  const value: GameContextType = {
    boardSession,
    gameId,
    gameState,
    isConnecting,
    error,
    victoryState,
    connectToGame,
    disconnect,
    pendingChoice: choiceUnavailable ? null : pendingChoice,
    choiceUnavailable,
    choiceDeadline,
    respondToChoice,
    submitMove,
    submitMoveById,
    // Automatic passes have a deadline but keep their own quiet turn guide.
    isSendingMove: awaitingMove?.board === gameState && !awaitingMove.passKey,
    validMoves,
    sendChatMessage,
    chatMessages,
    connectionStatus,
    firstBoardAttempt,
    lastHeartbeatAt,
    decisionAutoResolved,
    aiFallback,
    aiFallbackStatus,
    respondToAIFallback: (id, action) => {
      const pending = liveFallback.current;
      const connection = connectionRef.current;
      if (
        !pending ||
        pending.timer !== null ||
        pending.offer !== aiFallback ||
        pending.offer.offerId !== id ||
        (pending.offer.retryOnly && action !== 'retry') ||
        !gameId ||
        requestedGame.current?.gameId !== gameId ||
        connection?.status !== 'connected'
      )
        return;
      // A lost response must not lock both choices. Never resend on timeout.
      const fail = () => {
        if (liveFallback.current !== pending || pending.timer !== timer) return;
        cancelFallbackWait(pending);
        setAiFallbackStatus('failed');
      };
      const timer = setTimeout(fail, FALLBACK_CONFIRMATION_MS);
      pending.timer = timer;
      setAiFallbackStatus('sending');
      try {
        if (connection.respondToAIFallback(id, action) === false) fail();
      } catch (error) {
        fail();
        throw error;
      }
    },
    decisionPhaseTimeoutWarning,
    pendingRematchRequest,
    rematchReply: rematch?.reply ?? null,
    rematchRequestStatus,
    requestRematch,
    acceptRematch,
    declineRematch,
    rematchGameId,
    rematchLastStatus,
    evaluationHistory,
    // Opponent connection state (Wave 2.2)
    disconnectedOpponents,
    gameEndedByAbandonment: victoryState?.reason === 'abandonment',
  };

  return <GameContext.Provider value={value}>{children}</GameContext.Provider>;
}

export function useGame(): GameContextType {
  const context = useContext(GameContext);
  if (!context) {
    throw new Error('useGame must be used within a GameProvider');
  }
  return context;
}
