import { io, Socket } from 'socket.io-client';
import { GamePhaseSchema } from '../../shared/engine/contracts/schemas';
import { bindSocketSession, ServerUnreachableError } from './socketSession';
import { recheckStoredAccount, storedAccount, tokenAccount } from '../utils/tokenAccount';
import { getSocketBaseUrl } from '../utils/socketBaseUrl';
import type {
  ClientToServerEvents,
  GameStateUpdateMessage,
  GameOverMessage,
  ChatMessageServerPayload,
  ChatMessagePersisted,
  ChatHistoryPayload,
  JoinGamePayload,
  PlayerMovePayload,
  PlayerMoveByIdPayload,
  PlayerChoiceResponsePayload,
  ChatMessagePayload,
  WebSocketErrorPayload,
  DecisionPhaseTimeoutWarningPayload,
  DecisionPhaseTimedOutPayload,
  RematchRequestPayload,
  RematchResponsePayload,
  RematchRequestClientPayload,
  RematchResponseClientPayload,
  PositionEvaluationPayload,
  PlayerJoinedPayload,
  PlayerDisconnectedPayload,
  PlayerReconnectedPayload,
} from '../../shared/types/websocket';
import {
  BOARD_CONFIGS,
  type BoardType,
  type Move,
  type PlayerChoice,
} from '../../shared/types/game';
import type { GameConnection, GameEventHandlers, ConnectionStatus } from '../domain/GameAPI';

interface BoardRoom {
  id: string;
  boardType: BoardType | undefined;
  startedSeats: number | undefined;
  resultWinner?: number | undefined;
  ended: boolean;
  resultReceived: boolean;
  finalBoardReceived: boolean;
}

function isRosterSeat(seat: number, seatCount: number): boolean {
  return Number.isInteger(seat) && seat >= 1 && seat <= seatCount;
}

// Hydration defaults missing maps to empty ones. A partial frame must
// neither erase the retained board nor end the wait for a room snapshot.
function hasBoardSnapshot(
  state: GameStateUpdateMessage['data']['gameState'],
  room: BoardRoom | null
): boolean {
  const board = state?.board;
  if (!board || board.type !== state.boardType || !Array.isArray(state.players)) return false;
  // Playback and turn counts need a move type and actor at every index.
  // Filtering invalid rows would shift later replay positions. The extra
  // history log can be incomplete after a restore.
  if (!Array.isArray(state.moveHistory)) return false;
  for (const move of state.moveHistory) {
    if (
      typeof move?.type !== 'string' ||
      !move.type.trim() ||
      !isRosterSeat(move.player, state.players.length)
    )
      return false;
  }
  if (state.history != null && !Array.isArray(state.history)) return false;
  // A well-formed board for a different geometry cannot replace this room's board.
  if (room?.boardType !== undefined && state.boardType !== room.boardType) return false;
  if (!hasBoardSeats(state, room?.startedSeats)) return false;
  if (
    state.winner !== undefined &&
    (!isFinalBoard(state) || !isRosterSeat(state.winner, state.players.length))
  )
    return false;
  if (!Number.isInteger(board.size) || board.size !== BOARD_CONFIGS[board.type]?.size) return false;
  return [board.stacks, board.markers, board.collapsedSpaces].every(
    (map) => map !== null && typeof map === 'object' && !Array.isArray(map)
  );
}

export function isFinalBoard(state: GameStateUpdateMessage['data']['gameState']): boolean {
  return ['completed', 'finished', 'abandoned'].includes(state.gameStatus);
}

function hasBoardSeats(
  state: GameStateUpdateMessage['data']['gameState'],
  startedSeats?: number
): boolean {
  const { players, gameStatus, maxPlayers } = state;
  // GameEngine numbers the roster from one, including eliminated seats.
  // Only a waiting room can still be short of players.
  if (players.length > 4) return false;
  if (gameStatus === 'waiting') {
    // An active or paused game never returns to the lobby. Even a full
    // lobby snapshot would hide the board and end the wait for a resync.
    if (startedSeats !== undefined) return false;
  } else {
    if (players.length < 2 || players.length !== maxPlayers) return false;
    // A contiguous prefix can still be a truncated roster. Departures remove
    // rings, not seats. Only the lobby can change size before play starts.
    if (startedSeats !== undefined && players.length !== startedSeats) return false;
  }
  const seats = new Set(players.map((player) => player?.playerNumber));
  for (let seat = 1; seat <= players.length; seat++) {
    if (!seats.has(seat)) return false;
  }
  // Only a live board needs a turn. Accepting an unusable one here would
  // cancel the reconnect deadline and leave the room with no one able to act.
  if (gameStatus === 'waiting' || isFinalBoard(state)) return true;
  return (
    (gameStatus === 'active' || gameStatus === 'paused') &&
    seats.has(state.currentPlayer) &&
    state.currentPhase !== 'game_over' &&
    GamePhaseSchema.enum.includes(state.currentPhase)
  );
}

const endingReasons = new Set<GameOverMessage['data']['gameResult']['reason']>([
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'timeout',
  'resignation',
  'draw',
  'abandonment',
  'game_completed',
]);

// A result alone can close a retained board. When the server also sends a
// final position it must be safe to hydrate before retiring live actions.
function hasGameEnding(data: GameOverMessage['data'], room: BoardRoom | null): boolean {
  const { gameResult, gameState } = data;
  if (!endingReasons.has(gameResult?.reason)) return false;
  if (gameState !== undefined) {
    if (!hasBoardSnapshot(gameState, room)) return false;
    if (!isFinalBoard(gameState)) return false;
    // Compare only values sent together. A later result may correct a
    // previous board, and older snapshots can omit the winner entirely.
    if (gameState.winner !== undefined && gameState.winner !== gameResult.winner) return false;
  }
  const { winner } = gameResult;
  // TurnEngineAdapter can label a stalemate tiebreak as a draw. Only
  // accept its winning seat when the same final board confirms it.
  if (gameResult.reason === 'draw' && winner !== undefined && gameState?.winner !== winner)
    return false;
  // A reconnect can miss the lobby filling and the entire game. Only a
  // started roster can bound the winner more tightly than the game limit.
  const seatCount = gameState?.players.length ?? room?.startedSeats ?? 4;
  return winner === undefined || isRosterSeat(winner, seatCount);
}

// On wake, Socket.IO can detect a ping timeout inside emit() while
// connected is still true. Remove only our own newly buffered action.
// A volatile emit would also drop healthy sends on a busy transport.
function emitNow<Event extends keyof ClientToServerEvents>(
  socket: Socket,
  event: Event,
  payload: Parameters<ClientToServerEvents[Event]>[0]
): boolean {
  const queue = socket.sendBuffer;
  const index = queue?.length;
  socket.emit(event, payload);
  const data: unknown = queue?.[index]?.data;
  if (Array.isArray(data) && data[0] === event && data[1] === payload) {
    queue.splice(index, 1);
    return false;
  }
  return true;
}

/**
 * Socket.IO-backed implementation of the GameConnection domain API.
 *
 * This class encapsulates all direct Socket.IO usage so that
 * React contexts and components can depend on the small
 * `GameConnection` interface instead of raw sockets.
 */
export class SocketGameConnection implements GameConnection {
  private socket: Socket | null = null;
  private _gameId: string | null = null;
  private _status: ConnectionStatus = 'disconnected';
  private readonly handlers: GameEventHandlers;

  constructor(handlers: GameEventHandlers) {
    this.handlers = handlers;
  }

  get gameId(): string | null {
    return this._gameId;
  }

  get canRetryResult(): boolean {
    return (
      this.status === 'connected' &&
      this.boardRoom?.ended === true &&
      (!this.boardRoom.resultReceived || !this.boardRoom.finalBoardReceived)
    );
  }

  get status(): ConnectionStatus {
    return this._status;
  }

  private setStatus(status: ConnectionStatus): void {
    this._status = status;
    if (this.handlers.onConnectionStatusChange) {
      this.handlers.onConnectionStatusChange(status);
    }
  }

  // null until a room is opened. Anonymous connections have no account ID.
  private viewerId: string | undefined | null = null;

  // A second tab can change the stored account before React sees the storage
  // event. Only rotate credentials for the viewer that opened this socket.
  private keepViewer(account: string | undefined): boolean {
    if (account === this.viewerId) return true;
    if (this.socket) this.socket.auth = {};
    // Keep the previous identity until the host explicitly leaves. Repeated
    // Retry clicks must not turn a retired room into a new viewer's session.
    this.releaseSocket();
    recheckStoredAccount();
    return false;
  }

  private stopSession: (() => void) | undefined;
  // A result can arrive before the final board. Retain the ending across
  // transport retries for this room. An accepted rematch gets a new room.
  private boardRoom: BoardRoom | null = null;

  async connect(targetGameId: string, expectedViewer?: string | null): Promise<void> {
    let token: string | null;
    try {
      token = typeof window !== 'undefined' ? localStorage.getItem('token') : null;
    } catch (error) {
      this.releaseSocket();
      recheckStoredAccount();
      throw error;
    }
    const viewerId = tokenAccount(token ?? '');
    // Another tab can update storage before its event reaches the page.
    // Check the same token that will be passed to Socket.IO.
    if (expectedViewer !== undefined && (!expectedViewer || viewerId !== expectedViewer)) {
      this.releaseSocket();
      recheckStoredAccount();
      throw new Error(
        expectedViewer
          ? 'Your sign-in changed. Check your account and try again.'
          : 'Sign in to open this game.'
      );
    }
    if (this.viewerId !== null && !this.keepViewer(viewerId)) return;
    // A new join can fill in either half of a finished room's ending.
    if (
      this._gameId === targetGameId &&
      this.socket &&
      this.status !== 'disconnected' &&
      !this.canRetryResult
    ) {
      return;
    }

    // A same-room retry keeps the previous board visible. Unlike the first
    // join, the shell cannot infer that we are waiting from an empty game ID.
    const retained = this.boardRoom?.id === targetGameId ? this.boardRoom : null;
    let needsSnapshot = retained !== null;
    this.disconnect();
    this.boardRoom = retained;
    this.setStatus('connecting');

    const baseUrl = getSocketBaseUrl();

    const socketOptions: Parameters<typeof io>[1] = {
      transports: ['websocket', 'polling'],
    };
    if (token) {
      socketOptions.auth = { token };
    }

    const socket = io(baseUrl, socketOptions);

    this.socket = socket;
    this.viewerId = viewerId;

    // Socket.IO may flush a buffered board before connect. Only a board
    // or ending received after this join can confirm this request.
    let joinPending = false;
    const emitJoinGame = () => {
      joinPending = true;
      const payload: JoinGamePayload = { gameId: targetGameId };
      // Only a retained result can have missed an answer. A fresh visit
      // to an old game should stay on its result.
      if (this.boardRoom?.ended) {
        const id = this.handlers.getRematchRequestId?.();
        if (id && id.length <= 128) payload.rematchRequestId = id;
      }
      socket.emit('join_game', payload);
    };

    let rejoinTimer: ReturnType<typeof setTimeout> | undefined;
    const cancelWait = () => {
      clearTimeout(rejoinTimer);
      rejoinTimer = undefined;
    };
    // A queued listener can still run after unsubscribe, even after a
    // switch back to the original account. Bind it to this connection.
    let retired = false;
    const current = () => !retired && this.socket === socket && this.keepViewer(storedAccount());
    const unbind = bindSocketSession(
      socket,
      (err) => {
        if (!current()) return;
        // An active socket failed in transport and will try again by itself.
        // Otherwise the server refused it, and its message says why.
        this.handlers.onError(socket.active ? new ServerUnreachableError(err) : err);
        this.setStatus(socket.active && this._gameId ? 'reconnecting' : 'disconnected');
      },
      () => this.setStatus('reconnecting'),
      (next) => this.socket === socket && this.keepViewer(tokenAccount(next ?? ''))
    );

    const onPing = () => {
      if (current()) this.handlers.onHeartbeat?.();
    };
    socket.io.on('ping', onPing);
    this.stopSession = () => {
      retired = true;
      socket.io.off('ping', onPing);
      cancelWait();
      unbind();
    };

    const on = <T>(event: string, deliver: (payload: T) => void) => {
      socket.on(event, (payload: T) => {
        if (current()) deliver(payload);
      });
    };

    on('connect', () => {
      this._gameId = targetGameId;
      cancelWait();
      if (needsSnapshot) {
        // Match the first-board grace period. Expose manual Retry without
        // starting another connection or discarding a late room reply.
        rejoinTimer = setTimeout(() => {
          if (this.socket === socket && needsSnapshot) this.setStatus('disconnected');
        }, 10_000);
        this.setStatus('reconnecting');
      } else {
        this.setStatus('connected');
      }
      emitJoinGame();
    });

    // A buffered update cannot reopen a retained board or end its retry
    // wait before we have asked to rejoin on this transport.
    const matchesRoom = (data: GameStateUpdateMessage['data'] | GameOverMessage['data']) =>
      (!needsSnapshot || joinPending) &&
      data?.gameId === targetGameId &&
      (data.gameState?.id === undefined || data.gameState.id === targetGameId);

    on('game_state', (payload: GameStateUpdateMessage) => {
      if (!matchesRoom(payload?.data)) return;
      const { gameState } = payload.data;
      if (!hasBoardSnapshot(gameState, this.boardRoom)) return;
      const ended = isFinalBoard(gameState);
      if (!ended && this.boardRoom?.ended) return;
      // A result can arrive before the first full roster. Don't lock the
      // room to a smaller board that omits its winner. A new game_over
      // can still correct the result, with or without a board.
      const winner = this.boardRoom?.resultWinner;
      if (winner !== undefined && !isRosterSeat(winner, gameState.players.length)) return;
      // Apply the same winner check as a combined game_over. A separate
      // board may omit the winner, but only another result can change it.
      if (
        this.boardRoom?.resultReceived &&
        gameState.winner !== undefined &&
        gameState.winner !== winner
      )
        return;
      cancelWait();
      joinPending = false;
      needsSnapshot = false;
      const waiting = gameState.gameStatus === 'waiting';
      this.boardRoom = {
        id: targetGameId,
        boardType: gameState.boardType,
        startedSeats: waiting ? undefined : gameState.players.length,
        ended,
        resultWinner: winner,
        resultReceived: this.boardRoom?.resultReceived ?? false,
        finalBoardReceived: ended,
      };
      this.handlers.onGameState(payload);
      this.setStatus('connected');
    });

    on('game_over', (payload: GameOverMessage) => {
      if (!matchesRoom(payload?.data)) return;
      if (!hasGameEnding(payload.data, this.boardRoom)) return;
      joinPending = false;
      this.boardRoom = {
        id: targetGameId,
        boardType: payload.data.gameState?.boardType ?? this.boardRoom?.boardType,
        startedSeats: payload.data.gameState?.players.length ?? this.boardRoom?.startedSeats,
        resultWinner: payload.data.gameResult.winner,
        ended: true,
        resultReceived: true,
        // A repeated result can omit a board we already received.
        finalBoardReceived: !!payload.data.gameState || !!this.boardRoom?.finalBoardReceived,
      };
      if (needsSnapshot) {
        cancelWait();
        needsSnapshot = false;
        this.setStatus('connected');
      }
      this.handlers.onGameOver(payload);
    });

    // The server sends the rejoined board before resuming a pending decision.
    // A buffered prompt or countdown must not reactivate the retained board.
    on('player_choice_required', (choice: PlayerChoice) => {
      if (needsSnapshot || this.boardRoom?.ended) return;
      this.handlers.onChoiceRequired(choice);
    });

    on('player_choice_canceled', (choiceId: string) => {
      this.handlers.onChoiceCanceled(choiceId);
    });

    on('chat_message', (payload: ChatMessageServerPayload) => {
      this.handlers.onChatMessage(payload);
    });

    on('chat_message_persisted', (payload: ChatMessagePersisted) => {
      if (this.handlers.onChatMessagePersisted) {
        this.handlers.onChatMessagePersisted(payload);
      }
    });

    on('chat_history', (payload: ChatHistoryPayload) => {
      if (this.handlers.onChatHistory) {
        this.handlers.onChatHistory(payload);
      }
    });

    on('decision_phase_timeout_warning', (payload: DecisionPhaseTimeoutWarningPayload) => {
      if (needsSnapshot || this.boardRoom?.ended) return;
      if (this.handlers.onDecisionPhaseTimeoutWarning) {
        this.handlers.onDecisionPhaseTimeoutWarning(payload);
      }
    });

    on('decision_phase_timed_out', (payload: DecisionPhaseTimedOutPayload) => {
      if (this.handlers.onDecisionPhaseTimedOut) {
        this.handlers.onDecisionPhaseTimedOut(payload);
      }
    });

    on('rematch_requested', (payload: RematchRequestPayload) => {
      if (this.handlers.onRematchRequested) {
        this.handlers.onRematchRequested(payload);
      }
    });

    on('rematch_response', (payload: RematchResponsePayload) => {
      if (this.handlers.onRematchResponse) {
        this.handlers.onRematchResponse(payload);
      }
    });

    on('position_evaluation', (payload: PositionEvaluationPayload) => {
      if (this.handlers.onPositionEvaluation) {
        this.handlers.onPositionEvaluation(payload);
      }
    });

    on('player_joined', (payload: PlayerJoinedPayload) => {
      if (payload?.data?.gameId !== targetGameId) return;
      this.handlers.onPlayerJoined?.(payload);
    });

    // Chat and rematches stay open after a result, but reconnect windows are over.
    on('player_disconnected', (payload: PlayerDisconnectedPayload) => {
      if (this.boardRoom?.ended || payload?.data?.gameId !== targetGameId) return;
      this.handlers.onPlayerDisconnected?.(payload);
    });

    on('player_reconnected', (payload: PlayerReconnectedPayload) => {
      if (this.boardRoom?.ended || payload?.data?.gameId !== targetGameId) return;
      this.handlers.onPlayerReconnected?.(payload);
    });

    on('error', (payload: WebSocketErrorPayload) => {
      if (payload?.event === 'join_game') {
        const missing = payload.code === 'GAME_NOT_FOUND';
        const refused = missing || payload.code === 'ACCESS_DENIED';
        // A late refusal must not contradict a confirmed join. A new
        // refusal must retire even a board delivered before the request.
        if (refused && !joinPending && this.boardRoom && this.status === 'connected') return;
        if (missing && (joinPending || needsSnapshot)) {
          // Keep a started board for review and Retry. Queued events on the
          // rejected socket must not unlock moves or rematches on that board.
          this.releaseSocket();
        } else if (needsSnapshot || (joinPending && this.boardRoom)) {
          cancelWait();
          this.setStatus('disconnected');
        }
      }
      this.handlers.onError(payload);
    });

    socket.on('disconnect', (reason) => {
      if (this.socket !== socket) return;
      // A transport close can precede the storage event. An explicit release
      // has already retired this listener and must not disconnect recursively.
      if (!retired && !this.keepViewer(storedAccount())) return;
      cancelWait();
      joinPending = false;
      needsSnapshot = this.boardRoom?.id === targetGameId;
      this.handlers.onDisconnect(reason);
      this.setStatus(socket.active ? 'reconnecting' : 'disconnected');
      // Keep socket instance to allow Socket.IO auto-reconnect unless
      // we explicitly called disconnect().
      if (reason === 'io client disconnect') {
        this.socket = null;
      }
    });

    // Optional explicit reconnect / resync request from the server.
    on('request_reconnect', () => {
      emitJoinGame();
    });
  }

  disconnect(): void {
    // Only leaving the room forgets its snapshot. If a token change stops
    // the socket while the same board is visible, Retry still needs to wait
    // for a fresh snapshot before announcing a successful reconnect.
    this.viewerId = null;
    this.boardRoom = null;
    this.releaseSocket();
  }

  private releaseSocket(): void {
    this.stopSession?.();
    this.stopSession = undefined;
    if (this.socket) {
      const socket = this.socket;
      socket.disconnect();
      socket.removeAllListeners?.();
      this.socket = null;
    }
    this._gameId = null;
    this.setStatus('disconnected');
  }

  // Socket.IO retains the socket and can queue emits during reconnection.
  // Moves and decisions belong to the current board and must not be queued.
  private socketForSend(): Socket | null {
    return this.socket?.connected && this.keepViewer(storedAccount()) ? this.socket : null;
  }

  submitMove(move: Move): boolean {
    const socket = this.socketForSend();
    if (!socket || !this._gameId) {
      console.warn('submitMove called without active socket/game');
      return false;
    }

    // This is a normal movement turn, outside the in-lock PlayerChoice flow.
    // The same endpoints can identify several different payments or windows.
    // Let the host re-enumerate the selected recovery in the current position.
    if (move.type === 'recovery_slide' && move.id) {
      return emitNow(socket, 'player_move_by_id', { gameId: this._gameId, moveId: move.id });
    }

    // Extract captureTarget for capture moves (may be on move object)
    const captureTarget =
      'captureTarget' in move ? (move as { captureTarget?: unknown }).captureTarget : undefined;

    const payload: PlayerMovePayload = {
      gameId: this._gameId,
      move: {
        moveNumber: move.moveNumber ?? 0,
        position: JSON.stringify({
          from: move.from,
          to: move.to,
          // Include placement-specific fields for ring placement moves
          placementCount: move.placementCount,
          placedOnStack: move.placedOnStack,
          // Include capture-specific fields for capture moves
          captureTarget,
          // Which ring stays instead of a marker
          ...(move.leaves && { leaves: move.leaves }),
        }),
        moveType: move.type as PlayerMovePayload['move']['moveType'],
      },
    };

    return emitNow(socket, 'player_move', payload);
  }

  submitMoveById(moveId: string): boolean {
    const socket = this.socketForSend();
    if (!socket || !this._gameId) {
      console.warn('submitMoveById called without active socket/game');
      return false;
    }

    const payload: PlayerMoveByIdPayload = {
      gameId: this._gameId,
      moveId,
    };

    return emitNow(socket, 'player_move_by_id', payload);
  }

  respondToChoice(choice: PlayerChoice, selectedOption: unknown): boolean {
    const socket = this.socketForSend();
    if (!socket || !this._gameId) {
      console.warn('respondToChoice called without active socket/game');
      return false;
    }

    // RR-FIX-2026-01-15: Always use player_choice_response instead of player_move_by_id.
    // The player_move_by_id path causes lock contention when the server is awaiting
    // a choice response (the game lock is held during requestChoice, so player_move_by_id
    // cannot acquire it). player_choice_response doesn't need the lock - it just
    // resolves the pending Promise.
    const response: PlayerChoiceResponsePayload = {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type as PlayerChoiceResponsePayload['choiceType'],
      selectedOption,
    };

    return emitNow(socket, 'player_choice_response', response);
  }

  respondToAIFallback(offerId: string, action: 'local' | 'retry'): boolean {
    const socket = this.socketForSend();
    if (socket && this._gameId) {
      return emitNow(socket, 'ai_fallback_response', { gameId: this._gameId, offerId, action });
    }
    return false;
  }

  sendChatMessage(text: string): boolean {
    const socket = this.socketForSend();
    // A restored transport can send before the server has accepted the rejoin.
    if (!socket || !this._gameId || this.status !== 'connected') {
      console.warn('sendChatMessage called without active socket/game');
      return false;
    }

    const payload = {
      gameId: this._gameId,
      text,
    } as ChatMessagePayload;

    return emitNow(socket, 'chat_message', payload);
  }

  // Rematch updates are broadcast to the room. A restored transport
  // can send before it has rejoined and would miss its own response.
  requestRematch(attemptId?: string): boolean {
    const socket = this.socketForSend();
    if (!socket || !this._gameId || this.status !== 'connected') {
      console.warn('requestRematch called without active socket/game');
      return false;
    }

    const payload: RematchRequestClientPayload = {
      gameId: this._gameId,
      ...(attemptId && { attemptId }),
    };

    return emitNow(socket, 'rematch_request', payload);
  }

  respondToRematch(requestId: string, accept: boolean): boolean {
    const socket = this.socketForSend();
    if (!socket || this.status !== 'connected') {
      console.warn('respondToRematch called without active socket');
      return false;
    }

    const payload: RematchResponseClientPayload = {
      requestId,
      accept,
    };

    return emitNow(socket, 'rematch_respond', payload);
  }
}
