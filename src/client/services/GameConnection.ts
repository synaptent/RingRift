import { io, Socket } from 'socket.io-client';
import { bindSocketSession, ServerUnreachableError } from './socketSession';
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
  lobbySeats: number | undefined;
  startedSeats: number | undefined;
  ended: boolean;
}

// Hydration defaults missing maps to empty ones. A partial frame must
// neither erase the retained board nor end the wait for a room snapshot.
function hasBoardSnapshot(
  state: GameStateUpdateMessage['data']['gameState'],
  room: BoardRoom | null
): boolean {
  const board = state?.board;
  if (!board || board.type !== state.boardType || !Array.isArray(state.players)) return false;
  // A well-formed board for a different geometry cannot replace this room's board.
  if (room?.boardType !== undefined && state.boardType !== room.boardType) return false;
  if (!hasBoardSeats(state, room?.startedSeats)) return false;
  if (!Number.isInteger(board.size) || board.size !== BOARD_CONFIGS[board.type]?.size) return false;
  return [board.stacks, board.markers, board.collapsedSpaces].every(
    (map) => map !== null && typeof map === 'object' && !Array.isArray(map)
  );
}

function isFinalBoard(state: GameStateUpdateMessage['data']['gameState']): boolean {
  return ['completed', 'finished', 'abandoned'].includes(state.gameStatus);
}

function hasBoardSeats(
  { players, gameStatus, maxPlayers }: GameStateUpdateMessage['data']['gameState'],
  startedSeats?: number
): boolean {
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
  return true;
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
  }
  const { winner } = gameResult;
  const seatCount = gameState?.players.length ?? room?.startedSeats ?? room?.lobbySeats ?? 4;
  return winner === undefined || (Number.isInteger(winner) && winner >= 1 && winner <= seatCount);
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

  get status(): ConnectionStatus {
    return this._status;
  }

  private setStatus(status: ConnectionStatus): void {
    this._status = status;
    if (this.handlers.onConnectionStatusChange) {
      this.handlers.onConnectionStatusChange(status);
    }
  }

  private stopSession: (() => void) | undefined;
  private readonly onPing = () => this.handlers.onHeartbeat?.();
  // A result can arrive before the final board. Retain the ending across
  // transport retries for this room. An accepted rematch gets a new room.
  private boardRoom: BoardRoom | null = null;

  async connect(targetGameId: string): Promise<void> {
    // If already connected to this game, do nothing.
    if (this._gameId === targetGameId && this.socket && this.status !== 'disconnected') {
      return;
    }

    // A same-room retry keeps the previous board visible. Unlike the first
    // join, the shell cannot infer that we are waiting from an empty game ID.
    const retained = this.boardRoom?.id === targetGameId ? this.boardRoom : null;
    let needsSnapshot = retained !== null;
    this.disconnect();
    this.boardRoom = retained;
    this.setStatus('connecting');

    const token = typeof window !== 'undefined' ? localStorage.getItem('token') : null;
    const baseUrl = getSocketBaseUrl();

    const socketOptions: Parameters<typeof io>[1] = {
      transports: ['websocket', 'polling'],
    };
    if (token) {
      socketOptions.auth = { token };
    }

    const socket = io(baseUrl, socketOptions);

    this.socket = socket;

    const emitJoinGame = () => {
      const payload: JoinGamePayload = { gameId: targetGameId };
      socket.emit('join_game', payload);
    };

    let rejoinTimer: ReturnType<typeof setTimeout> | undefined;
    const cancelWait = () => {
      clearTimeout(rejoinTimer);
      rejoinTimer = undefined;
    };
    const unbind = bindSocketSession(
      socket,
      (err) => {
        // An active socket failed in transport and will try again by itself.
        // Otherwise the server refused it, and its message says why.
        this.handlers.onError(socket.active ? new ServerUnreachableError(err) : err);
        this.setStatus(socket.active && this._gameId ? 'reconnecting' : 'disconnected');
      },
      () => this.setStatus('reconnecting')
    );

    // Another socket may share the Manager, so disconnect() removes this again.
    socket.io.on('ping', this.onPing);
    this.stopSession = () => {
      cancelWait();
      unbind();
    };

    socket.on('connect', () => {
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

    const matchesRoom = (data: GameStateUpdateMessage['data'] | GameOverMessage['data']) =>
      data?.gameId === targetGameId &&
      (data.gameState?.id === undefined || data.gameState.id === targetGameId);

    socket.on('game_state', (payload: GameStateUpdateMessage) => {
      if (this.socket !== socket || !matchesRoom(payload?.data)) return;
      const { gameState } = payload.data;
      if (!hasBoardSnapshot(gameState, this.boardRoom)) return;
      const ended = isFinalBoard(gameState);
      if (!ended && this.boardRoom?.ended) return;
      cancelWait();
      needsSnapshot = false;
      const waiting = gameState.gameStatus === 'waiting';
      this.boardRoom = {
        id: targetGameId,
        boardType: gameState.boardType,
        lobbySeats: waiting ? gameState.players.length : undefined,
        startedSeats: waiting ? undefined : gameState.players.length,
        ended,
      };
      this.handlers.onGameState(payload);
      this.setStatus('connected');
    });

    socket.on('game_over', (payload: GameOverMessage) => {
      if (this.socket !== socket || !matchesRoom(payload?.data)) return;
      if (!hasGameEnding(payload.data, this.boardRoom)) return;
      this.boardRoom = {
        id: targetGameId,
        boardType: payload.data.gameState?.boardType ?? this.boardRoom?.boardType,
        lobbySeats: this.boardRoom?.lobbySeats,
        startedSeats: payload.data.gameState?.players.length ?? this.boardRoom?.startedSeats,
        ended: true,
      };
      if (needsSnapshot) {
        cancelWait();
        needsSnapshot = false;
        this.setStatus('connected');
      }
      this.handlers.onGameOver(payload);
    });

    socket.on('player_choice_required', (choice: PlayerChoice) => {
      if (this.socket !== socket || this.boardRoom?.ended) return;
      this.handlers.onChoiceRequired(choice);
    });

    socket.on('player_choice_canceled', (choiceId: string) => {
      this.handlers.onChoiceCanceled(choiceId);
    });

    socket.on('chat_message', (payload: ChatMessageServerPayload) => {
      this.handlers.onChatMessage(payload);
    });

    socket.on('chat_message_persisted', (payload: ChatMessagePersisted) => {
      if (this.handlers.onChatMessagePersisted) {
        this.handlers.onChatMessagePersisted(payload);
      }
    });

    socket.on('chat_history', (payload: ChatHistoryPayload) => {
      if (this.handlers.onChatHistory) {
        this.handlers.onChatHistory(payload);
      }
    });

    socket.on('decision_phase_timeout_warning', (payload: DecisionPhaseTimeoutWarningPayload) => {
      if (this.socket !== socket || this.boardRoom?.ended) return;
      if (this.handlers.onDecisionPhaseTimeoutWarning) {
        this.handlers.onDecisionPhaseTimeoutWarning(payload);
      }
    });

    socket.on('decision_phase_timed_out', (payload: DecisionPhaseTimedOutPayload) => {
      if (this.handlers.onDecisionPhaseTimedOut) {
        this.handlers.onDecisionPhaseTimedOut(payload);
      }
    });

    socket.on('rematch_requested', (payload: RematchRequestPayload) => {
      if (this.handlers.onRematchRequested) {
        this.handlers.onRematchRequested(payload);
      }
    });

    socket.on('rematch_response', (payload: RematchResponsePayload) => {
      if (this.handlers.onRematchResponse) {
        this.handlers.onRematchResponse(payload);
      }
    });

    socket.on('position_evaluation', (payload: PositionEvaluationPayload) => {
      if (this.handlers.onPositionEvaluation) {
        this.handlers.onPositionEvaluation(payload);
      }
    });

    socket.on('player_joined', (payload: PlayerJoinedPayload) => {
      if (this.socket !== socket || payload?.data?.gameId !== targetGameId) return;
      this.handlers.onPlayerJoined?.(payload);
    });

    // Chat and rematches stay open after a result, but reconnect windows are over.
    socket.on('player_disconnected', (payload: PlayerDisconnectedPayload) => {
      if (this.socket !== socket || this.boardRoom?.ended || payload?.data?.gameId !== targetGameId)
        return;
      this.handlers.onPlayerDisconnected?.(payload);
    });

    socket.on('player_reconnected', (payload: PlayerReconnectedPayload) => {
      if (this.socket !== socket || this.boardRoom?.ended || payload?.data?.gameId !== targetGameId)
        return;
      this.handlers.onPlayerReconnected?.(payload);
    });

    socket.on('error', (payload: WebSocketErrorPayload) => {
      if (needsSnapshot && payload?.event === 'join_game') {
        cancelWait();
        this.setStatus('disconnected');
      }
      this.handlers.onError(payload);
    });

    socket.on('disconnect', (reason) => {
      cancelWait();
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
    socket.on('request_reconnect', () => {
      emitJoinGame();
    });
  }

  disconnect(): void {
    this.stopSession?.();
    this.stopSession = undefined;
    if (this.socket) {
      const socket = this.socket;
      socket.io.off('ping', this.onPing);
      socket.disconnect();
      socket.removeAllListeners?.();
      this.socket = null;
    }
    this._gameId = null;
    this.boardRoom = null;
    this.setStatus('disconnected');
  }

  // Socket.IO retains the socket and can queue emits during reconnection.
  // Moves and decisions belong to the current board and must not be queued.
  submitMove(move: Move): boolean {
    if (!this.socket?.connected || !this._gameId) {
      console.warn('submitMove called without active socket/game');
      return false;
    }

    // This is a normal movement turn, outside the in-lock PlayerChoice flow.
    // The same endpoints can identify several different payments or windows.
    // Let the host re-enumerate the selected recovery in the current position.
    if (move.type === 'recovery_slide' && move.id) {
      return emitNow(this.socket, 'player_move_by_id', { gameId: this._gameId, moveId: move.id });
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
        }),
        moveType: move.type as PlayerMovePayload['move']['moveType'],
      },
    };

    return emitNow(this.socket, 'player_move', payload);
  }

  submitMoveById(moveId: string): boolean {
    if (!this.socket?.connected || !this._gameId) {
      console.warn('submitMoveById called without active socket/game');
      return false;
    }

    const payload: PlayerMoveByIdPayload = {
      gameId: this._gameId,
      moveId,
    };

    return emitNow(this.socket, 'player_move_by_id', payload);
  }

  respondToChoice(choice: PlayerChoice, selectedOption: unknown): boolean {
    if (!this.socket?.connected || !this._gameId) {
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

    return emitNow(this.socket, 'player_choice_response', response);
  }

  respondToAIFallback(offerId: string, action: 'local' | 'retry'): void {
    if (this.socket?.connected && this._gameId) {
      emitNow(this.socket, 'ai_fallback_response', { gameId: this._gameId, offerId, action });
    }
  }

  sendChatMessage(text: string): boolean {
    if (!this.socket?.connected || !this._gameId) {
      console.warn('sendChatMessage called without active socket/game');
      return false;
    }

    const payload = {
      gameId: this._gameId,
      text,
    } as ChatMessagePayload;

    return emitNow(this.socket, 'chat_message', payload);
  }

  requestRematch(): void {
    if (!this.socket?.connected || !this._gameId) {
      console.warn('requestRematch called without active socket/game');
      return;
    }

    const payload: RematchRequestClientPayload = {
      gameId: this._gameId,
    };

    emitNow(this.socket, 'rematch_request', payload);
  }

  respondToRematch(requestId: string, accept: boolean): void {
    if (!this.socket?.connected) {
      console.warn('respondToRematch called without active socket');
      return;
    }

    const payload: RematchResponseClientPayload = {
      requestId,
      accept,
    };

    emitNow(this.socket, 'rematch_respond', payload);
  }
}
