import type { Move, PlayerChoice } from '../../shared/types/game';
import type {
  ChatMessageServerPayload,
  ChatMessagePersisted,
  ChatHistoryPayload,
  GameStateUpdateMessage,
  GameOverMessage,
  WebSocketErrorPayload,
  DecisionPhaseTimeoutWarningPayload,
  DecisionPhaseTimedOutPayload,
  RematchRequestPayload,
  RematchResponsePayload,
  PositionEvaluationPayload,
  PlayerJoinedPayload,
  PlayerDisconnectedPayload,
  PlayerReconnectedPayload,
} from '../../shared/types/websocket';

/**
 * Thin, host-agnostic domain API surface for client-side game logic.
 *
 * This module defines the minimal callback/command interface that
 * client code uses to interact with an underlying game session,
 * without coupling components directly to Socket.IO or React state.
 *
 * Initial scope:
 * - WebSocket-style event callbacks (state, game over, error, chat).
 * - Commands to connect/disconnect, submit moves, respond to choices,
 *   and send chat messages.
 *
 * Future scope:
 * - Support for offline/sandbox engines behind the same interface.
 * - Pluggable transports (WebSocket, WebRTC, local mocks).
 */

export type ConnectionStatus = 'disconnected' | 'connecting' | 'connected' | 'reconnecting';

export interface GameEventHandlers {
  onGameState: (message: GameStateUpdateMessage) => void;
  onGameOver: (message: GameOverMessage) => void;
  onChoiceRequired: (choice: PlayerChoice) => void;
  onChoiceCanceled: (choiceId: string) => void;
  onChatMessage: (payload: ChatMessageServerPayload) => void;
  onError: (payload: WebSocketErrorPayload | unknown) => void;
  onDisconnect: (reason: string) => void;
  onConnectionStatusChange?: (status: ConnectionStatus) => void;
  /** The server's regular check arrived, so the connection still works. */
  onHeartbeat?: () => void;
  /** Optional handler for decision-phase timeout warnings (countdown UX). */
  onDecisionPhaseTimeoutWarning?: (payload: DecisionPhaseTimeoutWarningPayload) => void;
  /** Optional handler for final decision-phase timeout + auto-resolve events. */
  onDecisionPhaseTimedOut?: (payload: DecisionPhaseTimedOutPayload) => void;
  /** Optional handler for persisted chat messages with full metadata. */
  onChatMessagePersisted?: (payload: ChatMessagePersisted) => void;
  /** Optional handler for chat history received on join. */
  onChatHistory?: (payload: ChatHistoryPayload) => void;
  /** Last validated offer still awaiting an outcome across a transport retry. */
  getRematchRequestId?: () => string | undefined;
  /** Optional handler for incoming rematch requests. */
  onRematchRequested?: (payload: RematchRequestPayload) => void;
  /** Optional handler for rematch responses (accepted/declined/expired). */
  onRematchResponse?: (payload: RematchResponsePayload) => void;
  /** Optional handler for AI position evaluation events (analysis mode). */
  onPositionEvaluation?: (payload: PositionEvaluationPayload) => void;
  /** Ordinary room joins can include a player returning after the grace period. */
  onPlayerJoined?: (payload: PlayerJoinedPayload) => void;
  /** Optional handler for when another player in the game disconnects. */
  onPlayerDisconnected?: (payload: PlayerDisconnectedPayload) => void;
  /** Optional handler for when a disconnected player reconnects. */
  onPlayerReconnected?: (payload: PlayerReconnectedPayload) => void;
}

export interface GameConnection {
  /** Identifier for the connected game, if any. */
  readonly gameId: string | null;
  /** Current connection status. */
  readonly status: ConnectionStatus;
  /** Allow a same-room retry when either the result or the final board is missing. */
  readonly canRetryResult?: boolean;

  /** The app passes its displayed account, or null for a signed-out viewer.
   * Standalone adapters may omit the account when no profile is mounted. */
  connect(gameId: string, viewerId?: string | null): Promise<void>;

  /** Disconnect from the current game and release resources. */
  disconnect(): void;

  /** Submit a canonical Move to the backend. True on local send only. */
  submitMove(move: Move): boolean;

  /** Submit one of the authoritative moves from the latest game_state by id. True on local send only. */
  submitMoveById(moveId: string): boolean;

  /** True on local send only. This does not confirm server acceptance. */
  respondToChoice(choice: PlayerChoice, selectedOption: unknown): boolean;

  /** True on local send only. A fresh snapshot confirms the fallback choice. */
  respondToAIFallback(offerId: string, action: 'local' | 'retry'): boolean;

  /** True when emitted locally. Delivery is confirmed separately by the server. */
  sendChatMessage(text: string): boolean;

  /** Request a rematch. True on local send only. */
  requestRematch(attemptId?: string): boolean;

  /** Answer a rematch request. True on local send only. */
  respondToRematch(requestId: string, accept: boolean): boolean;
}
