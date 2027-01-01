import { ZodError } from 'zod';
import type { PlayerChoiceResponse } from '../../../shared/types/game';
import type { WebSocketErrorCode } from '../../../shared/types/websocket';
import {
  WebSocketPayloadSchemas,
  type PlayerMoveByIdPayload,
  type PlayerMovePayload,
} from '../../../shared/validation/websocketSchemas';
import { GameSaveError } from '../../game/GameSaveError';
import type { GameSessionManager } from '../../game/GameSessionManager';
import { getMetricsService } from '../../services/MetricsService';
import { logger } from '../../utils/logger';
import type { AuthenticatedSocket } from '../server';
import { emitError, rejectInvalidPayload } from '../socketErrors';

interface Moves {
  play(payload: PlayerMovePayload): Promise<void>;
  playById(payload: PlayerMoveByIdPayload): Promise<void>;
}

type MoveEvent = 'player_move' | 'player_move_by_id';
type Refusal = [metric: string, code: WebSocketErrorCode, message: string];

const NOT_ALLOWED: Refusal = [
  'authz',
  'ACCESS_DENIED',
  'You are not allowed to make moves in this game',
];
const BAD_POSITION: Refusal = ['invalid_payload', 'INVALID_PAYLOAD', 'Invalid move payload'];

/** Known reasons. Anything else is a move that the rules don't allow. */
const REFUSALS = new Map<string, Refusal>([
  ['Game not found', ['game_not_found', 'GAME_NOT_FOUND', 'Game not found']],
  ['Game is not active', ['game_not_active', 'INTERNAL_ERROR', 'Game is not active']],
  ['Spectators cannot make moves', NOT_ALLOWED],
  ['Current socket user is not a player in this game', NOT_ALLOWED],
  ['Not in game room', NOT_ALLOWED],
]);

/** Reasons that only a move with a position can have. */
const POSITION_REFUSALS = new Map<string, Refusal>([
  ['Invalid move position payload', BAD_POSITION],
  ['Move destination is required', BAD_POSITION],
]);

const WORDS = {
  player_move: {
    log: 'move',
    failed: 'Unable to process move',
    illegal: 'Move was not valid in the current game state',
  },
  player_move_by_id: {
    log: 'move by id',
    failed: 'Unable to process move selection',
    illegal: 'Move selection was not valid in the current game state',
  },
};

/** Tell the player why a move was not played, and count the reason. */
function refuseMove(socket: AuthenticatedSocket, event: MoveEvent, error: unknown): void {
  if (error instanceof ZodError) return rejectInvalidPayload(socket, event, error);
  if (error instanceof GameSaveError) return; // The session notified the entire room.

  const message = error instanceof Error ? error.message : String(error);
  const words = WORDS[event];
  let refusal = REFUSALS.get(message);
  if (event === 'player_move') refusal ??= POSITION_REFUSALS.get(message);

  if (message === 'Database not available') {
    logger.error(`Error handling player ${words.log} (database not available)`, {
      gameId: socket.gameId,
      socketId: socket.id,
      userId: socket.userId,
      error: message,
    });
    refusal = ['db_unavailable', 'INTERNAL_ERROR', words.failed];
  } else if (!refusal) {
    logger.warn(`Engine rejected ${words.log}`, {
      socketId: socket.id,
      userId: socket.userId,
      gameId: socket.gameId,
      message,
    });
    refusal = ['rules_invalid', 'MOVE_REJECTED', words.illegal];
  }

  const [metric, code, text] = refusal;
  getMetricsService().recordMoveRejected(metric);
  emitError(socket, code, text, event);
}

/** Moves, answers to choices, and the offer to go on without the computer player. */
export function registerMoveHandlers(
  socket: AuthenticatedSocket,
  sessions: GameSessionManager,
  moves: Moves
): void {
  socket.on('ai_fallback_response', async (data: unknown) => {
    const parsed = WebSocketPayloadSchemas.ai_fallback_response.safeParse(data);
    if (!parsed.success || !socket.userId || socket.gameId !== parsed.data.gameId) {
      emitError(socket, 'ACCESS_DENIED', 'Invalid opponent response', 'ai_fallback_response');
      return;
    }
    const { gameId, offerId, action } = parsed.data;
    const userId = socket.userId;
    try {
      await sessions.withGameLock(gameId, async () => {
        const session = sessions.getSession(gameId);
        if (!session || !(await session.respondToAIFallback(userId, offerId, action))) {
          emitError(
            socket,
            'ACCESS_DENIED',
            'Opponent offer expired or unavailable',
            'ai_fallback_response'
          );
        }
      });
    } catch (err) {
      logger.error('Failed to resume AI turn', { gameId, err });
      emitError(socket, 'INTERNAL_ERROR', 'Unable to resume AI turn', 'ai_fallback_response');
    }
  });

  socket.on('player_move', async (data: unknown) => {
    try {
      const payload = WebSocketPayloadSchemas.player_move.parse(data);
      await moves.play(payload);
    } catch (error) {
      refuseMove(socket, 'player_move', error);
    }
  });

  // Handle canonical Move selection by id. This allows clients to:
  //   1. Fetch legal moves via game_state.validMoves (including advanced
  //      decision phases such as line_processing / territory_processing),
  //   2. Choose a Move.id on the client,
  //   3. Send { gameId, moveId } to have the backend resolve and apply
  //      the selected Move via GameEngine.makeMoveById.
  socket.on('player_move_by_id', async (data: unknown) => {
    try {
      const payload = WebSocketPayloadSchemas.player_move_by_id.parse(data);
      await moves.playById(payload);
    } catch (error) {
      refuseMove(socket, 'player_move_by_id', error);
    }
  });

  socket.on('player_choice_response', (data: unknown) => {
    try {
      const response = WebSocketPayloadSchemas.player_choice_response.parse(
        data
      ) as PlayerChoiceResponse<unknown>;

      const gameId = socket.gameId;
      if (!gameId) {
        throw new Error('player_choice_response received without an active gameId');
      }

      const session = sessions.getSession(gameId);
      if (!session) {
        throw new Error(`No active session found for gameId=${gameId}`);
      }

      // Game-level authorization: ensure that the responding socket
      // belongs to the human player associated with response.playerNumber.
      const gameState = session.getGameState();

      if (gameState.gameStatus !== 'active') {
        throw new Error('Game is not active');
      }

      // Spectator enforcement: strictly reject choice responses from spectators
      if (socket.userId && gameState.spectators.includes(socket.userId)) {
        throw new Error('Spectators cannot respond to player choices');
      }

      const player = gameState.players.find((p) => p.playerNumber === response.playerNumber);

      if (!player || player.type !== 'human' || player.id !== socket.userId) {
        throw new Error('Current socket user is not the player for this choice');
      }

      if (!session.getInteractionHandler().handleChoiceResponse(response, socket.id)) {
        emitError(
          socket,
          'CHOICE_REJECTED',
          'This reply does not match your current choice.',
          'player_choice_response'
        );
      }
    } catch (error) {
      if (error instanceof ZodError) {
        rejectInvalidPayload(socket, 'player_choice_response', error);
        return;
      }

      const message = error instanceof Error ? error.message : String(error);

      if (message === 'Spectators cannot respond to player choices') {
        emitError(
          socket,
          'ACCESS_DENIED',
          'Spectators cannot respond to player choices',
          'player_choice_response'
        );
      } else if (
        message === 'Game is not active' ||
        message.startsWith('playerNumber mismatch for choice') ||
        message.startsWith('Invalid selectedOption for choice')
      ) {
        emitError(
          socket,
          'CHOICE_REJECTED',
          'Choice response was not valid for the current game state',
          'player_choice_response'
        );
      } else if (message === 'Current socket user is not the player for this choice') {
        emitError(
          socket,
          'CHOICE_REJECTED',
          'You are not allowed to respond to this choice',
          'player_choice_response'
        );
      } else if (message.includes('No active session found')) {
        emitError(socket, 'GAME_NOT_FOUND', 'Game not found', 'player_choice_response');
      } else {
        logger.error('Error handling player_choice_response', {
          socketId: socket.id,
          userId: socket.userId,
          gameId: socket.gameId,
          error: error instanceof Error ? error.message : String(error),
        });
        emitError(socket, 'INTERNAL_ERROR', 'Invalid choice response', 'player_choice_response');
      }
    }
  });
}
