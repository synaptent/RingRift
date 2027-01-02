import type { Response } from 'express';
import { config } from '../../config';
import { ErrorCodes, ErrorCodeMessages, type ErrorCode } from '../../errors';
import type { RulesResult } from '../../game/RulesBackendFacade';
import { getAuthUserId, type AuthenticatedRequest } from '../../middleware/auth';
import { createError } from '../../middleware/errorHandler';
import { logger } from '../../utils/logger';
import type { WebSocketServer } from '../../websocket/server';
import { GameIdParamSchema, MoveSchema, type MoveInput } from '../../../shared/validation/schemas';

function refuse(
  res: Response,
  status: number,
  code: ErrorCode,
  message: string = ErrorCodeMessages[code]
): void {
  res.status(status).json({ success: false, error: { code, message } });
}

/** Play a move over HTTP, with the same checks and results as over the WebSocket. */
export async function submitMove(
  req: AuthenticatedRequest,
  res: Response,
  wsServer: WebSocketServer | null
): Promise<void> {
  // Feature flag guard - behave as if the route does not exist when
  // the harness is disabled, so production can keep the surface dark.
  if (!config.featureFlags.httpMoveHarness.enabled) {
    throw createError('Route not found', 404, 'RESOURCE_ROUTE_NOT_FOUND');
  }

  if (!wsServer || typeof wsServer.handlePlayerMoveFromHttp !== 'function') {
    throw createError('Service temporarily unavailable', 503, 'SERVER_SERVICE_UNAVAILABLE');
  }

  // Validate gameId parameter
  const paramResult = GameIdParamSchema.safeParse(req.params);
  if (!paramResult.success) {
    throw createError('Invalid game ID format', 400, 'INVALID_GAME_ID');
  }
  const { gameId } = paramResult.data;
  const userId = getAuthUserId(req);

  // Validate move payload using the same wire-level MoveSchema used
  // by WebSocket player_move. Support both a bare Move payload and a
  // wrapped { move } object so that internal harnesses and the public
  // gameApi.makeMove client helper can share this endpoint.
  const rawBody = req.body as unknown;
  const candidateMove =
    rawBody && typeof rawBody === 'object'
      ? ((rawBody as Record<string, unknown>).move ?? rawBody)
      : rawBody;

  const moveResult = MoveSchema.safeParse(candidateMove);
  if (!moveResult.success) {
    refuse(res, 400, ErrorCodes.GAME_INVALID_MOVE);
    return;
  }
  const moveInput: MoveInput = moveResult.data;

  // Apply timeout protection to prevent unbounded hangs on lock contention or
  // rules engine deadlocks. Returns 504 Gateway Timeout if exceeded.
  const timeoutMs = config.featureFlags.httpMoveHarness.timeoutMs;
  let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_, reject) => {
    timeoutHandle = setTimeout(() => reject(new Error('HTTP_MOVE_HARNESS_TIMEOUT')), timeoutMs);
  });

  let rulesResult: RulesResult | undefined;
  try {
    rulesResult = await Promise.race([
      wsServer.handlePlayerMoveFromHttp(gameId, userId, moveInput),
      timeoutPromise,
    ]);
  } catch (error) {
    // Handle timeout specifically
    const message = error instanceof Error ? error.message : String(error);
    if (message === 'HTTP_MOVE_HARNESS_TIMEOUT') {
      logger.warn('HTTP move harness request timed out', {
        gameId,
        userId,
        timeoutMs,
      });
      refuse(res, 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      return;
    }

    if (message === 'Database not available') {
      refuse(res, 503, ErrorCodes.SERVER_DATABASE_UNAVAILABLE);
      return;
    }

    if (message === 'Game not found') {
      refuse(res, 404, ErrorCodes.GAME_NOT_FOUND);
      return;
    }

    if (message === 'Game is not active') {
      refuse(res, 400, ErrorCodes.GAME_ALREADY_ENDED);
      return;
    }

    if (
      message === 'Spectators cannot make moves' ||
      message === 'Current user is not a player in this game' ||
      message === 'Current socket user is not a player in this game'
    ) {
      refuse(res, 403, ErrorCodes.RESOURCE_ACCESS_DENIED);
      return;
    }

    if (message.toLowerCase().includes('not your turn')) {
      refuse(res, 400, ErrorCodes.GAME_NOT_YOUR_TURN);
      return;
    }

    if (message === 'Invalid move position payload' || message === 'Move destination is required') {
      refuse(res, 400, ErrorCodes.GAME_INVALID_MOVE);
      return;
    }

    // For all other domain-level rejections surfaced as exceptions, treat
    // them as illegal moves rather than generic server errors so that the
    // HTTP harness mirrors the WebSocket MOVE_REJECTED semantics.
    logger.warn('Engine rejected move via HTTP harness (exception path)', {
      gameId,
      userId,
      error: message,
    });
    refuse(res, 400, ErrorCodes.GAME_INVALID_MOVE, 'Move was not valid in the current game state');
    return;
  } finally {
    if (timeoutHandle !== undefined) {
      clearTimeout(timeoutHandle);
    }
  }

  // Defensive: handle an explicit non-success RulesResult if the host path
  // ever returns one instead of throwing.
  if (!rulesResult || !rulesResult.success) {
    logger.warn('Engine rejected move via HTTP harness (result path)', {
      gameId,
      userId,
      reason: rulesResult?.error,
    });
    refuse(
      res,
      400,
      ErrorCodes.GAME_INVALID_MOVE,
      rulesResult?.error || 'Move was not valid in the current game state'
    );
    return;
  }

  res.status(200).json({
    success: true,
    data: {
      gameId,
      gameState: rulesResult.gameState,
      gameResult: rulesResult.gameResult ?? null,
    },
  });
}
