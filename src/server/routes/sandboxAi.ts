/** AI helpers of the sandbox page: evaluation, moves and the state of the AI ladder. */

import { clampAILevel } from '../../shared/utils/aiLevels';
import { servedModel } from '../services/servedModel';
import { Router, Response } from 'express';
import { AuthenticatedRequest } from '../middleware/auth';
import { createError, asyncHandler } from '../middleware/errorHandler';
import { sandboxAiRateLimiter } from '../middleware/rateLimiter';
import { logger } from '../utils/logger';
import { GameState } from '../../shared/types/game';
import { config } from '../config';
import { getAIServiceClient, type LadderHealthQuery } from '../services/AIServiceClient';
import type { PositionEvaluationPayload } from '../../shared/types/websocket';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../shared/engine/contracts/serialization';
import { isPracticeOnlyBoard } from '../../shared/engine/standardRules';

export const sandboxHelperRoutes = Router();

// Sandbox helper endpoints are explicitly gated by config.featureFlags.sandboxAi
// and are allowed to be unauthenticated so the /sandbox host can use them
// without requiring a logged-in session. Use dedicated high-limit rate limiter
// since AI games can generate many move requests per minute.
sandboxHelperRoutes.use(sandboxAiRateLimiter);

/**
 * Test/dev-only helper for evaluating arbitrary sandbox positions via the
 * Python AI service. This endpoint accepts a serialized GameState (using the
 * same wire format as scenario persistence) and returns a single
 * PositionEvaluationPayload['data'] object suitable for feeding into the
 * client-side EvaluationPanel.
 *
 * Guarded to test/development environments to avoid exposing raw evaluation
 * of arbitrary positions in production.
 */
// Maximum size for serialized game state in sandbox endpoints (100KB)
const MAX_SERIALIZED_STATE_SIZE = 100 * 1024;

function isSandboxAiEnabled(): boolean {
  return config.isTest || config.isDevelopment || config.featureFlags.sandboxAi.enabled;
}

/**
 * @openapi
 * /games/sandbox/evaluate:
 *   post:
 *     summary: Evaluate sandbox position (dev/test only)
 *     description: |
 *       Evaluates a serialized sandbox GameState via the AI service.
 *       Available only in development/test; returns 404 otherwise.
 *     tags: [Games]
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               state:
 *                 type: object
 *             required: [state]
 *     responses:
 *       200:
 *         description: Evaluation result
 *       400:
 *         description: Invalid request payload
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
sandboxHelperRoutes.post(
  '/sandbox/evaluate',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    if (!isSandboxAiEnabled()) {
      throw createError('Not found', 404, 'NOT_FOUND');
    }

    const body = (req.body || {}) as { state?: SerializedGameState };
    if (!body.state || typeof body.state !== 'object' || Array.isArray(body.state)) {
      throw createError('Missing serialized sandbox state', 400, 'INVALID_REQUEST');
    }

    // Validate payload size to prevent memory exhaustion
    const stateSize = JSON.stringify(body.state).length;
    if (stateSize > MAX_SERIALIZED_STATE_SIZE) {
      throw createError(
        `Serialized state too large (${stateSize} bytes, max ${MAX_SERIALIZED_STATE_SIZE})`,
        413,
        'PAYLOAD_TOO_LARGE'
      );
    }

    let gameState: GameState;
    try {
      gameState = deserializeGameState(body.state);
    } catch {
      throw createError('Invalid serialized sandbox state', 400, 'INVALID_REQUEST');
    }
    if (isPracticeOnlyBoard(gameState.boardType)) {
      throw createError('The computer service does not know this board', 400, 'INVALID_REQUEST');
    }
    const aiClient = getAIServiceClient();
    try {
      const response = await aiClient.evaluatePositionMulti(gameState);

      const data: PositionEvaluationPayload['data'] = {
        gameId: gameState.id,
        moveNumber: response.move_number,
        boardType: (response.board_type as GameState['boardType']) ?? gameState.boardType,
        perPlayer: response.per_player,
        engineProfile: response.engine_profile,
        evaluationScale: response.evaluation_scale,
      };

      res.status(200).json(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'AI Service failed to evaluate sandbox position';
      logger.warn('Sandbox position evaluation failed', {
        gameId: gameState.id,
        error: message,
      });
      res.status(503).json({
        error:
          'Sandbox AI evaluation is unavailable. Ensure the AI service is running and analysis mode is enabled.',
        details: message,
      });
    }
  })
);

sandboxHelperRoutes.get(
  '/sandbox/ai/health',
  asyncHandler(async (_req: AuthenticatedRequest, res: Response) => {
    if (!isSandboxAiEnabled()) {
      throw createError('Not found', 404, 'NOT_FOUND');
    }

    const aiClient = getAIServiceClient();
    const healthy = await aiClient.healthCheck();

    res.status(healthy ? 200 : 503).json({
      status: healthy ? 'healthy' : 'degraded',
    });
  })
);

/**
 * Sandbox helper for requesting an AI move via the Python AI service.
 *
 * This endpoint accepts a serialized sandbox GameState (see
 * src/shared/engine/contracts/serialization.ts) plus a numeric difficulty,
 * then returns the selected Move. It is primarily used by the client-side
 * /sandbox host so that local sandbox games can use the same canonical
 * difficulty ladder (minimax/mcts/descent + neural variants) as backend games.
 */
/**
 * @openapi
 * /games/sandbox/ai/move:
 *   post:
 *     summary: Get sandbox AI move (dev/test or feature-flagged)
 *     description: |
 *       Returns an AI move for a serialized sandbox GameState.
 *       Enabled in development/test or when sandbox AI endpoints are explicitly enabled.
 *     tags: [Games]
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               state:
 *                 type: object
 *               difficulty:
 *                 type: integer
 *                 minimum: 1
 *                 maximum: 10
 *               playerNumber:
 *                 type: integer
 *             required: [state]
 *     responses:
 *       200:
 *         description: AI move response
 *       400:
 *         description: Invalid request payload
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
sandboxHelperRoutes.post(
  '/sandbox/ai/move',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    if (!isSandboxAiEnabled()) {
      throw createError('Not found', 404, 'NOT_FOUND');
    }

    const body = (req.body || {}) as {
      state?: SerializedGameState;
      difficulty?: number;
      playerNumber?: number;
    };

    if (!body.state || typeof body.state !== 'object' || Array.isArray(body.state)) {
      throw createError('Missing serialized sandbox state', 400, 'INVALID_REQUEST');
    }

    // Validate payload size to prevent memory exhaustion
    const stateSize = JSON.stringify(body.state).length;
    if (stateSize > MAX_SERIALIZED_STATE_SIZE) {
      throw createError(
        `Serialized state too large (${stateSize} bytes, max ${MAX_SERIALIZED_STATE_SIZE})`,
        413,
        'PAYLOAD_TOO_LARGE'
      );
    }

    let gameState: GameState;
    try {
      gameState = deserializeGameState(body.state);
    } catch {
      throw createError('Invalid serialized sandbox state', 400, 'INVALID_REQUEST');
    }
    if (isPracticeOnlyBoard(gameState.boardType)) {
      throw createError('The computer service does not play this board', 400, 'INVALID_REQUEST');
    }
    const playerNumber = body.playerNumber ?? gameState.currentPlayer;
    if (
      !Number.isInteger(playerNumber) ||
      playerNumber < 1 ||
      playerNumber > gameState.players.length
    ) {
      throw createError('Invalid playerNumber', 400, 'INVALID_REQUEST');
    }

    const difficultyRaw = body.difficulty;
    const difficulty =
      typeof difficultyRaw === 'number' && Number.isFinite(difficultyRaw)
        ? clampAILevel(difficultyRaw)
        : 5;

    const aiClient = getAIServiceClient();
    const controller = new AbortController();
    const disconnect = () => {
      if (!res.writableEnded) controller.abort();
    };
    res.once('close', disconnect);
    try {
      if (res.destroyed) return;
      const requestStart = performance.now();
      const response = await aiClient.getAIMove(
        gameState,
        playerNumber,
        difficulty,
        undefined,
        undefined,
        {
          signal: controller.signal,
        }
      );
      if (controller.signal.aborted) return;
      const latencyMs = Math.round(performance.now() - requestStart);
      const identity = servedModel(response);
      res.status(200).json({
        move: response.move,
        evaluation: response.evaluation,
        thinkingTimeMs: response.thinking_time_ms,
        aiType: response.ai_type,
        difficulty: response.difficulty,
        heuristicProfileId: response.heuristic_profile_id,
        ...identity,
        evalMode: response.eval_mode,
        simulationBudget: response.simulation_budget,
        device: response.device,
        searchStatsSummary: response.search_stats_summary,
        aiTier: difficulty,
        latencyMs,
        fallbackUsed: identity.fallbackReason !== null,
      });
    } catch (err) {
      if (controller.signal.aborted) return;
      const message =
        err instanceof Error ? err.message : 'AI Service failed to generate sandbox move';
      logger.warn('Sandbox AI move request failed', {
        gameId: gameState.id,
        playerNumber,
        difficulty,
        error: message,
      });
      res.status(503).json({
        error:
          'Sandbox AI move is unavailable. Ensure the AI service is running and sandbox AI endpoints are enabled.',
        details: message,
      });
    } finally {
      res.off('close', disconnect);
    }
  })
);

/**
 * Sandbox helper for inspecting the effective AI ladder configuration and
 * artifact availability from the Python AI service.
 *
 * Proxies `/internal/ladder/health` so the sandbox UI can verify that the
 * expected NN/NNUE checkpoints + heuristic profiles are available for the
 * current board type / player count.
 */
/**
 * @openapi
 * /games/sandbox/ai/ladder/health:
 *   get:
 *     summary: Get sandbox AI ladder health (dev/test or feature-flagged)
 *     description: |
 *       Proxies the AI service ladder health for sandbox diagnostics.
 *       Enabled in development/test or when sandbox AI endpoints are explicitly enabled.
 *     tags: [Games]
 *     parameters:
 *       - in: query
 *         name: boardType
 *         schema:
 *           type: string
 *       - in: query
 *         name: numPlayers
 *         schema:
 *           type: integer
 *           minimum: 2
 *           maximum: 4
 *       - in: query
 *         name: difficulty
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 10
 *     responses:
 *       200:
 *         description: Ladder health response
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
sandboxHelperRoutes.get(
  '/sandbox/ai/ladder/health',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    if (!isSandboxAiEnabled()) {
      throw createError('Not found', 404, 'NOT_FOUND');
    }

    const rawBoardType = typeof req.query.boardType === 'string' ? req.query.boardType : undefined;
    const rawNumPlayers =
      typeof req.query.numPlayers === 'string' ? req.query.numPlayers : undefined;
    const rawDifficulty =
      typeof req.query.difficulty === 'string' ? req.query.difficulty : undefined;

    const boardType = rawBoardType;
    const numPlayers =
      rawNumPlayers !== undefined
        ? Math.max(2, Math.min(4, parseInt(rawNumPlayers, 10)))
        : undefined;
    const difficulty =
      rawDifficulty !== undefined ? clampAILevel(parseInt(rawDifficulty, 10)) : undefined;

    const aiClient = getAIServiceClient();
    try {
      const query: LadderHealthQuery = {};
      if (boardType) {
        query.boardType = boardType;
      }
      if (typeof numPlayers === 'number' && Number.isFinite(numPlayers)) {
        query.numPlayers = numPlayers;
      }
      if (typeof difficulty === 'number' && Number.isFinite(difficulty)) {
        query.difficulty = difficulty;
      }

      const data = await aiClient.getLadderHealth(query);
      res.status(200).json(data);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'AI Service failed to fetch ladder health';
      logger.warn('Sandbox AI ladder health request failed', {
        boardType,
        numPlayers,
        difficulty,
        error: message,
      });
      res.status(503).json({
        error:
          'Sandbox AI ladder health is unavailable. Ensure the AI service is running and sandbox AI endpoints are enabled.',
        details: message,
      });
    }
  })
);
