import { MAX_AI_LEVEL, isAILevel } from '../../../shared/utils/aiLevels';
import crypto from 'crypto';
import { Router, Response } from 'express';
import {
  Prisma,
  GameStatus as PrismaGameStatus,
  BoardType as PrismaBoardType,
} from '@prisma/client';
import { getDatabaseClient } from '../../database/connection';
import { AuthenticatedRequest, getAuthUserId } from '../../middleware/auth';
import { createError, asyncHandler } from '../../middleware/errorHandler';
import { consumeRateLimit } from '../../middleware/rateLimiter';
import { httpLogger, logger } from '../../utils/logger';
import { p2002Target } from '../../utils/prismaErrors';
import { CreateGameSchema, CreateGameInput } from '../../../shared/validation/schemas';
import { AiOpponentsConfig, GameState } from '../../../shared/types/game';
import { generateGameSeed } from '../../../shared/utils/rng';
import { hasLevels, rulesForNewGame } from '../../../shared/engine/standardRules';
import { config } from '../../config';
import type { GameRouteContext } from './routeContext';

/**
 * @openapi
 * /games:
 *   post:
 *     summary: Create new game
 *     description: |
 *       Creates a new game with the specified settings.
 *       The authenticated user becomes player 1 (game creator).
 *
 *       Rate limited (defaults, configurable via RATE_LIMIT_GAME_CREATE_*):
 *       - 20 games per 10 minutes per user
 *       - 50 games per 10 minutes per IP address
 *
 *       AI games:
 *       - Cannot be rated (isRated must be false)
 *       - Start immediately only if the creator and AI opponents fill every seat
 *       - Must provide difficulty for each AI opponent
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             $ref: '#/components/schemas/CreateGameRequest'
 *     responses:
 *       201:
 *         description: Game created successfully
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                   example: true
 *                 data:
 *                   type: object
 *                   properties:
 *                     game:
 *                       $ref: '#/components/schemas/Game'
 *                 message:
 *                   type: string
 *                   example: Game created successfully
 *       400:
 *         description: Invalid game configuration
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             examples:
 *               aiUnrated:
 *                 summary: AI games must be unrated
 *                 value:
 *                   success: false
 *                   error:
 *                     code: GAME_AI_UNRATED
 *                     message: AI games cannot be rated
 *               invalidAiConfig:
 *                 summary: Invalid AI configuration
 *                 value:
 *                   success: false
 *                   error:
 *                     code: VALIDATION_INVALID_AI_CONFIG
 *                     message: Must provide difficulty for each AI opponent
 *               invalidDifficulty:
 *                 summary: Invalid difficulty level
 *                 value:
 *                   success: false
 *                   error:
 *                     code: VALIDATION_INVALID_DIFFICULTY
 *                     message: AI difficulty must be between 1 and 20
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       429:
 *         description: Rate limit exceeded
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: RATE_LIMIT_GAME_CREATE
 *                 message: Too many games created in a short period. Please try again later.
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
function isInviteCodeUniqueCollision(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false;
  }
  const code = (error as { code?: unknown }).code;
  if (code !== 'P2002') {
    return false;
  }
  const targets = p2002Target((error as { meta?: unknown }).meta);
  return targets.some((entry) => {
    const normalized = entry.toLowerCase();
    return normalized.includes('invitecode') || normalized.includes('invite_code');
  });
}

function setRetryAfterHeader(res: Response, retryAfter: unknown): void {
  if (typeof retryAfter === 'number' && Number.isFinite(retryAfter) && retryAfter > 0) {
    res.setHeader('Retry-After', String(Math.max(1, Math.ceil(retryAfter))));
  }
}

export function registerCreateGameRoute(router: Router, context: GameRouteContext): void {
  router.post(
    '/',
    asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
      const gameData: CreateGameInput = CreateGameSchema.parse(req.body);
      const userId = getAuthUserId(req);

      // req.ip already applies the trust proxy setting. Never read the header here.
      const clientIp = req.ip || 'unknown';

      const userQuota = await consumeRateLimit('gameCreateUser', userId, req);
      if (!userQuota.allowed) {
        logger.warn('Game creation quota exceeded for user', {
          userId,
          ip: clientIp,
          limiter: 'gameCreateUser',
          retryAfter: userQuota.retryAfter,
        });
        setRetryAfterHeader(res, userQuota.retryAfter);

        throw createError(
          'Too many games created in a short period. Please try again later.',
          429,
          'GAME_CREATE_RATE_LIMITED'
        );
      }

      const ipQuota = await consumeRateLimit('gameCreateIp', clientIp, req);
      if (!ipQuota.allowed) {
        logger.warn('Game creation quota exceeded for IP', {
          userId,
          ip: clientIp,
          limiter: 'gameCreateIp',
          retryAfter: ipQuota.retryAfter,
        });
        setRetryAfterHeader(res, ipQuota.retryAfter);

        throw createError(
          'Too many games created from this IP address. Please try again later.',
          429,
          'GAME_CREATE_RATE_LIMITED'
        );
      }

      const prisma = getDatabaseClient();
      if (!prisma) {
        throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
      }

      if (gameData.aiOpponents && gameData.aiOpponents.count > 0) {
        if (gameData.aiOpponents.count > gameData.maxPlayers - 1) {
          throw createError('Too many AI seats', 400, 'INVALID_AI_CONFIG');
        }
        if (gameData.isRated) {
          throw createError('AI games cannot be rated', 400, 'AI_GAMES_UNRATED');
        }

        if (gameData.aiOpponents.difficulty.length < gameData.aiOpponents.count) {
          throw createError(
            'Must provide difficulty for each AI opponent',
            400,
            'INVALID_AI_CONFIG'
          );
        }

        for (const diff of gameData.aiOpponents.difficulty) {
          if (!isAILevel(diff)) {
            throw createError(
              `AI difficulty must be between 1 and ${MAX_AI_LEVEL}`,
              400,
              'INVALID_DIFFICULTY'
            );
          }
        }
      }

      const initialGameState: {
        aiOpponents?: AiOpponentsConfig;
        rulesOptions?: GameState['rulesOptions'];
        calibration?: {
          isCalibrationGame: boolean;
          difficulty?: number;
        };
      } = {};
      if (gameData.aiOpponents && gameData.aiOpponents.count > 0) {
        initialGameState.aiOpponents = gameData.aiOpponents;
      }

      if (gameData.isCalibrationGame) {
        const ai = gameData.aiOpponents;
        if (!ai?.count || ai.mode === 'local_heuristic') {
          throw createError('Calibration requires a service opponent', 400, 'INVALID_AI_CONFIG');
        }
        const difficulty =
          gameData.calibrationDifficulty ?? Math.max(...ai.difficulty.slice(0, ai.count));
        if (!ai.difficulty.slice(0, ai.count).includes(difficulty)) {
          throw createError('Calibration must target a selected level', 400, 'INVALID_AI_CONFIG');
        }
        initialGameState.calibration = { isCalibrationGame: true, difficulty };
      }

      const requestedRulesOptions = gameData.rulesOptions;
      const requestedRingsPerPlayer = requestedRulesOptions?.ringsPerPlayer;
      const requestedLpsRoundsRequired = requestedRulesOptions?.lpsRoundsRequired;
      if (
        config.isProduction &&
        (requestedRingsPerPlayer !== undefined || requestedLpsRoundsRequired !== undefined)
      ) {
        throw createError(
          'Experimental rulesOptions overrides are not permitted in production.',
          400,
          'INVALID_RULES_OPTIONS'
        );
      }

      if (
        requestedRulesOptions?.scoring !== undefined ||
        requestedRulesOptions?.pointsTarget !== undefined ||
        requestedRulesOptions?.territoryClaim !== undefined ||
        requestedRulesOptions?.recovery !== undefined ||
        requestedRulesOptions?.landTarget !== undefined ||
        requestedRulesOptions?.landSpaces !== undefined ||
        requestedRulesOptions?.claimStacks !== undefined ||
        requestedRulesOptions?.territoryRules !== undefined ||
        requestedRulesOptions?.realMoves !== undefined ||
        requestedRulesOptions?.leaveRing !== undefined ||
        requestedRulesOptions?.leftRings !== undefined ||
        requestedRulesOptions?.boardEdges !== undefined ||
        requestedRulesOptions?.territoryJoins !== undefined
      ) {
        throw createError(
          'Name the rules in rulesChoice. The single options are not accepted.',
          400,
          'INVALID_RULES_OPTIONS'
        );
      }

      const { rulesChoice } = gameData;
      if (rulesChoice?.claim && !rulesChoice.classic && hasLevels(gameData.boardType)) {
        // A page from before the three rulesets: better no game than another one than was chosen.
        throw createError(
          'These rules are no longer offered on this board. Reload the page and choose again.',
          400,
          'INVALID_RULES_OPTIONS'
        );
      }

      const swapRuleEnabled =
        gameData.maxPlayers === 2
          ? typeof requestedRulesOptions?.swapRuleEnabled === 'boolean'
            ? requestedRulesOptions.swapRuleEnabled
            : false
          : undefined;
      const ringsPerPlayer =
        typeof requestedRingsPerPlayer === 'number' ? requestedRingsPerPlayer : undefined;
      const lpsRoundsRequired =
        typeof requestedLpsRoundsRequired === 'number' ? requestedLpsRoundsRequired : undefined;

      const effectiveRulesOptions: NonNullable<GameState['rulesOptions']> = {
        // The computer's levels were measured with the classic rules.
        ...rulesForNewGame(
          gameData.boardType,
          gameData.maxPlayers,
          gameData.isCalibrationGame ? { classic: true } : rulesChoice
        ),
        ...(swapRuleEnabled !== undefined ? { swapRuleEnabled } : {}),
        ...(ringsPerPlayer !== undefined ? { ringsPerPlayer } : {}),
        ...(lpsRoundsRequired !== undefined ? { lpsRoundsRequired } : {}),
      };
      if (Object.keys(effectiveRulesOptions).length > 0) {
        initialGameState.rulesOptions = effectiveRulesOptions;
      }

      const hasAIOpponents = gameData.aiOpponents && gameData.aiOpponents.count > 0;
      const full = hasAIOpponents && gameData.aiOpponents?.count === gameData.maxPlayers - 1;
      const initialStatus = full ? PrismaGameStatus.active : PrismaGameStatus.waiting;
      const startedAt = full ? new Date() : undefined;

      const rngSeed = typeof gameData.seed === 'number' ? gameData.seed : generateGameSeed();

      let game: Awaited<ReturnType<typeof prisma.game.create>> | undefined;
      for (let attempt = 0; attempt <= 5; attempt++) {
        const inviteCode = crypto.randomBytes(6).toString('base64url').slice(0, 8);
        const existing = await prisma.game.findUnique({
          where: { inviteCode },
          select: { id: true },
        });
        if (existing) {
          if (attempt >= 5) {
            throw createError(
              'Failed to generate unique invite code',
              500,
              'INVITE_CODE_GENERATION_FAILED'
            );
          }
          continue;
        }
        try {
          game = await prisma.game.create({
            data: {
              boardType: gameData.boardType as PrismaBoardType,
              maxPlayers: gameData.maxPlayers,
              timeControl: gameData.timeControl,
              isRated: gameData.isRated,
              allowSpectators: !gameData.isPrivate,
              player1Id: userId,
              status: initialStatus,
              gameState: initialGameState as Prisma.InputJsonValue,
              inviteCode,
              rngSeed,
              createdAt: new Date(),
              updatedAt: new Date(),
              ...(startedAt && { startedAt }),
            },
            include: {
              player1: { select: { id: true, username: true, rating: true } },
            },
          });
          break;
        } catch (error: unknown) {
          if (isInviteCodeUniqueCollision(error)) {
            if (attempt >= 5) {
              throw createError(
                'Failed to generate unique invite code',
                500,
                'INVITE_CODE_GENERATION_FAILED'
              );
            }
            continue;
          }
          throw error;
        }
      }
      if (!game) {
        throw createError(
          'Failed to generate unique invite code',
          500,
          'INVITE_CODE_GENERATION_FAILED'
        );
      }

      httpLogger.info(req, 'Game created', {
        gameId: game.id,
        creatorId: userId,
        hasAI: hasAIOpponents,
        aiCount: gameData.aiOpponents?.count ?? 0,
        status: initialStatus,
      });

      const wsServer = context.getWebSocketServer();
      if (wsServer) {
        try {
          if (!game.allowSpectators || initialStatus === 'active') {
            wsServer.notifyLobbyPlayers([userId]);
          }
          if (initialStatus === 'waiting' && game.allowSpectators) {
            wsServer.broadcastLobbyEvent(
              'lobby:game_created',
              game as unknown as Parameters<
                typeof wsServer.broadcastLobbyEvent<'lobby:game_created'>
              >[1]
            );
          }
        } catch (wsError: unknown) {
          logger.warn('Failed to publish lobby notification after game creation', {
            gameId: game.id,
            creatorId: userId,
            error: wsError instanceof Error ? wsError.message : String(wsError),
          });
        }
      }

      res.status(201).json({
        success: true,
        data: { game },
        message: full ? 'Game created and started with AI opponents' : 'Game created successfully',
      });
    })
  );
}
