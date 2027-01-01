import { readGameSnapshot } from '../services/replayMetadata';
import { Router, Response } from 'express';
import { Prisma, GameStatus as PrismaGameStatus } from '@prisma/client';
import { getDatabaseClient } from '../database/connection';
import { AuthenticatedRequest, getAuthUserId } from '../middleware/auth';
import { createError, asyncHandler } from '../middleware/errorHandler';
import { adaptiveRateLimiter } from '../middleware/rateLimiter';
import { logger } from '../utils/logger';
import { routeParam } from '../utils/routeParam';
import { ErrorCodes } from '../errors';
import {
  GameIdParamSchema,
  GameListingQuerySchema,
  GameListingQueryInput,
  InviteCodeParamSchema,
} from '../../shared/validation/schemas';
import { getValidatedQuery, validateQuery, validateParams } from '../middleware/validateRequest';
import { withDisplayName } from '../utils/deletedUsers';
import { config } from '../config';
import { createDecisionPhaseFixtureGame } from '../game/testFixtures/decisionPhaseFixtures';
import type { WebSocketServer } from '../websocket/server';
import { assertUserCanViewGame } from './game/accessControl';
import type { GameRouteContext } from './game/routeContext';
import { toGameReply } from './game/gameReply';
import { playerGamePage } from './game/playerGames';
import { gameHistory } from './game/gameHistory';
import { joinGame } from './game/joinGame';
import { submitMove } from './game/submitMove';
import { registerCreateGameRoute } from './game/createGameRoute';
import { registerLeaveGameRoute } from './game/leaveGameRoute';
import { registerUserGamesRoute } from './game/userGamesRoute';
const router = Router();

// WebSocket server instance will be injected
let wsServerInstance: WebSocketServer | null = null;

export function setWebSocketServer(wsServer: WebSocketServer | null) {
  wsServerInstance = wsServer;
}

// Apply adaptive rate limiting to game routes.
// For load testing and to avoid double-limiting game creation, use the
// authenticated API limiter instead of the dedicated "game" limiter here.
// Game creation still has its own per-user and per-IP quotas via
// gameCreateUser/gameCreateIp in this module.
router.use(adaptiveRateLimiter('apiAuthenticated', 'api'));

const routeContext: GameRouteContext = {
  getWebSocketServer: () => wsServerInstance,
};

/**
 * @openapi
 * /games/fixtures/decision-phase:
 *   post:
 *     summary: Create decision-phase fixture game (dev/test only)
 *     description: |
 *       Creates a game in a known decision phase for E2E and diagnostics.
 *       Only available in development/test; returns 404 otherwise.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     requestBody:
 *       required: false
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               scenario:
 *                 type: string
 *                 enum: [line_processing, territory_processing, chain_capture_choice, near_victory_elimination, near_victory_territory]
 *               isRated:
 *                 type: boolean
 *               secondPlayerUsername:
 *                 type: string
 *               shortTimeoutMs:
 *                 type: integer
 *               shortWarningBeforeMs:
 *                 type: integer
 *     responses:
 *       201:
 *         description: Fixture game created
 *       400:
 *         description: Invalid fixture payload
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 */
/**
 * Test/dev-only fixture endpoint for creating games that start in a
 * known decision phase (currently line_processing). This is primarily
 * used by Playwright E2E scenarios that need to exercise decision-phase
 * timeout and reconnect behaviour without driving a full game to that
 * state through the UI.
 *
 * The route is deliberately guarded so it is not exposed in production.
 */
router.post(
  '/fixtures/decision-phase',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    if (!config.isTest && !config.isDevelopment) {
      throw createError('Not found', 404, 'NOT_FOUND');
    }

    const body = (req.body || {}) as {
      scenario?:
        | 'line_processing'
        | 'territory_processing'
        | 'chain_capture_choice'
        | 'near_victory_elimination'
        | 'near_victory_territory';
      isRated?: boolean;
      /** Optional second registered player for multiplayer E2E fixtures. */
      secondPlayerUsername?: string;
      /** Optional short timeout for E2E testing (milliseconds) */
      shortTimeoutMs?: number;
      /** Optional short warning time (milliseconds before timeout) */
      shortWarningBeforeMs?: number;
    };

    const scenario = body.scenario ?? 'line_processing';
    const validScenarios = [
      'line_processing',
      'territory_processing',
      'chain_capture_choice',
      'near_victory_elimination',
      'near_victory_territory',
    ];
    if (!validScenarios.includes(scenario)) {
      throw createError('Unsupported decision-phase fixture scenario', 400, 'INVALID_FIXTURE');
    }

    const isRated = body.isRated ?? true;

    // Validate timeout overrides if provided (only allow in test/dev)
    const shortTimeoutMs = body.shortTimeoutMs;
    const shortWarningBeforeMs = body.shortWarningBeforeMs;
    if (
      shortTimeoutMs !== undefined &&
      (typeof shortTimeoutMs !== 'number' ||
        !Number.isFinite(shortTimeoutMs) ||
        shortTimeoutMs < 1000 ||
        shortTimeoutMs > 60000)
    ) {
      throw createError('shortTimeoutMs must be between 1000 and 60000', 400, 'INVALID_TIMEOUT');
    }
    if (
      shortWarningBeforeMs !== undefined &&
      (typeof shortWarningBeforeMs !== 'number' ||
        !Number.isFinite(shortWarningBeforeMs) ||
        shortWarningBeforeMs < 500 ||
        shortWarningBeforeMs > 30000)
    ) {
      throw createError(
        'shortWarningBeforeMs must be between 500 and 30000',
        400,
        'INVALID_TIMEOUT'
      );
    }

    const creatorUserId = getAuthUserId(req);
    let secondPlayerUserId: string | undefined;
    const rawSecondPlayerUsername: unknown = body.secondPlayerUsername;
    if (rawSecondPlayerUsername !== undefined) {
      if (typeof rawSecondPlayerUsername !== 'string') {
        throw createError(
          'secondPlayerUsername must be a string',
          400,
          ErrorCodes.VALIDATION_INVALID_REQUEST
        );
      }
      const secondPlayerUsername = rawSecondPlayerUsername.trim();
      if (!secondPlayerUsername) {
        throw createError(
          'secondPlayerUsername must not be empty',
          400,
          ErrorCodes.VALIDATION_INVALID_REQUEST
        );
      }

      const prisma = getDatabaseClient();
      if (!prisma) {
        throw createError('Database not available', 503, 'DATABASE_UNAVAILABLE');
      }
      const secondPlayer = await prisma.user.findUnique({
        where: { username: secondPlayerUsername },
        select: { id: true },
      });
      if (!secondPlayer || secondPlayer.id === creatorUserId) {
        throw createError(
          'secondPlayerUsername must identify a different registered user',
          400,
          ErrorCodes.VALIDATION_INVALID_REQUEST
        );
      }
      secondPlayerUserId = secondPlayer.id;
    }

    const gameId = await createDecisionPhaseFixtureGame({
      creatorUserId,
      ...(secondPlayerUserId && { secondPlayerUserId }),
      scenario,
      isRated,
      ...(shortTimeoutMs !== undefined && { shortTimeoutMs }),
      ...(shortWarningBeforeMs !== undefined && { shortWarningBeforeMs }),
    });

    res.status(201).json({
      success: true,
      data: {
        gameId,
        scenario,
      },
    });
  })
);

/**
 * @openapi
 * /games:
 *   get:
 *     summary: Get user's games
 *     description: |
 *       Returns a paginated list of games the authenticated user is participating in.
 *       Filter by status, board and seat count. Completed includes older finished games.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: status
 *         schema:
 *           type: string
 *           enum: [waiting, active, completed, abandoned, paused]
 *         description: Filter by game status
 *       - in: query
 *         name: boardType
 *         schema:
 *           type: string
 *           enum: [square8, square19, hex8, hexagonal]
 *         description: Filter by board
 *       - in: query
 *         name: maxPlayers
 *         schema:
 *           type: integer
 *           minimum: 2
 *           maximum: 4
 *         description: Filter by the configured number of seats
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 100
 *           default: 20
 *         description: Number of results per page
 *       - in: query
 *         name: offset
 *         schema:
 *           type: integer
 *           minimum: 0
 *           default: 0
 *         description: Pagination offset
 *     responses:
 *       200:
 *         description: Games retrieved successfully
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
 *                     games:
 *                       type: array
 *                       items:
 *                         $ref: '#/components/schemas/Game'
 *                     pagination:
 *                       $ref: '#/components/schemas/Pagination'
 *       400:
 *         description: Invalid query parameters
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: VALIDATION_INVALID_QUERY_PARAMS
 *                 message: Invalid query parameters
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/',
  validateQuery(GameListingQuerySchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const query = getValidatedQuery<GameListingQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const userId = getAuthUserId(req);

    const { games, pagination } = await playerGamePage(prisma, userId, query);

    // Project a lightweight terminal result reason for completed/abandoned games
    // so profile/recent-games views can distinguish resignation/abandonment/timeout
    // without requiring an additional history/details call.
    const serializedGames = games.map((game) => {
      let resultReason: string | undefined;

      if (
        game.status === PrismaGameStatus.completed ||
        game.status === PrismaGameStatus.abandoned ||
        (game.status as string) === 'finished'
      ) {
        const finalState = game.finalState as Prisma.JsonObject | null | undefined;
        const gameResult = (finalState?.gameResult ?? null) as { reason?: string } | null;
        if (gameResult && typeof gameResult.reason === 'string') {
          resultReason = gameResult.reason;
        }
      }

      return {
        ...toGameReply(game),
        ...(resultReason && { resultReason }),
      };
    });

    res.json({ success: true, data: { games: serializedGames, pagination } });
  })
);

// ====================================================================
// INVITE CODE ENDPOINTS
// These must be registered before the /:gameId catch-all to avoid
// Express matching "invite" as a gameId parameter.
// ====================================================================

/**
 * @openapi
 * /games/invite/{inviteCode}:
 *   get:
 *     summary: Look up a game by invite code
 *     tags: [Games]
 *     parameters:
 *       - in: path
 *         name: inviteCode
 *         required: true
 *         schema:
 *           type: string
 *     responses:
 *       200:
 *         description: Game info for the invite code
 *       404:
 *         description: Invite code not found
 */
router.get(
  '/invite/:inviteCode',
  validateParams(InviteCodeParamSchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const inviteCode = routeParam(req, 'inviteCode');

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const game = await prisma.game.findUnique({
      where: { inviteCode },
      include: {
        player1: { select: { id: true, username: true, rating: true } },
        player2: { select: { id: true, username: true, rating: true } },
        player3: { select: { id: true, username: true, rating: true } },
        player4: { select: { id: true, username: true, rating: true } },
      },
    });

    if (!game) {
      throw createError('Game not found for this invite code', 404, 'GAME_NOT_FOUND');
    }

    const humans = [game.player1Id, game.player2Id, game.player3Id, game.player4Id].filter(
      Boolean
    ).length;
    let aiCount = 0;
    try {
      const rawAi = (
        readGameSnapshot(game.gameState).aiOpponents as { count?: unknown } | undefined
      )?.count;
      if (typeof rawAi === 'number' && Number.isInteger(rawAi) && rawAi > 0) {
        aiCount = rawAi;
      }
    } catch {
      logger.warn('Invite preview snapshot unavailable', { gameId: game.id });
    }
    const playerCount = Math.min(game.maxPlayers, humans + aiCount);

    res.json({
      success: true,
      data: {
        game: {
          id: game.id,
          inviteCode: game.inviteCode,
          allowSpectators: game.allowSpectators,
          boardType: game.boardType,
          maxPlayers: game.maxPlayers,
          status: game.status,
          isRated: game.isRated,
          playerCount,
          players: [game.player1, game.player2, game.player3, game.player4]
            .filter(Boolean)
            .map(withDisplayName),
          createdAt: game.createdAt,
        },
      },
    });
  })
);

/**
 * @openapi
 * /games/invite/{inviteCode}/join:
 *   post:
 *     summary: Join a game via invite code
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: inviteCode
 *         required: true
 *         schema:
 *           type: string
 *     responses:
 *       200:
 *         description: Joined game successfully
 *       400:
 *         description: Cannot join game
 *       404:
 *         description: Invite code not found
 */
router.post(
  '/invite/:inviteCode/join',
  validateParams(InviteCodeParamSchema),
  asyncHandler((req: AuthenticatedRequest, res: Response) =>
    joinGame(req, res, routeContext, { inviteCode: routeParam(req, 'inviteCode') })
  )
);

/**
 * @openapi
 * /games/{gameId}:
 *   get:
 *     summary: Get specific game
 *     description: |
 *       Returns detailed information about a specific game including players and move history.
 *       Only participants and spectators (when enabled) can access this endpoint.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID
 *     responses:
 *       200:
 *         description: Game retrieved successfully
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
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         description: Access denied (not a participant and spectators not allowed)
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_ACCESS_DENIED
 *                 message: Access denied
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/:gameId',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    // Validate gameId parameter using a lightweight, format-tolerant check
    // that accepts both legacy UUIDs and the CUID values generated for the
    // Game model. Any non-empty, reasonably sized string is treated as a
    // candidate ID and then resolved via the database so that:
    //   - 400 is reserved for truly malformed/empty IDs
    //   - 404 is used for well-formed but unknown/expired IDs
    const rawGameId = req.params.gameId;

    if (typeof rawGameId !== 'string' || rawGameId.trim().length < 3 || rawGameId.length > 64) {
      throw createError('Invalid game ID format', 400, 'INVALID_GAME_ID');
    }

    const gameId = rawGameId.trim();
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const game = await prisma.game.findUnique({
      where: { id: gameId },
      include: {
        player1: { select: { id: true, username: true, rating: true } },
        player2: { select: { id: true, username: true, rating: true } },
        player3: { select: { id: true, username: true, rating: true } },
        player4: { select: { id: true, username: true, rating: true } },
        winner: { select: { id: true, username: true, rating: true } },
        moves: {
          orderBy: { moveNumber: 'asc' },
          include: {
            player: { select: { id: true, username: true } },
          },
        },
      },
    });

    if (!game) {
      throw createError('Game not found', 404, 'GAME_NOT_FOUND');
    }

    // Enforce game-level authorization: only participants (or permitted
    // spectators when allowSpectators=true) may inspect game details.
    assertUserCanViewGame(userId, game);

    // The winner carries the same public profile fields as the seated players
    // and nothing else; an unfinished game (or a draw) has no winner.
    const winner = game.winner
      ? withDisplayName({
          id: game.winner.id,
          username: game.winner.username,
          rating: game.winner.rating,
        })
      : null;
    const moves = game.moves.map((move) => ({ ...move, player: withDisplayName(move.player) }));

    res.json({
      success: true,
      data: { game: { ...toGameReply(game), winner, moves } },
    });
  })
);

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
registerCreateGameRoute(router, routeContext);

/**
 * @openapi
 * /games/{gameId}/join:
 *   post:
 *     summary: Join a game
 *     description: |
 *       Joins an existing game that is waiting for players.
 *       The user is assigned to the next available player slot.
 *       When enough players have joined, the game starts automatically.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID to join
 *     responses:
 *       200:
 *         description: Joined game successfully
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
 *                   example: Joined game successfully
 *       400:
 *         description: Cannot join game
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             examples:
 *               invalidId:
 *                 summary: Invalid game ID
 *                 value:
 *                   success: false
 *                   error:
 *                     code: GAME_INVALID_ID
 *                     message: Invalid game ID format
 *               notJoinable:
 *                 summary: Game not accepting players
 *                 value:
 *                   success: false
 *                   error:
 *                     code: GAME_NOT_JOINABLE
 *                     message: Game is not accepting players
 *               alreadyJoined:
 *                 summary: Already in game
 *                 value:
 *                   success: false
 *                   error:
 *                     code: GAME_ALREADY_JOINED
 *                     message: Already joined this game
 *               gameFull:
 *                 summary: Game is full
 *                 value:
 *                   success: false
 *                   error:
 *                     code: GAME_FULL
 *                     message: Game is full
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.post(
  '/:gameId/join',
  validateParams(GameIdParamSchema),
  asyncHandler((req: AuthenticatedRequest, res: Response) =>
    joinGame(req, res, routeContext, { id: routeParam(req, 'gameId') })
  )
);

/**
 * @openapi
 * /games/{gameId}/leave:
 *   post:
 *     summary: Leave or resign from a game
 *     description: |
 *       Leaves a waiting game or resigns from an active game.
 *
 *       If the game is **waiting**:
 *       - User is removed from their player slot
 *       - If no players remain, the game is cancelled
 *
 *       If the game is **active**:
 *       - This counts as a resignation
 *       - The game ends immediately
 *       - Rating changes are applied (if rated)
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID to leave
 *     requestBody:
 *       description: Send the observed status so a delayed action cannot turn into a different action.
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *             properties:
 *               expectedStatus:
 *                 type: string
 *                 enum: [waiting, active]
 *     responses:
 *       409:
 *         description: The game status or roster changed. The requested action was not applied.
 *       200:
 *         description: Left/resigned from game successfully
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                   example: true
 *                 message:
 *                   type: string
 *                   example: Left game successfully
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         description: Not a participant in this game
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_ACCESS_DENIED
 *                 message: Access denied
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
registerLeaveGameRoute(router, routeContext);

/**
 * @openapi
 * /games/{gameId}/moves:
 *   get:
 *     summary: Get game moves
 *     description: |
 *       Returns all moves made in a game, ordered by move number.
 *       Only participants and spectators (when enabled) can access this endpoint.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID
 *     responses:
 *       200:
 *         description: Moves retrieved successfully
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
 *                     moves:
 *                       type: array
 *                       items:
 *                         $ref: '#/components/schemas/Move'
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         $ref: '#/components/responses/Forbidden'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/:gameId/moves',
  validateParams(GameIdParamSchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const gameId = routeParam(req, 'gameId');
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const game = await prisma.game.findUnique({
      where: { id: gameId },
      select: {
        id: true,
        player1Id: true,
        player2Id: true,
        player3Id: true,
        player4Id: true,
        allowSpectators: true,
        status: true,
        finalState: true,
      },
    });

    if (!game) {
      throw createError('Game not found', 404, 'GAME_NOT_FOUND');
    }

    // Reuse the same authorization invariant as the game-details endpoint:
    // a caller must be either a participant or, when enabled, a permitted
    // spectator to inspect the move history.
    assertUserCanViewGame(userId, game);

    const moves = await prisma.move.findMany({
      where: { gameId },
      include: {
        player: { select: { id: true, username: true } },
      },
      orderBy: { moveNumber: 'asc' },
    });

    res.json({
      success: true,
      data: {
        moves: moves.map((move) => ({ ...move, player: withDisplayName(move.player) })),
      },
    });
  })
);

/**
 * INTERNAL: HTTP move harness endpoint for load tests and diagnostics.
 *
 * This route is a thin adapter over the canonical GameSession /
 * RulesBackendFacade pipeline used by WebSocket moves. It is guarded
 * by the ENABLE_HTTP_MOVE_HARNESS feature flag and is not intended
 * as a public client API.
 */
/**
 * @openapi
 * /games/{gameId}/moves:
 *   post:
 *     summary: Internal HTTP move harness (feature-flagged)
 *     description: |
 *       Feature-flagged HTTP move submission used for load tests and diagnostics.
 *       Returns 404 when the move harness is disabled.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             oneOf:
 *               - $ref: '#/components/schemas/Move'
 *               - type: object
 *                 properties:
 *                   move:
 *                     $ref: '#/components/schemas/Move'
 *     responses:
 *       200:
 *         description: Move applied successfully
 *       400:
 *         description: Invalid move
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         $ref: '#/components/responses/Forbidden'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 *       504:
 *         description: Move application timed out
 */
router.post(
  '/:gameId/moves',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    await submitMove(req, res, wsServerInstance);
  })
);

/**
 * @openapi
 * /games/{gameId}/history:
 *   get:
 *     summary: Get move history for a game
 *     description: |
 *       Returns the complete move history for a specific game in a structured format.
 *       Only participants and spectators (when enabled) can access this endpoint.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID
 *     responses:
 *       200:
 *         description: Move history retrieved successfully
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
 *                     gameId:
 *                       type: string
 *                     moves:
 *                       type: array
 *                       items:
 *                         type: object
 *                         properties:
 *                           moveNumber:
 *                             type: integer
 *                           playerId:
 *                             type: string
 *                           moveType:
 *                             type: string
 *                           moveData:
 *                             type: object
 *                           timestamp:
 *                             type: string
 *                             format: date-time
 *                     totalMoves:
 *                       type: integer
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         $ref: '#/components/responses/Forbidden'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/:gameId/history',
  validateParams(GameIdParamSchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const gameId = routeParam(req, 'gameId');
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    res.json({ success: true, data: await gameHistory(prisma, gameId, userId) });
  })
);

/**
 * @openapi
 * /games/user/{userId}:
 *   get:
 *     summary: Get games for a specific user
 *     description: |
 *       Returns a list of games that a specific user has participated in.
 *       Results are paginated and sorted by creation date (newest first).
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: userId
 *         required: true
 *         schema:
 *           type: string
 *         description: User ID
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 100
 *           default: 10
 *         description: Number of results to return
 *       - in: query
 *         name: offset
 *         schema:
 *           type: integer
 *           minimum: 0
 *           default: 0
 *         description: Pagination offset
 *       - in: query
 *         name: status
 *         schema:
 *           type: string
 *           enum: [waiting, active, completed, abandoned, paused]
 *         description: Filter by game status
 *     responses:
 *       200:
 *         description: User games retrieved successfully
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
 *                     games:
 *                       type: array
 *                       items:
 *                         type: object
 *                         properties:
 *                           id:
 *                             type: string
 *                           boardType:
 *                             type: string
 *                           status:
 *                             type: string
 *                           playerCount:
 *                             type: integer
 *                           maxPlayers:
 *                             type: integer
 *                           winnerId:
 *                             type: string
 *                             nullable: true
 *                           createdAt:
 *                             type: string
 *                             format: date-time
 *                           endedAt:
 *                             type: string
 *                             format: date-time
 *                             nullable: true
 *                           moveCount:
 *                             type: integer
 *                     pagination:
 *                       type: object
 *                       properties:
 *                         total:
 *                           type: integer
 *                         limit:
 *                           type: integer
 *                         offset:
 *                           type: integer
 *                         hasMore:
 *                           type: boolean
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
registerUserGamesRoute(router);

/**
 * @openapi
 * /games/{gameId}/diagnostics/session:
 *   get:
 *     summary: Get in-memory session and connection diagnostics for a game
 *     description: |
 *       Returns a compact diagnostics snapshot for a specific game, combining
 *       the GameSession state-machine projections with WebSocket connection
 *       state. Only participants and permitted spectators may access this
 *       endpoint.
 *
 *       Detailed AI diagnostics are admin-only. When present, `aiDiagnostics`
 *       may include the last served AI move telemetry for the in-memory
 *       session, including model identity, latency, and fallback metadata.
 *
 *       The diagnostics are best-effort and reflect only in-memory sessions;
 *       games that are not currently loaded into memory will return
 *       `hasInMemorySession: false`.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: gameId
 *         required: true
 *         schema:
 *           type: string
 *           format: uuid
 *         description: Game ID
 *     responses:
 *       200:
 *         description: Diagnostics snapshot retrieved successfully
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
 *                     sessionStatus:
 *                       type: object
 *                       nullable: true
 *                       description: Derived GameSessionStatus projection (shape is internal and may evolve)
 *                     lastAIRequestState:
 *                       type: object
 *                       nullable: true
 *                       description: Last AIRequestState snapshot for this game
 *                     aiDiagnostics:
 *                       type: object
 *                       nullable: true
 *                       description: Per-game AI/rules degraded-mode diagnostics (admin-only; may include lastMoveTelemetry)
 *                     connections:
 *                       type: object
 *                       additionalProperties:
 *                         $ref: '#/components/schemas/PlayerConnectionState'
 *                     meta:
 *                       type: object
 *                       properties:
 *                         hasInMemorySession:
 *                           type: boolean
 *                           description: Whether an in-memory GameSession was found on this node
 *                         sanitized:
 *                           type: boolean
 *                           description: True when sensitive AI diagnostics were hidden for a non-admin caller
 *       400:
 *         description: Invalid game ID format
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: GAME_INVALID_ID
 *                 message: Invalid game ID format
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       403:
 *         $ref: '#/components/responses/Forbidden'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/:gameId/diagnostics/session',
  validateParams(GameIdParamSchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const gameId = routeParam(req, 'gameId');
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const game = await prisma.game.findUnique({
      where: { id: gameId },
      select: {
        id: true,
        player1Id: true,
        player2Id: true,
        player3Id: true,
        player4Id: true,
        allowSpectators: true,
      },
    });

    if (!game) {
      throw createError('Game not found', 404, 'GAME_NOT_FOUND');
    }

    // Enforce the same participant-or-spectator invariant used by
    // game details and move history endpoints.
    assertUserCanViewGame(userId, game);

    // If the WebSocket server is not wired in this process (for example,
    // in certain tests or CLI tools), return a minimal diagnostics view
    // that reflects only the absence of an in-memory session.
    if (!wsServerInstance || typeof wsServerInstance.getGameDiagnosticsForGame !== 'function') {
      res.json({
        success: true,
        data: {
          sessionStatus: null,
          lastAIRequestState: null,
          aiDiagnostics: null,
          connections: {},
          meta: {
            hasInMemorySession: false,
          },
        },
      });
      return;
    }

    const diagnostics = wsServerInstance.getGameDiagnosticsForGame(gameId);

    // Non-admin users get sanitized diagnostics (hide internal AI state details)
    const isAdmin = req.user?.role === 'ADMIN';

    res.json({
      success: true,
      data: {
        sessionStatus: diagnostics.sessionStatus,
        // Only expose detailed AI state to admins to prevent information leakage
        lastAIRequestState: isAdmin ? diagnostics.lastAIRequestState : null,
        aiDiagnostics: isAdmin ? diagnostics.aiDiagnostics : null,
        connections: isAdmin
          ? diagnostics.connections || {}
          : { count: Object.keys(diagnostics.connections || {}).length },
        meta: {
          hasInMemorySession: diagnostics.hasInMemorySession,
          sanitized: !isAdmin,
        },
      },
    });
  })
);

/**
 * @openapi
 * /games/lobby/available:
 *   get:
 *     summary: Get available games to join
 *     description: |
 *       Returns a list of games that are waiting for players.
 *       Excludes games where the authenticated user is already a participant.
 *     tags: [Games]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: boardType
 *         schema:
 *           type: string
 *           enum: [square8, square19, hex8, hexagonal]
 *         description: Filter by board type
 *       - in: query
 *         name: maxPlayers
 *         schema:
 *           type: integer
 *           minimum: 2
 *           maximum: 4
 *         description: Filter by max players
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 100
 *           default: 20
 *         description: Maximum results to return
 *     responses:
 *       200:
 *         description: Available games retrieved successfully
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
 *                     games:
 *                       type: array
 *                       items:
 *                         $ref: '#/components/schemas/Game'
 *       400:
 *         description: Invalid query parameters
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: VALIDATION_INVALID_QUERY_PARAMS
 *                 message: Invalid query parameters
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/lobby/available',
  validateQuery(GameListingQuerySchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const { boardType, maxPlayers, limit } = getValidatedQuery<GameListingQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const userId = getAuthUserId(req);

    const whereClause: Prisma.GameWhereInput = {
      status: 'waiting',
      allowSpectators: true,
      // Empty seats must still match. SQL NOT (NULL = userId) is unknown.
      AND: [
        { OR: [{ player1Id: null }, { player1Id: { not: userId } }] },
        { OR: [{ player2Id: null }, { player2Id: { not: userId } }] },
        { OR: [{ player3Id: null }, { player3Id: { not: userId } }] },
        { OR: [{ player4Id: null }, { player4Id: { not: userId } }] },
      ],
    };

    if (boardType) {
      whereClause.boardType = boardType;
    }

    if (maxPlayers) {
      whereClause.maxPlayers = maxPlayers;
    }

    const games = await prisma.game.findMany({
      where: whereClause,
      include: {
        player1: { select: { id: true, username: true, rating: true } },
        player2: { select: { id: true, username: true, rating: true } },
        player3: { select: { id: true, username: true, rating: true } },
        player4: { select: { id: true, username: true, rating: true } },
      },
      orderBy: { createdAt: 'desc' },
      take: limit,
    });

    res.json({
      success: true,
      data: { games: games.map(toGameReply) },
    });
  })
);

/**
 * @openapi
 * /games/matchmaking/stats:
 *   get:
 *     summary: Get matchmaking queue statistics
 *     description: |
 *       Returns current matchmaking queue statistics including queue size,
 *       breakdown by board type, and average wait times. Useful for lobby UI.
 *     tags:
 *       - Games
 *     responses:
 *       200:
 *         description: Matchmaking statistics
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 success:
 *                   type: boolean
 *                 data:
 *                   type: object
 *                   properties:
 *                     queueSize:
 *                       type: number
 *                     byBoardType:
 *                       type: object
 *                     avgWaitTimeMs:
 *                       type: number
 */
router.get(
  '/matchmaking/stats',
  asyncHandler(async (_req, res: Response) => {
    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 503, ErrorCodes.SERVER_INTERNAL_ERROR);
    }

    // Get queue statistics from database
    const searching = await prisma.matchmakingQueue.findMany({
      where: { status: 'searching' },
      select: {
        boardType: true,
        joinedAt: true,
      },
    });

    const now = Date.now();
    const byBoardType: Record<string, number> = {};
    let totalWaitTime = 0;

    for (const entry of searching) {
      byBoardType[entry.boardType] = (byBoardType[entry.boardType] || 0) + 1;
      totalWaitTime += Math.max(0, now - entry.joinedAt.getTime());
    }

    // Wait time is measured per player. Match counts are per game,
    // including only confirmed pairings in the window.
    const matchedAt = { gte: new Date(now - 24 * 60 * 60 * 1000) };
    const [recentMatches, pairedGames] = await Promise.all([
      prisma.matchmakingMetrics.aggregate({
        where: { outcome: 'matched', matchedAt },
        _avg: { waitTimeMs: true },
      }),
      prisma.matchmakingQueue.findMany({
        where: { status: 'matched', matchedAt, gameId: { not: null } },
        select: { gameId: true },
        distinct: ['gameId'],
      }),
    ]);

    res.json({
      success: true,
      data: {
        queueSize: searching.length,
        byBoardType,
        avgWaitTimeMs: searching.length > 0 ? Math.round(totalWaitTime / searching.length) : 0,
        recentStats: {
          avgWaitTimeMs: Math.round(recentMatches._avg.waitTimeMs || 0),
          matchCount24h: pairedGames.length,
        },
      },
    });
  })
);

export default router;
export { sandboxHelperRoutes } from './sandboxAi';
export { registerCreateGameRoute } from './game/createGameRoute';
export { registerLeaveGameRoute } from './game/leaveGameRoute';
export { registerUserGamesRoute } from './game/userGamesRoute';
