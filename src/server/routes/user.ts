import { closeGamesWithoutPeople, leaveWaitingGames } from '../services/openGames';
import { filteredLeaderboard } from '../services/filteredLeaderboard';
import { readGameSnapshot, replayMetadata } from '../services/replayMetadata';
import { Router, Response } from 'express';
import { Prisma, GameStatus as PrismaGameStatus } from '@prisma/client';
import {
  getDatabaseClient,
  TransactionClient,
  withQueryTimeoutStrict,
} from '../database/connection';
import { ApiError, ErrorCodes } from '../errors';
import { AuthenticatedRequest, getAuthUserId } from '../middleware/auth';
import { createError, asyncHandler } from '../middleware/errorHandler';
import {
  dataExportRateLimiter,
  userRatingRateLimiter,
  userSearchRateLimiter,
} from '../middleware/rateLimiter';
import { httpLogger } from '../utils/logger';
import { p2002Target } from '../utils/prismaErrors';
import { usernameIgnoringCase } from '../utils/usernames';
import {
  deletedAccountData,
  getDisplayUsername,
  rememberDeletedUser,
  withDisplayNames,
} from '../utils/deletedUsers';
import {
  UpdateProfileSchema,
  GameListingQuerySchema,
  GameListingQueryInput,
  UserSearchQuerySchema,
  UserSearchQueryInput,
  LeaderboardQuerySchema,
  LeaderboardQueryInput,
  DatabaseIdSchema,
  normalizeEmail,
  isReservedUsername,
  USERNAME_NOT_AVAILABLE,
} from '../../shared/validation/schemas';
import { getValidatedQuery, validateBody, validateQuery } from '../middleware/validateRequest';
import { RatingService } from '../services/RatingService';
import { config } from '../config';
import { routeParam } from '../utils/routeParam';
import type { WebSocketServer } from '../websocket/server';
import { toGameReply } from './game/gameReply';
import { announceWaitingLeave } from './game/announceWaitingLeave';
import { refreshSeatsBestEffort } from './game/seatRefresh';

export {
  DELETED_USER_DISPLAY_NAME,
  DELETED_USER_PREFIX,
  getDisplayUsername,
  isDeletedUserUsername,
} from '../utils/deletedUsers';

// Module-level reference to the WebSocket server for session termination
let wsServer: WebSocketServer | null = null;

/**
 * Set the WebSocket server reference for this route module.
 * Called during route setup to enable WebSocket session termination.
 */
export function setWebSocketServer(server: WebSocketServer | null): void {
  wsServer = server;
}

const router = Router();

/** Stored outcomes that always have a winner, so a null winnerId means an AI won. */
const OUTCOMES_WITH_A_WINNER: ReadonlySet<string> = new Set([
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'timeout',
  'resignation',
]);

/**
 * @openapi
 * /users/profile:
 *   get:
 *     summary: Get current user profile
 *     description: Returns the authenticated user's profile information including stats.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     responses:
 *       200:
 *         description: User profile retrieved successfully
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
 *                     user:
 *                       $ref: '#/components/schemas/User'
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/profile',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const userResult = await withQueryTimeoutStrict(
      prisma.user.findUnique({
        where: { id: userId },
        select: {
          id: true,
          email: true,
          username: true,
          role: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
          createdAt: true,
          lastLoginAt: true,
          emailVerified: true,
          isActive: true,
        },
      })
    );

    if (!userResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const user = userResult.data;
    if (!user) {
      throw createError('User not found', 404, 'USER_NOT_FOUND');
    }

    res.json({
      success: true,
      data: { user },
    });
  })
);

/**
 * @openapi
 * /users/profile:
 *   put:
 *     summary: Update user profile
 *     description: |
 *       Updates the authenticated user's profile information.
 *       Only provided fields will be updated. All fields are optional.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             $ref: '#/components/schemas/UpdateProfileRequest'
 *     responses:
 *       200:
 *         description: Profile updated successfully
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
 *                     user:
 *                       $ref: '#/components/schemas/User'
 *                 message:
 *                   type: string
 *                   example: Profile updated successfully
 *       400:
 *         description: Invalid profile data
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: VALIDATION_INVALID_PROFILE_DATA
 *                 message: Invalid profile data
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       409:
 *         description: Username or email already taken
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             examples:
 *               usernameExists:
 *                 summary: Username taken
 *                 value:
 *                   success: false
 *                   error:
 *                     code: RESOURCE_USERNAME_EXISTS
 *                     message: Username already taken
 *               emailExists:
 *                 summary: Email taken
 *                 value:
 *                   success: false
 *                   error:
 *                     code: RESOURCE_EMAIL_EXISTS
 *                     message: Email already registered
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.put(
  '/profile',
  validateBody(UpdateProfileSchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const { username } = req.body;
    const email = typeof req.body.email === 'string' ? normalizeEmail(req.body.email) : undefined;

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const currentResult = await withQueryTimeoutStrict(
      prisma.user.findUnique({ where: { id: userId }, select: { email: true, username: true } })
    );
    if (!currentResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }
    const emailChanged = Boolean(email) && currentResult.data?.email !== email;
    const usernameChanged = Boolean(username) && currentResult.data?.username !== username;

    // A name the account already has stays allowed, whatever the rules for new ones
    if (usernameChanged) {
      if (isReservedUsername(username)) {
        throw createError(USERNAME_NOT_AVAILABLE, 400, ErrorCodes.VALIDATION_INVALID_REQUEST);
      }

      // Check if username is already taken (exclude soft-deleted users)
      const usernameCheckResult = await withQueryTimeoutStrict(
        prisma.user.findFirst({
          where: {
            username: usernameIgnoringCase(username),
            NOT: { id: userId },
            deletedAt: null,
          },
        })
      );

      if (!usernameCheckResult.success) {
        throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      if (usernameCheckResult.data) {
        throw createError('Username already taken', 409, 'USERNAME_EXISTS');
      }
    }

    // Check if email is already taken (if provided, exclude soft-deleted users)
    if (email) {
      const emailCheckResult = await withQueryTimeoutStrict(
        prisma.user.findFirst({
          where: {
            email,
            NOT: { id: userId },
            deletedAt: null,
          },
        })
      );

      if (!emailCheckResult.success) {
        throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      if (emailCheckResult.data) {
        throw createError('Email already registered', 409, 'EMAIL_EXISTS');
      }
    }

    let updateResult;
    try {
      updateResult = await withQueryTimeoutStrict(
        prisma.user.update({
          where: { id: userId },
          data: {
            ...(usernameChanged && { username }),
            ...(email && { email }),
            // Links sent to the old address must not confirm the new one. The
            // sent date is cleared too: nothing was sent to the new address, so
            // the account must not be removed for staying unconfirmed.
            ...(emailChanged && {
              emailVerified: false,
              verificationToken: null,
              verificationTokenExpires: null,
              verificationEmailSentAt: null,
              passwordResetToken: null,
              passwordResetExpires: null,
            }),
            updatedAt: new Date(),
          },
          select: {
            id: true,
            email: true,
            username: true,
            role: true,
            rating: true,
            gamesPlayed: true,
            gamesWon: true,
            createdAt: true,
            lastLoginAt: true,
            emailVerified: true,
            isActive: true,
          },
        })
      );
    } catch (err: unknown) {
      // Prisma P2002 = unique constraint violation: another request took the
      // username/email between the pre-checks above and this update.
      if (
        err &&
        typeof err === 'object' &&
        'code' in err &&
        (err as { code: unknown }).code === 'P2002'
      ) {
        const target = p2002Target((err as { meta?: unknown }).meta);
        const isEmail = target.some((t) => t.includes('email'));
        const isUsername = target.some((t) => t.includes('username'));
        if (isEmail && !isUsername) {
          throw createError('Email already registered', 409, 'EMAIL_EXISTS');
        }
        if (isUsername && !isEmail) {
          throw createError('Username already taken', 409, 'USERNAME_EXISTS');
        }
        // Target absent or ambiguous: fall back on the field being changed.
        if (email && !username) {
          throw createError('Email already registered', 409, 'EMAIL_EXISTS');
        }
        throw createError('Username already taken', 409, 'USERNAME_EXISTS');
      }
      throw err;
    }

    if (!updateResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const updatedUser = updateResult.data;

    httpLogger.info(req, 'User profile updated', { userId });

    res.json({
      success: true,
      data: { user: updatedUser },
      message: 'Profile updated successfully',
    });
  })
);

/**
 * @openapi
 * /users/stats:
 *   get:
 *     summary: Get user statistics
 *     description: |
 *       Returns detailed statistics for the authenticated user including
 *       rating, win/loss record, recent games, and rating history.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     responses:
 *       200:
 *         description: Statistics retrieved successfully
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
 *                     stats:
 *                       $ref: '#/components/schemas/UserStats'
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/stats',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const userResult = await withQueryTimeoutStrict(
      prisma.user.findUnique({
        where: { id: userId },
        select: {
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
        },
      })
    );

    if (!userResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const user = userResult.data;
    if (!user) {
      throw createError('User not found', 404, 'USER_NOT_FOUND');
    }

    // Get recent games
    const recentGamesResult = await withQueryTimeoutStrict(
      prisma.game.findMany({
        where: {
          OR: [
            { player1Id: userId },
            { player2Id: userId },
            { player3Id: userId },
            { player4Id: userId },
          ],
          status: { in: [PrismaGameStatus.completed, PrismaGameStatus.finished] },
        },
        orderBy: { endedAt: 'desc' },
        take: 10,
        select: {
          id: true,
          boardType: true,
          status: true,
          winnerId: true,
          endedAt: true,
          player1Id: true,
          player2Id: true,
          player3Id: true,
          player4Id: true,
        },
      })
    );

    if (!recentGamesResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const recentGames = recentGamesResult.data;

    // Calculate win rate (clamped to [0, 100] and non-negative losses)
    const winRate =
      user.gamesPlayed > 0
        ? Math.min(100, Math.max(0, (user.gamesWon / user.gamesPlayed) * 100))
        : 0;
    const gamesLost = Math.max(0, user.gamesPlayed - user.gamesWon);

    // Get rating history from database (last 30 entries); non-critical on failure
    let ratingHistory: Array<{
      date: Date;
      rating: number;
      change: number;
      gameId: string | null;
    }> = [];
    try {
      const { history: ratingHistoryData } = await RatingService.getRatingHistory(userId, 30, 0);
      ratingHistory = ratingHistoryData.map((entry) => ({
        date: entry.timestamp,
        rating: entry.newRating,
        change: entry.change,
        gameId: entry.gameId,
      }));
    } catch (historyError) {
      httpLogger.warn(req, 'Rating history unavailable for user stats', {
        userId,
        error: historyError instanceof Error ? historyError.message : String(historyError),
      });
    }

    // If no history yet, include current rating as starting point
    if (ratingHistory.length === 0) {
      ratingHistory.push({ date: new Date(), rating: user.rating, change: 0, gameId: null });
    }

    const stats = {
      rating: user.rating,
      gamesPlayed: user.gamesPlayed,
      gamesWon: user.gamesWon,
      gamesLost,
      winRate: Math.round(winRate * 100) / 100,
      recentGames,
      ratingHistory,
    };

    res.json({
      success: true,
      data: { stats },
    });
  })
);

/**
 * @openapi
 * /users/games:
 *   get:
 *     summary: Get user's game history
 *     description: |
 *       Returns a paginated list of games the authenticated user has participated in.
 *       Can be filtered by game status.
 *     tags: [Users]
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
 *         description: Offset for pagination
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
  '/games',
  validateQuery(GameListingQuerySchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const { status, limit, offset } = getValidatedQuery<GameListingQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const whereClause: Prisma.GameWhereInput = {
      OR: [
        { player1Id: userId },
        { player2Id: userId },
        { player3Id: userId },
        { player4Id: userId },
      ],
    };

    if (status === PrismaGameStatus.completed) {
      whereClause.status = { in: [PrismaGameStatus.completed, PrismaGameStatus.finished] };
    } else if (status) {
      whereClause.status = status;
    }

    const gamesResult = await withQueryTimeoutStrict(
      prisma.game.findMany({
        where: whereClause,
        include: {
          player1: { select: { id: true, username: true, rating: true } },
          player2: { select: { id: true, username: true, rating: true } },
          player3: { select: { id: true, username: true, rating: true } },
          player4: { select: { id: true, username: true, rating: true } },
        },
        orderBy: { createdAt: 'desc' },
        take: limit,
        skip: offset,
      })
    );

    if (!gamesResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const games = gamesResult.data.map(toGameReply);

    const totalResult = await withQueryTimeoutStrict(prisma.game.count({ where: whereClause }));

    if (!totalResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const total = totalResult.data;

    res.json({
      success: true,
      data: {
        games,
        pagination: {
          total,
          limit,
          offset,
          hasMore: offset + limit < total,
        },
      },
    });
  })
);

/**
 * @openapi
 * /users/search:
 *   get:
 *     summary: Search users
 *     description: |
 *       Searches for users by username. Only returns active users.
 *       Results are sorted by rating (descending).
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: q
 *         required: true
 *         schema:
 *           type: string
 *           minLength: 1
 *           maxLength: 50
 *         description: Search query (matches username)
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 20
 *           default: 10
 *         description: Maximum results to return
 *     responses:
 *       200:
 *         description: Search results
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
 *                     users:
 *                       type: array
 *                       items:
 *                         $ref: '#/components/schemas/UserPublic'
 *       400:
 *         description: Search query required or invalid
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             examples:
 *               queryRequired:
 *                 summary: Query required
 *                 value:
 *                   success: false
 *                   error:
 *                     code: VALIDATION_SEARCH_QUERY_REQUIRED
 *                     message: Search query required
 *               invalidParams:
 *                 summary: Invalid parameters
 *                 value:
 *                   success: false
 *                   error:
 *                     code: VALIDATION_INVALID_QUERY_PARAMS
 *                     message: Invalid query parameters
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/search',
  userSearchRateLimiter,
  validateQuery(UserSearchQuerySchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const { q, limit } = getValidatedQuery<UserSearchQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const searchResult = await withQueryTimeoutStrict(
      prisma.user.findMany({
        where: {
          username: {
            contains: q,
            mode: 'insensitive',
          },
          isActive: true,
        },
        select: {
          id: true,
          username: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
        },
        take: limit,
        orderBy: { rating: 'desc' },
      })
    );

    if (!searchResult.success) {
      throw createError('Search query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    res.json({
      success: true,
      data: { users: searchResult.data },
    });
  })
);

/**
 * Format a player object for display, handling deleted users.
 * @param player Player data from database query
 * @returns Player object with display-friendly username
 */
export function formatPlayerForDisplay(player: null | undefined): null;
export function formatPlayerForDisplay<T extends { username: string }>(
  player: T
): T & { displayName: string };
export function formatPlayerForDisplay<T extends { username: string } | null | undefined>(
  player: T
): (T & { displayName: string }) | null {
  if (!player) {
    return null;
  }
  return {
    ...player,
    displayName: getDisplayUsername(player.username),
  };
}

/**
 * @openapi
 * /users/leaderboard:
 *   get:
 *     summary: Get leaderboard
 *     description: |
 *       Returns a paginated leaderboard of active users sorted by rating.
 *       Only includes users who have played at least one game.
 *       Supports filtering by board type and time period.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: limit
 *         schema:
 *           type: integer
 *           minimum: 1
 *           maximum: 100
 *           default: 50
 *         description: Number of results per page
 *       - in: query
 *         name: offset
 *         schema:
 *           type: integer
 *           minimum: 0
 *           default: 0
 *         description: Offset for pagination
 *       - in: query
 *         name: boardType
 *         schema:
 *           type: string
 *           enum: [all, square8, square19, hex8, hexagonal]
 *           default: all
 *         description: Filter by board type (only show players who have played on this board)
 *       - in: query
 *         name: timePeriod
 *         schema:
 *           type: string
 *           enum: [all, week, month, year]
 *           default: all
 *         description: Filter by time period (only show stats from games within this period)
 *     responses:
 *       200:
 *         description: Leaderboard retrieved successfully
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
 *                     users:
 *                       type: array
 *                       items:
 *                         $ref: '#/components/schemas/LeaderboardEntry'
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
  '/leaderboard',
  validateQuery(LeaderboardQuerySchema),
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const { limit, offset, boardType, timePeriod } = getValidatedQuery<LeaderboardQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    // Build time filter based on timePeriod
    let dateFilter: Date | undefined;
    if (timePeriod && timePeriod !== 'all') {
      const now = new Date();
      switch (timePeriod) {
        case 'week':
          dateFilter = new Date(now.getTime() - 7 * 24 * 60 * 60 * 1000);
          break;
        case 'month':
          dateFilter = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);
          break;
        case 'year':
          dateFilter = new Date(now.getTime() - 365 * 24 * 60 * 60 * 1000);
          break;
      }
    }

    // If filtering by boardType or timePeriod, we need to query via games
    const hasFilters = (boardType && boardType !== 'all') || dateFilter;

    if (hasFilters) {
      const result = await withQueryTimeoutStrict(
        filteredLeaderboard(prisma, { boardType, limit, offset }, dateFilter)
      );
      if (!result.success) {
        throw createError('Leaderboard query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }
      const { users: usersWithRank, total } = result.data;

      res.json({
        success: true,
        data: {
          users: usersWithRank,
          filters: {
            boardType: boardType || 'all',
            timePeriod: timePeriod || 'all',
          },
          pagination: {
            total,
            limit,
            offset,
            hasMore: offset + limit < total,
          },
        },
      });
    } else {
      // No filters - use the simpler query
      const usersResult = await withQueryTimeoutStrict(
        prisma.user.findMany({
          where: {
            isActive: true,
            gamesPlayed: { gt: 0 },
          },
          select: {
            id: true,
            username: true,
            rating: true,
            gamesPlayed: true,
            gamesWon: true,
          },
          orderBy: { rating: 'desc' },
          take: limit,
          skip: offset,
        })
      );

      if (!usersResult.success) {
        throw createError('Leaderboard query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      const users = usersResult.data;

      const totalResult = await withQueryTimeoutStrict(
        prisma.user.count({
          where: {
            isActive: true,
            gamesPlayed: { gt: 0 },
          },
        })
      );

      if (!totalResult.success) {
        throw createError('Leaderboard query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      const total = totalResult.data;

      // Add rank to each user
      const usersWithRank = users.map((user, index) => ({
        ...user,
        rank: offset + index + 1,
        winRate:
          user.gamesPlayed > 0 ? Math.round((user.gamesWon / user.gamesPlayed) * 10000) / 100 : 0,
      }));

      res.json({
        success: true,
        data: {
          users: usersWithRank,
          filters: {
            boardType: 'all',
            timePeriod: 'all',
          },
          pagination: {
            total,
            limit,
            offset,
            hasMore: offset + limit < total,
          },
        },
      });
    }
  })
);

/**
 * @openapi
 * /users/{userId}/rating:
 *   get:
 *     summary: Get user rating and rank
 *     description: |
 *       Returns the rating information for a specific user, including their
 *       current rating, rank on the leaderboard, and whether the rating is
 *       provisional (fewer than 20 games played).
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: userId
 *         required: true
 *         schema:
 *           type: string
 *         description: The user's ID
 *     responses:
 *       200:
 *         description: Rating information retrieved successfully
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
 *                     userId:
 *                       type: string
 *                       example: "clxyz123"
 *                     username:
 *                       type: string
 *                       example: "player1"
 *                     rating:
 *                       type: integer
 *                       example: 1350
 *                     rank:
 *                       type: integer
 *                       example: 42
 *                     gamesPlayed:
 *                       type: integer
 *                       example: 25
 *                     gamesWon:
 *                       type: integer
 *                       example: 15
 *                     winRate:
 *                       type: number
 *                       example: 60.0
 *                     isProvisional:
 *                       type: boolean
 *                       example: false
 *                       description: True if player has fewer than 20 games
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/:userId/rating',
  userRatingRateLimiter,
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = routeParam(req, 'userId');

    // Validate userId format to prevent enumeration with invalid IDs
    const userIdResult = DatabaseIdSchema.safeParse(userId);
    if (!userIdResult.success) {
      throw createError('Invalid user ID format', 400, 'INVALID_USER_ID');
    }

    try {
      const ratingResult = await withQueryTimeoutStrict(RatingService.getPlayerRating(userId));

      if (!ratingResult.success) {
        throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }

      const ratingInfo = ratingResult.data;
      if (!ratingInfo) {
        throw createError('User not found', 404, 'USER_NOT_FOUND');
      }

      // Calculate win rate
      const winRate =
        ratingInfo.gamesPlayed > 0
          ? Math.round((ratingInfo.gamesWon / ratingInfo.gamesPlayed) * 10000) / 100
          : 0;

      res.json({
        success: true,
        data: {
          userId: ratingInfo.userId,
          username: ratingInfo.username,
          rating: ratingInfo.rating,
          rank: ratingInfo.rank,
          gamesPlayed: ratingInfo.gamesPlayed,
          gamesWon: ratingInfo.gamesWon,
          winRate,
          isProvisional: ratingInfo.isProvisional,
        },
      });
    } catch (error) {
      // Deliberate ApiErrors (404, 504 timeout) pass through; only unexpected errors become 503.
      if (error instanceof ApiError) {
        throw error;
      }
      throw createError('Database not available', 503, 'DATABASE_UNAVAILABLE');
    }
  })
);

/**
 * @openapi
 * /users/{userId}/public-profile:
 *   get:
 *     summary: Get public profile for a user
 *     description: |
 *       Returns public profile information for a user, including stats,
 *       recent public games, and rating history. No private data is exposed.
 *       If the recent games query times out or fails, recentGamesAvailable is false
 *       and recentGames is empty. Otherwise recentGamesAvailable is true.
 *       A game whose outcome cannot be determined has outcomeAvailable set to false.
 *       A game abandoned without a winner has resultReason set to abandonment.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: path
 *         name: userId
 *         required: true
 *         schema:
 *           type: string
 *     responses:
 *       200:
 *         description: Public profile data
 *       404:
 *         description: User not found
 */
router.get(
  '/:userId/public-profile',
  userRatingRateLimiter,
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = routeParam(req, 'userId');

    const userIdResult = DatabaseIdSchema.safeParse(userId);
    if (!userIdResult.success) {
      throw createError('Invalid user ID format', 400, 'INVALID_USER_ID');
    }

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const userResult = await withQueryTimeoutStrict(
      prisma.user.findUnique({
        where: { id: userId, isActive: true },
        select: {
          id: true,
          username: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
          createdAt: true,
        },
      })
    );

    if (!userResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const user = userResult.data;
    if (!user) {
      throw createError('User not found', 404, 'USER_NOT_FOUND');
    }

    // Recent completed games (public info only)
    const recentGamesResult = await withQueryTimeoutStrict(
      prisma.game.findMany({
        where: {
          OR: [
            { player1Id: userId },
            { player2Id: userId },
            { player3Id: userId },
            { player4Id: userId },
          ],
          status: { in: [PrismaGameStatus.completed, PrismaGameStatus.finished] },
          allowSpectators: true,
        },
        orderBy: { endedAt: 'desc' },
        take: 10,
        select: {
          id: true,
          boardType: true,
          winnerId: true,
          // Only the winner and the way a game ended leave this handler.
          gameState: true,
          finalState: true,
          outcome: true,
          endedAt: true,
          maxPlayers: true,
          player1: { select: { id: true, username: true } },
          player2: { select: { id: true, username: true } },
          player3: { select: { id: true, username: true } },
          player4: { select: { id: true, username: true } },
        },
      })
    ).catch(() => {
      httpLogger.warn(req, 'Public recent games unavailable');
      return { success: false } as const;
    });
    if (recentGamesResult.success) {
      recentGamesResult.data = recentGamesResult.data.map(withDisplayNames);
    }

    // Rating history (last 30 entries)
    let ratingHistory: Array<{ date: Date; rating: number; change: number }> = [];
    try {
      const { history } = await RatingService.getRatingHistory(userId, 30, 0);
      ratingHistory = history.map((entry) => ({
        date: entry.timestamp,
        rating: entry.newRating,
        change: entry.change,
      }));
    } catch {
      // Rating history unavailable - not critical
    }

    if (ratingHistory.length === 0) {
      ratingHistory.push({ date: user.createdAt, rating: user.rating, change: 0 });
    }

    const winRate =
      user.gamesPlayed > 0 ? Math.round((user.gamesWon / user.gamesPlayed) * 10000) / 100 : 0;

    res.json({
      success: true,
      data: {
        user: {
          id: user.id,
          username: user.username,
          rating: user.rating,
          gamesPlayed: user.gamesPlayed,
          gamesWon: user.gamesWon,
          winRate,
          isProvisional: user.gamesPlayed < 20,
          memberSince: user.createdAt,
        },
        recentGamesAvailable: recentGamesResult.success,
        recentGames: recentGamesResult.success
          ? recentGamesResult.data.map(({ gameState, finalState, outcome, ...publicFields }) => {
              // An unreadable snapshot cannot erase the rest of a public profile.
              // The winning account, if recorded, is independent of the final seat.
              try {
                const metadata = replayMetadata({
                  gameState,
                  finalState,
                  outcome,
                  status: 'completed',
                  maxPlayers: publicFields.maxPlayers,
                });
                if ('result' in metadata) {
                  const { winner, reason } = metadata.result;
                  if (winner != null) return { ...publicFields, winnerSeat: winner };
                  if (reason === 'draw' || reason === 'game_completed') return publicFields;
                  // Nobody won, but it was not a draw either.
                  if (reason === 'abandonment' && !publicFields.winnerId)
                    return { ...publicFields, resultReason: reason };
                }
              } catch {
                httpLogger.warn(req, 'Public game result unavailable', { gameId: publicFields.id });
              }
              return publicFields.winnerId
                ? publicFields
                : { ...publicFields, outcomeAvailable: false };
            })
          : [],
        ratingHistory,
      },
    });
  })
);

/**
 * @openapi
 * /users/me:
 *   delete:
 *     summary: Delete current user account
 *     description: |
 *       Soft-deletes the authenticated user's account. This action:
 *       - Deactivates the account (isActive = false)
 *       - Sets deletedAt timestamp
 *       - Invalidates all tokens (tokenVersion incremented)
 *       - Clears sensitive tokens (verification, reset)
 *       - Anonymizes email and username to prevent PII exposure
 *       - Revokes all refresh tokens
 *       - Terminates active WebSocket connections
 *       - Gives up the seats in games that are still waiting for players
 *       - Closes unfinished games that no other person plays in
 *
 *       **Game History Preservation:**
 *       Game records are preserved with the user's player slot intact (player1Id, etc.)
 *       but the User record is anonymized. Game history and public profiles show the
 *       player as "Deleted Player", not by the anonymized username ("DeletedPlayer_xxx").
 *
 *       This approach ensures:
 *       - Opponents can still see their complete game history
 *       - Game statistics remain accurate
 *       - Move history is preserved (moves contain no PII)
 *       - No personally identifiable information is exposed
 *
 *       The account cannot be recovered after deletion.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     responses:
 *       200:
 *         description: Account deleted successfully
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
 *                   example: Account deleted successfully
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.delete(
  '/me',
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    await prisma.$transaction(async (tx: TransactionClient) => {
      const user = await tx.user.findUnique({
        where: { id: userId },
      });

      if (!user) {
        throw createError('User not found', 404, 'USER_NOT_FOUND');
      }

      if (user.deletedAt) {
        // Already soft-deleted; idempotent behaviour
        return;
      }

      // Soft-delete and anonymize the user record.
      // Game history is preserved: Game.player1Id/player2Id/etc. still reference this user,
      // but queries that JOIN to User will receive the anonymized username.
      // This ensures opponents can still see their game history while protecting
      // the deleted user's PII. The Move table retains playerId references but
      // moves contain no PII (just game positions and actions).
      await tx.user.update({
        where: { id: userId },
        data: { ...deletedAccountData(userId), deletedAt: new Date() },
      });

      // Best-effort cleanup of any persisted refresh tokens for this user.
      await tx.refreshToken.deleteMany({ where: { userId } });
    });

    // Before the sockets close, because that sends the player's name to the opponents.
    rememberDeletedUser(userId);

    // Terminate any active WebSocket connections for the deleted user.
    // This is done outside the transaction to ensure the DB changes are committed
    // before we disconnect the user's sessions. The tokenVersion increment within
    // the transaction ensures that even if this call fails, the user cannot
    // establish new connections.
    if (wsServer) {
      try {
        const terminatedCount = wsServer.terminateUserSessions(userId, 'Account deleted');
        httpLogger.info(req, 'WebSocket sessions terminated for deleted user', {
          event: 'user_delete_ws_termination',
          userId,
          terminatedCount,
        });
      } catch (wsError) {
        httpLogger.warn(req, 'Failed to terminate WebSocket sessions for deleted user', {
          event: 'user_delete_ws_termination_failed',
          userId,
          error: wsError instanceof Error ? wsError.message : String(wsError),
        });
      }
    }

    // The account is gone already, so a failure here must not look like a failed
    // deletion. The clean-up that removes the rest of the account tries again.
    try {
      for (const { game, remaining } of await leaveWaitingGames(prisma, userId)) {
        void announceWaitingLeave(wsServer, game, userId, remaining);
      }
      for (const { id, allowSpectators } of await closeGamesWithoutPeople(prisma, userId)) {
        // Not awaited: a computer player's turn can hold the game for a while.
        void refreshSeatsBestEffort(
          async () => wsServer?.refreshSeatsAfterLeave(id, userId, true),
          'Could not end the live session of a closed game',
          id,
          userId
        );
        if (allowSpectators) {
          wsServer?.broadcastLobbyEvent('lobby:game_cancelled', { gameId: id });
        }
      }
    } catch (error) {
      httpLogger.error(req, 'Failed to leave or close the games of a deleted account', {
        userId,
        error: error instanceof Error ? error.message : String(error),
      });
    }

    res.clearCookie('refreshToken', {
      httpOnly: true,
      secure: config.isProduction,
      sameSite: config.isProduction ? 'strict' : 'lax',
      path: '/api/auth',
    });

    httpLogger.info(req, 'User account deleted (soft-delete)', {
      event: 'user_delete',
      userId,
    });

    res.status(200).json({
      success: true,
      message: 'Account deleted successfully',
    });
  })
);

/**
 * @openapi
 * /users/me/export:
 *   get:
 *     summary: Export all user data (GDPR Data Portability)
 *     description: |
 *       Returns all user data in JSON format for GDPR data portability compliance.
 *       The response includes:
 *       - Profile information (excluding password and internal tokens)
 *       - Complete game history with move details
 *       - Statistics (rating, win/loss record)
 *       - Any stored preferences
 *
 *       The response is formatted as a downloadable JSON file.
 *
 *       **Rate Limiting:** This endpoint is rate-limited to prevent abuse.
 *       Users may request their data export once per hour.
 *     tags: [Users]
 *     security:
 *       - bearerAuth: []
 *     responses:
 *       200:
 *         description: User data exported successfully
 *         headers:
 *           Content-Disposition:
 *             schema:
 *               type: string
 *             description: Attachment header for file download
 *             example: 'attachment; filename="ringrift-data-export-user123.json"'
 *         content:
 *           application/json:
 *             schema:
 *               type: object
 *               properties:
 *                 exportedAt:
 *                   type: string
 *                   format: date-time
 *                   example: "2024-01-15T10:30:00Z"
 *                 exportFormat:
 *                   type: string
 *                   example: "1.0"
 *                 profile:
 *                   type: object
 *                   properties:
 *                     id:
 *                       type: string
 *                       example: "user-123"
 *                     username:
 *                       type: string
 *                       example: "PlayerOne"
 *                     email:
 *                       type: string
 *                       format: email
 *                       example: "player@example.com"
 *                     createdAt:
 *                       type: string
 *                       format: date-time
 *                     emailVerified:
 *                       type: boolean
 *                     role:
 *                       type: string
 *                       enum: [USER, ADMIN, MODERATOR]
 *                 statistics:
 *                   type: object
 *                   properties:
 *                     rating:
 *                       type: integer
 *                       example: 1250
 *                     gamesPlayed:
 *                       type: integer
 *                       example: 50
 *                     wins:
 *                       type: integer
 *                       example: 28
 *                     losses:
 *                       type: integer
 *                       example: 22
 *                     winRate:
 *                       type: number
 *                       example: 56.0
 *                 games:
 *                   type: array
 *                   items:
 *                     type: object
 *                     properties:
 *                       id:
 *                         type: string
 *                       createdAt:
 *                         type: string
 *                         format: date-time
 *                       completedAt:
 *                         type: string
 *                         format: date-time
 *                         nullable: true
 *                       status:
 *                         type: string
 *                       result:
 *                         type: string
 *                         enum: [win, loss, draw, in_progress, abandoned]
 *                       boardType:
 *                         type: string
 *                       opponent:
 *                         type: string
 *                         nullable: true
 *                       moves:
 *                         type: array
 *                         items:
 *                           type: object
 *                           properties:
 *                             moveNumber:
 *                               type: integer
 *                             moveType:
 *                               type: string
 *                             timestamp:
 *                               type: string
 *                               format: date-time
 *                             isUserMove:
 *                               type: boolean
 *                 preferences:
 *                   type: object
 *                   description: User preferences (if any stored)
 *       401:
 *         $ref: '#/components/responses/Unauthorized'
 *       404:
 *         $ref: '#/components/responses/NotFound'
 *       429:
 *         description: Rate limit exceeded - try again later
 *         content:
 *           application/json:
 *             schema:
 *               $ref: '#/components/schemas/Error'
 *             example:
 *               success: false
 *               error:
 *                 code: RATE_LIMIT_EXCEEDED
 *                 message: Data export rate limit exceeded. Please try again in 1 hour.
 *       503:
 *         $ref: '#/components/responses/ServiceUnavailable'
 */
router.get(
  '/me/export',
  dataExportRateLimiter,
  asyncHandler(async (req: AuthenticatedRequest, res: Response) => {
    const userId = getAuthUserId(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    // Limit games exported to prevent excessive load
    const MAX_EXPORT_GAMES = 1000;
    const MAX_MOVES_PER_GAME = 500;

    // Fetch user profile data (excluding sensitive fields)
    const userResult = await withQueryTimeoutStrict(
      prisma.user.findUnique({
        where: { id: userId },
        select: {
          id: true,
          email: true,
          username: true,
          role: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
          createdAt: true,
          lastLoginAt: true,
          emailVerified: true,
          isActive: true,
          updatedAt: true,
          // Note: We intentionally exclude:
          // - passwordHash (security)
          // - tokenVersion (internal)
          // - verificationToken, passwordResetToken (security)
          // - deletedAt (internal)
        },
      })
    );

    if (!userResult.success) {
      throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const user = userResult.data;
    if (!user) {
      throw createError('User not found', 404, 'USER_NOT_FOUND');
    }

    // Fetch games where user participated (limited to prevent excessive load)
    const gamesResult = await withQueryTimeoutStrict(
      prisma.game.findMany({
        where: {
          OR: [
            { player1Id: userId },
            { player2Id: userId },
            { player3Id: userId },
            { player4Id: userId },
          ],
        },
        select: {
          id: true,
          createdAt: true,
          startedAt: true,
          endedAt: true,
          status: true,
          outcome: true,
          winnerId: true,
          boardType: true,
          maxPlayers: true,
          isRated: true,
          player1Id: true,
          player2Id: true,
          player3Id: true,
          player4Id: true,
          player1: { select: { id: true, username: true } },
          player2: { select: { id: true, username: true } },
          player3: { select: { id: true, username: true } },
          player4: { select: { id: true, username: true } },
          moves: {
            select: {
              moveNumber: true,
              moveType: true,
              timestamp: true,
              playerId: true,
              position: true,
            },
            orderBy: { moveNumber: 'asc' },
            take: MAX_MOVES_PER_GAME,
          },
        },
        orderBy: { createdAt: 'desc' },
        take: MAX_EXPORT_GAMES,
      })
    );

    if (!gamesResult.success) {
      throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const games = gamesResult.data;
    const wasGamesTruncated = games.length >= MAX_EXPORT_GAMES;

    // A tiebreak win can be filed under draw and an AI has no winnerId.
    // Older games may record the winning seat only in the final position.
    const isUnclearResult = (game: (typeof games)[number]) =>
      (game.status === 'completed' || game.status === 'finished') &&
      game.winnerId == null &&
      !(game.outcome != null && OUTCOMES_WITH_A_WINNER.has(game.outcome));
    const unclearIds = games.filter(isUnclearResult).map((game) => game.id);
    const savedOutcomes = new Map<string, 'loss' | 'abandoned'>();
    const exportSnapshot = (raw: unknown, gameId: string) => {
      try {
        return readGameSnapshot(raw);
      } catch {
        // A malformed copy should not hide a result in the other one.
        httpLogger.warn(req, 'Exported game snapshot unavailable', { gameId });
        return {};
      }
    };
    // Bound the number of large saved positions loaded at once.
    const batchSize = 20;
    for (let start = 0; start < unclearIds.length; start += batchSize) {
      const savedResult = await withQueryTimeoutStrict(
        prisma.game.findMany({
          where: { id: { in: unclearIds.slice(start, start + batchSize) } },
          select: {
            id: true,
            status: true,
            outcome: true,
            maxPlayers: true,
            gameState: true,
            finalState: true,
          },
        })
      );
      if (!savedResult.success) {
        throw createError('Export query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
      }
      for (const { id, gameState, finalState, ...saved } of savedResult.data) {
        try {
          const metadata = replayMetadata({
            ...saved,
            gameState: exportSnapshot(gameState, id),
            finalState: exportSnapshot(finalState, id),
          });
          if ('result' in metadata) {
            if (metadata.result.winner != null) savedOutcomes.set(id, 'loss');
            else if (metadata.result.reason === 'abandonment') savedOutcomes.set(id, 'abandoned');
          }
        } catch {
          httpLogger.warn(req, 'Exported game result unavailable', { gameId: id });
        }
      }
    }

    // Transform games to user-friendly format
    const formattedGames = games.map((game) => {
      // Determine user's result in this game
      let result: 'win' | 'loss' | 'draw' | 'in_progress' | 'abandoned' = 'in_progress';
      if (game.status === 'completed' || game.status === 'finished') {
        if (game.winnerId === userId) {
          result = 'win';
        } else if (!isUnclearResult(game)) {
          result = 'loss';
        } else {
          result = savedOutcomes.get(game.id) ?? 'draw';
        }
      } else if (game.status === 'abandoned' || game.status === 'cancelled') {
        result = 'abandoned';
      }

      // Find opponent(s) - get usernames of other players
      const playerSlots = [
        { id: game.player1Id, user: game.player1 },
        { id: game.player2Id, user: game.player2 },
        { id: game.player3Id, user: game.player3 },
        { id: game.player4Id, user: game.player4 },
      ];

      const opponents = playerSlots
        .filter((slot) => slot.id && slot.id !== userId)
        .map((slot) => getDisplayUsername(slot.user?.username));

      // Format moves with user context
      const formattedMoves = game.moves.map((move) => ({
        moveNumber: move.moveNumber,
        moveType: move.moveType,
        timestamp: move.timestamp,
        isUserMove: move.playerId === userId,
      }));

      return {
        id: game.id,
        createdAt: game.createdAt,
        startedAt: game.startedAt,
        completedAt: game.endedAt,
        status: game.status,
        result,
        boardType: game.boardType,
        isRated: game.isRated,
        opponent: opponents.length === 1 ? opponents[0] : opponents.length > 0 ? opponents : null,
        moves: formattedMoves,
      };
    });

    // Calculate statistics (clamped to valid bounds)
    const losses = Math.max(0, user.gamesPlayed - user.gamesWon);
    const winRate =
      user.gamesPlayed > 0
        ? Math.min(100, Math.max(0, Math.round((user.gamesWon / user.gamesPlayed) * 10000) / 100))
        : 0;

    // Build export data structure
    const exportData = {
      exportedAt: new Date().toISOString(),
      exportFormat: '1.0',
      profile: {
        id: user.id,
        username: user.username,
        email: user.email,
        createdAt: user.createdAt,
        emailVerified: user.emailVerified,
        role: user.role,
        isActive: user.isActive,
        lastLoginAt: user.lastLoginAt,
        updatedAt: user.updatedAt,
      },
      statistics: {
        rating: user.rating,
        gamesPlayed: user.gamesPlayed,
        wins: user.gamesWon,
        losses,
        winRate,
      },
      games: formattedGames,
      preferences: {}, // Placeholder for future preferences storage
      exportLimits: {
        maxGames: MAX_EXPORT_GAMES,
        maxMovesPerGame: MAX_MOVES_PER_GAME,
        wasGamesTruncated,
        gamesExported: formattedGames.length,
        totalGamesPlayed: user.gamesPlayed,
      },
    };

    // Set headers for file download (sanitize userId to prevent header injection)
    const safeFilenameId = userId.replace(/[^a-zA-Z0-9_-]/g, '_') || 'user';
    res.setHeader('Content-Type', 'application/json');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="ringrift-data-export-${safeFilenameId}.json"`
    );

    httpLogger.info(req, 'User data exported', {
      userId,
      gamesCount: formattedGames.length,
    });

    res.json(exportData);
  })
);

export default router;
