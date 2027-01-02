import { globalLeaderboard, winRatePercent } from '../services/leaderboardPage';
import { filteredLeaderboard } from '../services/filteredLeaderboard';
import { Router, Response } from 'express';
import { getDatabaseClient, withQueryTimeoutStrict } from '../database/connection';
import { ApiError, ErrorCodes } from '../errors';
import { AuthenticatedRequest, getAuthUserId } from '../middleware/auth';
import { createError, asyncHandler } from '../middleware/errorHandler';
import {
  dataExportRateLimiter,
  userRatingRateLimiter,
  userSearchRateLimiter,
} from '../middleware/rateLimiter';
import { httpLogger } from '../utils/logger';
import { getDisplayUsername } from '../utils/deletedUsers';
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
} from '../../shared/validation/schemas';
import { getValidatedQuery, validateBody, validateQuery } from '../middleware/validateRequest';
import { RatingService } from '../services/RatingService';
import { config } from '../config';
import { routeParam } from '../utils/routeParam';
import type { WebSocketServer } from '../websocket/server';
import { toGameReply } from './game/gameReply';
import { playerGamePage } from './game/playerGames';
import { userDataExport } from './user/dataExport';
import { deleteAccount } from './user/deleteAccount';
import { ownStats } from './user/ownStats';
import { publicProfile } from './user/publicProfile';
import { updateProfile } from './user/updateProfile';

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

    const updatedUser = await updateProfile(prisma, userId, { username, email });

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

    const stats = await ownStats(req, prisma, userId);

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
 *       Filter by status, board and seat count. Completed includes older finished games.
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

    const query = getValidatedQuery<GameListingQueryInput>(req);

    const prisma = getDatabaseClient();
    if (!prisma) {
      throw createError('Database not available', 500, 'DATABASE_UNAVAILABLE');
    }

    const gamesResult = await withQueryTimeoutStrict(playerGamePage(prisma, userId, query));

    if (!gamesResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const { games, pagination } = gamesResult.data;
    res.json({ success: true, data: { games: games.map(toGameReply), pagination } });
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

    const result = await withQueryTimeoutStrict(
      hasFilters
        ? filteredLeaderboard(prisma, { boardType, limit, offset }, dateFilter)
        : globalLeaderboard(prisma, limit, offset)
    );
    if (!result.success) {
      throw createError('Leaderboard query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    const { users, total } = result.data;
    res.json({
      success: true,
      data: {
        users,
        filters: { boardType: boardType || 'all', timePeriod: timePeriod || 'all' },
        pagination: { total, limit, offset, hasMore: offset + limit < total },
      },
    });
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

      res.json({
        success: true,
        data: {
          userId: ratingInfo.userId,
          username: ratingInfo.username,
          rating: ratingInfo.rating,
          rank: ratingInfo.rank,
          gamesPlayed: ratingInfo.gamesPlayed,
          gamesWon: ratingInfo.gamesWon,
          winRate: winRatePercent(ratingInfo),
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

    res.json({ success: true, data: await publicProfile(req, prisma, userId) });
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

    await deleteAccount(req, prisma, wsServer, userId);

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

    const exportData = await userDataExport(req, prisma, userId);

    // Set headers for file download (sanitize userId to prevent header injection)
    const safeFilenameId = userId.replace(/[^a-zA-Z0-9_-]/g, '_') || 'user';
    res.setHeader('Content-Type', 'application/json');
    res.setHeader(
      'Content-Disposition',
      `attachment; filename="ringrift-data-export-${safeFilenameId}.json"`
    );

    httpLogger.info(req, 'User data exported', {
      userId,
      gamesCount: exportData.games.length,
    });

    res.json(exportData);
  })
);

export default router;
