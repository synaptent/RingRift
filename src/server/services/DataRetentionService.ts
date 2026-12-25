import { Prisma, PrismaClient } from '@prisma/client';
import { deletedAccountData, rememberDeletedUser, REPLACED_EMAIL } from '../utils/deletedUsers';
import { logger } from '../utils/logger';
import { closeGamesWithoutPeople, leaveWaitingGames } from './openGames';
import { withoutPlayerName } from './replayMetadata';

// ============================================================================
// Types
// ============================================================================

/**
 * Configuration for data retention periods.
 * All periods are configurable to comply with GDPR and organizational policies.
 */
export interface RetentionConfig {
  /** Soft-deleted users: days until hard delete (GDPR: typically 30 days), or null when disabled */
  deletedUserRetentionDays: number | null;
  /** Inactive users: days until marking inactive (typically 1 year), or null when disabled */
  inactiveUserThresholdDays: number | null;
  /** Unverified accounts: days until soft deletion (typically 7 days), or null when disabled */
  unverifiedAccountRetentionDays: number | null;
  /** Game data: months to retain (typically 24 months / 2 years), or null when disabled */
  gameDataRetentionMonths: number | null;
  /** Session data: hours to retain (typically 24 hours), or null when disabled */
  sessionDataRetentionHours: number | null;
  /** Refresh tokens: days to retain expired/revoked tokens (typically 7 days), or null when disabled */
  expiredTokenRetentionDays: number | null;
}

/**
 * Report of retention task execution results.
 */
export interface RetentionReport {
  /** Number of users permanently deleted (hard delete) */
  hardDeletedUsers: number;
  /** Number of expired/revoked refresh tokens deleted */
  deletedTokens: number;
  /** Number of unverified accounts soft-deleted */
  deletedUnverified: number;
  /** Timestamp when the retention tasks were run */
  executedAt: Date;
  /** Duration of execution in milliseconds */
  durationMs: number;
}

// ============================================================================
// Default Configuration
// ============================================================================

/**
 * Default retention periods aligned with GDPR requirements and best practices.
 * These can be overridden via constructor or environment variables.
 *
 * Reference: docs/security/DATA_LIFECYCLE_AND_PRIVACY.md Section 3
 */
export const DEFAULT_RETENTION: RetentionConfig = {
  deletedUserRetentionDays: 30, // GDPR: typically 30 days for recovery/compliance
  inactiveUserThresholdDays: 365, // 1 year of inactivity
  unverifiedAccountRetentionDays: 7, // 1 week to verify email
  gameDataRetentionMonths: 24, // 2 years for game history
  sessionDataRetentionHours: 24, // 1 day for session data
  expiredTokenRetentionDays: 7, // 1 week for expired token cleanup
};

// ============================================================================
// Service
// ============================================================================

/**
 * Service for managing data retention policies and cleanup tasks.
 *
 * Implements S-05.E.4 from the Data Lifecycle and Privacy requirements.
 * Responsible for:
 * - Hard deleting users past the soft-delete retention period
 * - Cleaning up expired and revoked refresh tokens
 * - Soft-deleting unverified accounts past threshold
 *
 * @example
 * ```typescript
 * const retentionService = new DataRetentionService(prisma);
 * const report = await retentionService.runRetentionTasks();
 * console.log(`Cleaned up ${report.hardDeletedUsers} users`);
 * ```
 *
 * @example Integration with server startup (implemented in src/server/index.ts)
 * ```typescript
 * // Scheduling is implemented via setTimeout in scheduleDataRetentionTask()
 * // Runs daily at 3 AM UTC for GDPR compliance
 * ```
 */
function validateRetentionConfig(config: RetentionConfig): void {
  const entries: Array<[keyof RetentionConfig, number | null]> = [
    ['deletedUserRetentionDays', config.deletedUserRetentionDays],
    ['inactiveUserThresholdDays', config.inactiveUserThresholdDays],
    ['unverifiedAccountRetentionDays', config.unverifiedAccountRetentionDays],
    ['gameDataRetentionMonths', config.gameDataRetentionMonths],
    ['sessionDataRetentionHours', config.sessionDataRetentionHours],
    ['expiredTokenRetentionDays', config.expiredTokenRetentionDays],
  ];

  for (const [key, value] of entries) {
    if (value === null) {
      continue;
    }
    if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0) {
      throw new RangeError(`Invalid retention period for ${key}: expected positive integer`);
    }
  }
}

function computeCutoffDate(retentionDays: number): Date | null {
  const cutoffDate = new Date();
  cutoffDate.setDate(cutoffDate.getDate() - retentionDays);
  if (Number.isNaN(cutoffDate.getTime())) {
    return null;
  }
  return cutoffDate;
}

/**
 * Parse a DATA_RETENTION_* environment variable.
 * - Missing or empty/blank returns `undefined` (use default).
 * - Any non-empty value that is not a positive safe integer logs an error with the
 *   variable name and returns `null` to disable only that cleanup task.
 */
function parsePositiveIntEnv(envName: string, raw: string | undefined): number | null | undefined {
  if (raw === undefined) {
    return undefined;
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    return undefined;
  }
  if (!/^\d+$/.test(trimmed)) {
    logger.error('Invalid data retention environment variable; disabling corresponding cleanup', {
      envName,
      raw,
    });
    return null;
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed) || parsed <= 0) {
    logger.error(
      'Out-of-range data retention environment variable; disabling corresponding cleanup',
      {
        envName,
        raw,
      }
    );
    return null;
  }
  return parsed;
}

/**
 * What stays of an account that must keep its record, besides the id, the dates and
 * the placeholder names from `deletedAccountData`. No password matches the empty hash,
 * which also shows that the record is done.
 */
const EMPTY_ACCOUNT = {
  passwordHash: '',
  role: 'USER',
  rating: 1200,
  gamesPlayed: 0,
  gamesWon: 0,
  emailVerified: false,
  lastLoginAt: null,
  verificationToken: null,
  verificationTokenExpires: null,
  verificationEmailSentAt: null,
  passwordResetToken: null,
  passwordResetExpires: null,
} satisfies Prisma.UserUpdateManyMutationInput;

/**
 * Stands in for the empty hash while a game still has the person's name, so that the
 * next run looks at the account again. No password matches it.
 */
const WAITING_HASH = '!';

export class DataRetentionService {
  private prisma: PrismaClient;
  private config: RetentionConfig;

  constructor(prisma: PrismaClient, config?: Partial<RetentionConfig>) {
    this.prisma = prisma;
    const merged: RetentionConfig = { ...DEFAULT_RETENTION, ...config };
    validateRetentionConfig(merged);
    this.config = merged;

    logger.debug('DataRetentionService initialized', {
      config: this.config,
    });
  }

  // ==========================================================================
  // Public API
  // ==========================================================================

  /**
   * Run all retention cleanup tasks.
   *
   * This method should be called periodically (e.g., daily via cron job)
   * to enforce data retention policies.
   *
   * @returns Report of all cleanup operations performed
   */
  async runRetentionTasks(): Promise<RetentionReport> {
    const startTime = Date.now();
    logger.info('Starting data retention cleanup tasks');

    try {
      const [hardDeletedUsers, deletedTokens, deletedUnverified] = await Promise.all([
        this.hardDeleteExpiredUsers(),
        this.cleanupExpiredTokens(),
        this.cleanupUnverifiedAccounts(),
        this.freeNamesOfDeletedAccounts(),
      ]);

      const durationMs = Date.now() - startTime;

      const report: RetentionReport = {
        hardDeletedUsers,
        deletedTokens,
        deletedUnverified,
        executedAt: new Date(),
        durationMs,
      };

      logger.info('Data retention cleanup tasks completed', {
        report,
      });

      return report;
    } catch (error) {
      const durationMs = Date.now() - startTime;
      logger.error('Data retention cleanup tasks failed', {
        error: error instanceof Error ? error.message : String(error),
        durationMs,
      });
      throw error;
    }
  }

  /**
   * Remove for good what is left of accounts that were deleted longer ago than
   * the retention period (default: 30 days).
   *
   * The moves of a finished game belong to its other players too, and each one
   * points to the account that made it. So an account with moves keeps an empty,
   * anonymous record. Any other account is removed completely.
   *
   * In finished games the person's name becomes "Deleted Player". Games that nobody
   * else plays in are closed first, and seats in waiting games given up. The server
   * would write the old name back into a game that is still under way. So an account in
   * such a game keeps its empty record, and every run looks at it again until the game
   * has ended. The same goes for a finished game that cannot be read.
   *
   * Accounts are handled one at a time, so one that fails does not stop the
   * others. The next run tries it again.
   *
   * @returns Number of accounts removed completely
   */
  async hardDeleteExpiredUsers(): Promise<number> {
    if (this.config.deletedUserRetentionDays === null) {
      logger.error(
        'Skipping expired user hard deletion: disabled due to invalid DATA_RETENTION_DELETED_USERS_DAYS',
        { envName: 'DATA_RETENTION_DELETED_USERS_DAYS' }
      );
      return 0;
    }
    const cutoffDate = computeCutoffDate(this.config.deletedUserRetentionDays);
    if (!cutoffDate) {
      logger.error(
        'Skipping expired user hard deletion: retention period exceeds valid Date range',
        {
          envName: 'DATA_RETENTION_DELETED_USERS_DAYS',
          retentionDays: this.config.deletedUserRetentionDays,
        }
      );
      return 0;
    }

    logger.debug('Hard deleting expired users', {
      cutoffDate: cutoffDate.toISOString(),
      retentionDays: this.config.deletedUserRetentionDays,
    });

    const expired = { deletedAt: { not: null, lt: cutoffDate } };
    const accounts = await this.prisma.user.findMany({
      where: { ...expired, NOT: { passwordHash: EMPTY_ACCOUNT.passwordHash } },
      select: { id: true },
    });
    let removed = 0;
    let kept = 0;
    let waiting = 0;
    for (const { id } of accounts) {
      try {
        const outcome = await this.eraseAccount(id, expired);
        if (outcome === 'removed') removed++;
        if (outcome === 'kept') kept++;
        if (outcome === 'waiting') waiting++;
      } catch (error) {
        logger.error('Could not remove a deleted account', {
          userId: id,
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }

    if (removed + kept + waiting > 0) {
      logger.info(`Hard deleted ${removed} expired user accounts`, {
        count: removed,
        keptForTheirMoves: kept,
        keptForTheirNameInGames: waiting,
        cutoffDate: cutoffDate.toISOString(),
      });
    }

    return removed;
  }

  /** Everything or nothing: a failure leaves the account and its games as they were. */
  private eraseAccount(
    id: string,
    expired: Prisma.UserWhereInput
  ): Promise<'removed' | 'kept' | 'waiting' | 'skipped'> {
    const work = async (tx: Prisma.TransactionClient) => {
      // This repeats the conditions and locks the record until the end.
      const { count } = await tx.user.updateMany({
        where: { ...expired, id },
        data: EMPTY_ACCOUNT,
      });
      if (count === 0) return 'skipped';

      // Normally done when the account was deleted, but that can have failed.
      await leaveWaitingGames(tx, id);
      await closeGamesWithoutPeople(tx, id);

      // Look for games under way first. One that ends just now is then seen here, or
      // among the finished ones, or both.
      const underWay = await tx.game.findFirst({
        where: {
          OR: [{ player1Id: id }, { player2Id: id }, { player3Id: id }, { player4Id: id }],
          status: { in: ['active', 'paused'] },
        },
        select: { id: true },
      });
      // Before the account goes, because that empties the seats that lead to the games.
      const allReplaced = await this.replaceNameInFinishedGames(tx, id);

      await tx.chatMessage.deleteMany({ where: { userId: id } });
      await tx.rematchRequest.deleteMany({ where: { requesterId: id } });
      await tx.ratingHistory.deleteMany({ where: { userId: id } });
      await tx.matchmakingQueue.deleteMany({ where: { userId: id } });
      await tx.matchmakingMetrics.deleteMany({ where: { userId: id } });
      await tx.refreshToken.deleteMany({ where: { userId: id } });

      if (underWay || !allReplaced) {
        await tx.user.updateMany({ where: { id }, data: { passwordHash: WAITING_HASH } });
        return 'waiting';
      }
      if (await tx.move.findFirst({ where: { playerId: id }, select: { id: true } })) return 'kept';
      await tx.user.delete({ where: { id } });
      return 'removed';
    };
    // Someone who played thousands of games needs longer than the default 5 seconds.
    return this.prisma.$transaction(work, { timeout: 5 * 60 * 1000 });
  }

  /**
   * The player is found by account id. A name can belong to someone else by now, and a
   * swap changes seats. The id stays in the saved game, which needs it to be opened.
   * False if a game could not be read. That must not hold up the rest of the clean-up.
   */
  private async replaceNameInFinishedGames(
    tx: Prisma.TransactionClient,
    userId: string
  ): Promise<boolean> {
    let allReplaced = true;
    const replace = (saved: unknown, gameId: string) => {
      try {
        return withoutPlayerName(saved, userId);
      } catch {
        // Not the error itself: it can quote the saved game.
        logger.error('Could not read a finished game to replace a name', { gameId });
        allReplaced = false;
        return undefined;
      }
    };
    // The lock is for another account in the same game that is removed at the same time:
    // without it, the later of the two would write the other's name back. This kind of
    // lock lets the other players still add a chat message or a rematch request.
    const games = await tx.$queryRaw<{ id: string }[]>`
      SELECT id FROM games
      WHERE ("player1Id" = ${userId} OR "player2Id" = ${userId}
          OR "player3Id" = ${userId} OR "player4Id" = ${userId})
        AND status NOT IN ('waiting', 'active', 'paused')
      ORDER BY id
      FOR NO KEY UPDATE`;
    for (const { id } of games) {
      const saved = await tx.game.findUniqueOrThrow({
        where: { id },
        select: { gameState: true, finalState: true, updatedAt: true },
      });
      const gameState = replace(saved.gameState, id);
      const finalState = replace(saved.finalState, id);
      if (gameState === undefined && finalState === undefined) continue;
      await tx.game.update({
        where: { id },
        data: {
          ...(gameState !== undefined && { gameState }),
          ...(finalState !== undefined && { finalState }),
          updatedAt: saved.updatedAt,
        },
      });
    }
    return allReplaced;
  }

  /**
   * Clean up expired and revoked refresh tokens.
   *
   * Removes tokens that are:
   * - Expired beyond the retention period
   * - Revoked beyond the retention period
   *
   * This keeps the refresh_tokens table size manageable and limits
   * the blast radius of historical session identifiers.
   *
   * @returns Number of tokens deleted
   */
  async cleanupExpiredTokens(): Promise<number> {
    if (this.config.expiredTokenRetentionDays === null) {
      logger.error(
        'Skipping expired token cleanup: disabled due to invalid DATA_RETENTION_EXPIRED_TOKEN_DAYS',
        { envName: 'DATA_RETENTION_EXPIRED_TOKEN_DAYS' }
      );
      return 0;
    }
    const cutoffDate = computeCutoffDate(this.config.expiredTokenRetentionDays);
    if (!cutoffDate) {
      logger.error('Skipping expired token cleanup: retention period exceeds valid Date range', {
        envName: 'DATA_RETENTION_EXPIRED_TOKEN_DAYS',
        retentionDays: this.config.expiredTokenRetentionDays,
      });
      return 0;
    }

    logger.debug('Cleaning up expired refresh tokens', {
      cutoffDate: cutoffDate.toISOString(),
      retentionDays: this.config.expiredTokenRetentionDays,
    });

    // Delete tokens that are either:
    // 1. Expired beyond the retention period
    // 2. Revoked beyond the retention period
    const result = await this.prisma.refreshToken.deleteMany({
      where: {
        OR: [
          // Expired tokens past retention
          { expiresAt: { lt: cutoffDate } },
          // Revoked tokens past retention (revokedAt is non-null and old)
          {
            revokedAt: {
              not: null,
              lt: cutoffDate,
            },
          },
        ],
      },
    });

    if (result.count > 0) {
      logger.info(`Deleted ${result.count} expired/revoked refresh tokens`, {
        count: result.count,
        cutoffDate: cutoffDate.toISOString(),
      });
    }

    return result.count;
  }

  /**
   * Soft-delete unverified accounts older than the threshold.
   *
   * Accounts that haven't verified their email within the retention period
   * (default: 7 days) of being sent the confirmation email are marked as
   * deleted, and their email address and username can be used again at once.
   * They will be hard deleted after the soft-delete retention period passes.
   * Accounts that were never sent one (email was not set up, or sending
   * failed) had no way to verify and are kept.
   *
   * This prevents accumulation of abandoned registrations while still
   * allowing legitimate users time to verify.
   *
   * @returns Number of accounts soft-deleted
   */
  async cleanupUnverifiedAccounts(): Promise<number> {
    if (this.config.unverifiedAccountRetentionDays === null) {
      logger.error(
        'Skipping unverified account cleanup: disabled due to invalid DATA_RETENTION_UNVERIFIED_DAYS',
        { envName: 'DATA_RETENTION_UNVERIFIED_DAYS' }
      );
      return 0;
    }
    const cutoffDate = computeCutoffDate(this.config.unverifiedAccountRetentionDays);
    if (!cutoffDate) {
      logger.error(
        'Skipping unverified account cleanup: retention period exceeds valid Date range',
        {
          envName: 'DATA_RETENTION_UNVERIFIED_DAYS',
          retentionDays: this.config.unverifiedAccountRetentionDays,
        }
      );
      return 0;
    }

    logger.debug('Cleaning up unverified accounts', {
      cutoffDate: cutoffDate.toISOString(),
      retentionDays: this.config.unverifiedAccountRetentionDays,
    });

    // Soft-delete unverified accounts that are:
    // - Not yet verified
    // - Sent the confirmation email before the cutoff date (null never matches)
    // - Not already deleted
    const count = await this.releaseAccounts(
      {
        emailVerified: false,
        verificationEmailSentAt: { lt: cutoffDate },
        deletedAt: null,
      },
      { deletedAt: new Date() }
    );

    if (count > 0) {
      logger.info(`Soft-deleted ${count} unverified accounts`, {
        count,
        cutoffDate: cutoffDate.toISOString(),
      });
    }

    return count;
  }

  /**
   * Free the email address and username of accounts that an earlier version of
   * the cleanup marked as deleted without replacing them. `deletedAt` stays, so
   * they are still hard deleted on the same day.
   *
   * @returns Number of accounts changed
   */
  async freeNamesOfDeletedAccounts(): Promise<number> {
    const count = await this.releaseAccounts({
      deletedAt: { not: null },
      NOT: { email: REPLACED_EMAIL },
    });

    if (count > 0) {
      logger.info(`Freed the email address and username of ${count} deleted accounts`, { count });
    }

    return count;
  }

  /**
   * Apply `deletedAccountData` to every matching account, one at a time because
   * the placeholders contain the id. The update repeats the conditions, so an
   * account that is confirmed in the meantime is left alone.
   */
  private async releaseAccounts(
    where: Prisma.UserWhereInput,
    mark: { deletedAt?: Date } = {}
  ): Promise<number> {
    const accounts = await this.prisma.user.findMany({ where, select: { id: true } });
    let count = 0;
    for (const { id } of accounts) {
      const { email, username, ...fields } = deletedAccountData(id);
      const update = (data: Prisma.UserUpdateManyMutationInput) =>
        this.prisma.user.updateMany({ where: { ...where, id }, data: { ...data, ...mark } });
      let changed = 0;
      try {
        changed = (await update({ ...fields, email, username })).count;
      } catch (error) {
        // P2002: another account already uses a placeholder. Mark this one anyway;
        // the next run tries again to free its names.
        if ((error as { code?: unknown } | null)?.code !== 'P2002') throw error;
        logger.error('Could not free the email address and username of an account', {
          userId: id,
        });
        if (mark.deletedAt) changed = (await update(fields)).count;
      }
      if (changed > 0) rememberDeletedUser(id);
      count += changed;
    }
    return count;
  }

  // ==========================================================================
  // Configuration Access
  // ==========================================================================

  /**
   * Get the current retention configuration.
   * Returns a copy to prevent external modification.
   *
   * @returns Current retention configuration
   */
  getConfig(): RetentionConfig {
    return { ...this.config };
  }

  /**
   * Update the retention configuration.
   * Only provided fields will be updated; others retain their current values.
   *
   * @param updates - Partial configuration updates
   */
  updateConfig(updates: Partial<RetentionConfig>): void {
    const nextConfig: RetentionConfig = { ...this.config, ...updates };
    validateRetentionConfig(nextConfig);
    this.config = nextConfig;
    logger.info('Retention configuration updated', {
      config: this.config,
    });
  }
}

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create a DataRetentionService with configuration from environment variables.
 *
 * Environment variables:
 * - DATA_RETENTION_DELETED_USERS_DAYS: Days to retain soft-deleted users
 * - DATA_RETENTION_INACTIVE_USERS_DAYS: Days until marking users inactive
 * - DATA_RETENTION_UNVERIFIED_DAYS: Days to retain unverified accounts
 * - DATA_RETENTION_GAME_DATA_MONTHS: Months to retain game data
 * - DATA_RETENTION_SESSION_HOURS: Hours to retain session data
 * - DATA_RETENTION_EXPIRED_TOKEN_DAYS: Days to retain expired tokens
 *
 * @param prisma - PrismaClient instance
 * @returns Configured DataRetentionService
 */
export function createDataRetentionService(prisma: PrismaClient): DataRetentionService {
  const config: Partial<RetentionConfig> = {};

  // Parse environment variables with defaults from DEFAULT_RETENTION
  const deletedUsers = parsePositiveIntEnv(
    'DATA_RETENTION_DELETED_USERS_DAYS',
    process.env.DATA_RETENTION_DELETED_USERS_DAYS
  );
  if (deletedUsers !== undefined) {
    config.deletedUserRetentionDays = deletedUsers;
  }

  const inactiveUsers = parsePositiveIntEnv(
    'DATA_RETENTION_INACTIVE_USERS_DAYS',
    process.env.DATA_RETENTION_INACTIVE_USERS_DAYS
  );
  if (inactiveUsers !== undefined) {
    config.inactiveUserThresholdDays = inactiveUsers;
  }

  const unverified = parsePositiveIntEnv(
    'DATA_RETENTION_UNVERIFIED_DAYS',
    process.env.DATA_RETENTION_UNVERIFIED_DAYS
  );
  if (unverified !== undefined) {
    config.unverifiedAccountRetentionDays = unverified;
  }

  const gameData = parsePositiveIntEnv(
    'DATA_RETENTION_GAME_DATA_MONTHS',
    process.env.DATA_RETENTION_GAME_DATA_MONTHS
  );
  if (gameData !== undefined) {
    config.gameDataRetentionMonths = gameData;
  }

  const session = parsePositiveIntEnv(
    'DATA_RETENTION_SESSION_HOURS',
    process.env.DATA_RETENTION_SESSION_HOURS
  );
  if (session !== undefined) {
    config.sessionDataRetentionHours = session;
  }

  const expiredToken = parsePositiveIntEnv(
    'DATA_RETENTION_EXPIRED_TOKEN_DAYS',
    process.env.DATA_RETENTION_EXPIRED_TOKEN_DAYS
  );
  if (expiredToken !== undefined) {
    config.expiredTokenRetentionDays = expiredToken;
  }

  return new DataRetentionService(prisma, config);
}

// ============================================================================
// Admin Endpoint Types (for future implementation)
// ============================================================================

/**
 * Response type for GET /api/admin/retention/status endpoint.
 *
 * @example
 * ```typescript
 * // GET /api/admin/retention/status
 * // Returns current config and last run stats
 * router.get('/admin/retention/status', adminAuth, async (req, res) => {
 *   const status: RetentionStatusResponse = {
 *     config: retentionService.getConfig(),
 *     lastRunAt: lastRetentionRun?.executedAt,
 *     lastReport: lastRetentionRun,
 *   };
 *   res.json(status);
 * });
 * ```
 */
export interface RetentionStatusResponse {
  /** Current retention configuration */
  config: RetentionConfig;
  /** Timestamp of last retention run (if available) */
  lastRunAt?: Date;
  /** Report from last retention run (if available) */
  lastReport?: RetentionReport;
}
