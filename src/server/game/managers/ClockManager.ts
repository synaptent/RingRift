/**
 * ClockManager - Player Timer Management
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * Manages per-player move timers for enforcing time controls in games.
 * Extracted from GameEngine to improve separation of concerns.
 *
 * Features:
 * - Start/stop individual player timers
 * - Automatic timeout callback when time expires
 * - Clean disposal of all timers
 * - Test environment awareness (no-op in Jest)
 *
 * @module ClockManager
 */

import { isJestRuntime } from '../../../shared/utils/envFlags';
import { logger } from '../../utils/logger';

type TimerHandle = ReturnType<typeof setTimeout>;
// Node.js setTimeout overflows delays > 2^31 - 1 ms to 1 ms.
const MAX_TIMEOUT_MS = 2_147_483_647;

export interface ClockManagerConfig {
  /** Called when a player's time expires */
  onTimeout: (playerNumber: number) => void | Promise<void>;
  /** Host lock shared by moves, resignations and terminal writes. */
  withLock?: (run: () => Promise<void>) => Promise<void>;
  /** If true, timers are disabled (for test environments) */
  disableTimers?: boolean;
}

export interface PlayerTimeInfo {
  playerNumber: number;
  timeRemaining: number;
  isAI: boolean;
}

/**
 * Manages move timers for enforcing time controls.
 *
 * In Jest test environments, timers are no-oped to prevent keeping the
 * Node event loop alive after tests complete.
 */
export class ClockManager {
  private timers: Map<number, TimerHandle> = new Map();
  private turnStartTimes: Map<number, number> = new Map(); // Track when each player's turn started
  private config: ClockManagerConfig;
  private isDisabled: boolean;

  constructor(clockConfig: ClockManagerConfig) {
    this.config = clockConfig;
    // Disable timers only inside Jest workers. Browser E2E servers also run
    // with NODE_ENV=test, but must exercise production-like clock expiry.
    this.isDisabled = clockConfig.disableTimers ?? isJestRuntime();
  }

  /**
   * Start a timer for the specified player.
   *
   * @param player - Player info including time remaining
   */
  startTimer(player: PlayerTimeInfo): void {
    // Don't start timers in test/disabled mode
    if (this.isDisabled) {
      return;
    }

    // Clear any existing timer for this player
    this.stopTimer(player.playerNumber);

    // AI seats are not on the clock: their think time is bounded by the AI
    // service, and running the clock let strong (slow) levels forfeit on
    // time in sandbox games (600 s, no increment). `isAI` was previously
    // ignored.
    if (player.isAI) {
      return;
    }

    // Unlimited (+Infinity) or invalid (NaN) clocks must not arm a timeout that
    // Node's setTimeout coerces to 1 ms and causes an instant forfeit.
    if (Number.isNaN(player.timeRemaining) || player.timeRemaining === Number.POSITIVE_INFINITY) {
      return;
    }

    const seat = player.playerNumber;
    const schedule = (delay: number) => {
      const clampedDelay = Math.max(0, delay);
      if (clampedDelay > MAX_TIMEOUT_MS) {
        const chunkTimer = setTimeout(() => {
          if (this.timers.get(seat) !== chunkTimer) return;
          schedule(clampedDelay - MAX_TIMEOUT_MS);
        }, MAX_TIMEOUT_MS);
        this.timers.set(seat, chunkTimer);
        return;
      }

      const timer = setTimeout(() => {
        const expire = async () => {
          // Waiting for the game lock can outlive the turn, the session,
          // or even a second clock belonging to the same seat.
          if (this.timers.get(seat) !== timer) return;
          this.stopTimer(seat);
          await this.config.onTimeout(seat);
        };
        const execute = this.config.withLock ?? ((run: () => Promise<void>) => run());
        const handleFailure = (error: unknown) => {
          logger.error('Clock expiration failed', {
            playerNumber: seat,
            error: error instanceof Error ? error.message : String(error),
          });
          // A failure to acquire the lock leaves the old timer current.
          // A failed save after expiration must be handled by session recovery.
          if (this.timers.get(seat) === timer) schedule(1000);
        };
        try {
          void Promise.resolve(execute(expire)).catch(handleFailure);
        } catch (error) {
          handleFailure(error);
        }
      }, clampedDelay);
      this.timers.set(seat, timer);
    };
    schedule(player.timeRemaining);
    this.turnStartTimes.set(player.playerNumber, Date.now());
  }

  /**
   * Stop the timer for the specified player.
   *
   * @param playerNumber - The player whose timer to stop
   */
  stopTimer(playerNumber: number): void {
    const timer = this.timers.get(playerNumber);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(playerNumber);
    }
    this.turnStartTimes.delete(playerNumber);
  }

  /** Read only. Projecting a clock must not move its authoritative start. */
  elapsedMs(playerNumber: number): number {
    const started = this.turnStartTimes.get(playerNumber);
    return started === undefined ? 0 : Math.max(0, Date.now() - started);
  }

  /**
   * Stop the timer and return the elapsed time in milliseconds.
   * Returns 0 if the timer was not running or in disabled mode.
   *
   * @param playerNumber - The player whose timer to stop
   * @returns Elapsed time in milliseconds
   */
  stopTimerAndGetElapsed(playerNumber: number): number {
    const elapsed = this.elapsedMs(playerNumber);
    this.stopTimer(playerNumber);
    return elapsed;
  }

  /**
   * Stop all active timers.
   * Call this when the game ends.
   */
  stopAllTimers(): void {
    for (const timer of this.timers.values()) {
      clearTimeout(timer);
    }
    this.timers.clear();
    this.turnStartTimes.clear();
  }

  /**
   * Check if a timer is active for the specified player.
   *
   * @param playerNumber - The player to check
   * @returns true if a timer is currently running
   */
  hasActiveTimer(playerNumber: number): boolean {
    return this.timers.has(playerNumber);
  }

  /**
   * Get the number of active timers.
   * Useful for debugging and testing.
   */
  get activeTimerCount(): number {
    return this.timers.size;
  }
}
