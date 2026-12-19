import { logger } from '../../utils/logger';

/**
 * Live-session work after a committed seat change is best effort: the database
 * row is the truth. Try twice, then log once and give back `undefined`.
 */
export async function refreshSeatsBestEffort<T>(
  refresh: () => Promise<T>,
  failureMessage: string,
  gameId: string,
  userId: string
): Promise<T | undefined> {
  let lastError: unknown;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      return await refresh();
    } catch (error: unknown) {
      lastError = error;
    }
  }
  logger.error(failureMessage, {
    gameId,
    userId,
    error: lastError instanceof Error ? lastError.message : String(lastError),
  });
  return undefined;
}
