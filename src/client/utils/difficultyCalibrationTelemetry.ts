import { getClientEnv } from './clientEnv';
import {
  isCalibrationBoard,
  isCalibrationLevel,
  isCalibrationPlayerCount,
  type DifficultyCalibrationEventPayload,
} from '../../shared/telemetry/difficultyCalibrationEvents';
import type { BoardType } from '../../shared/types/game';
import api from '../services/api';

/**
 * Lightweight, privacy-aware client helper for emitting AI difficulty
 * calibration telemetry.
 *
 * - Uses the shared DifficultyCalibrationEventPayload schema for client/server
 *   compatibility.
 * - Sends events via the existing axios API client to
 *   /api/telemetry/difficulty-calibration.
 * - Swallows errors; telemetry must never affect UX flow.
 */

function isTelemetryEnabled(): boolean {
  const env = getClientEnv();
  // Default to enabled; allow explicit opt-out via
  // VITE_DIFFICULTY_CALIBRATION_TELEMETRY_ENABLED=false.
  const raw = env.VITE_DIFFICULTY_CALIBRATION_TELEMETRY_ENABLED;
  const normalized = typeof raw === 'string' ? raw.trim().toLowerCase() : raw;
  if (normalized === 'false' || normalized === '0') return false;
  return true;
}

/**
 * Optionally log a warning in development when telemetry fails.
 */
function logDevWarning(message: string, error: unknown, extra?: Record<string, unknown>): void {
  const env = getClientEnv();
  if (env.MODE !== 'development') return;

  console.warn('[DifficultyCalibrationTelemetry]', message, {
    error: error instanceof Error ? error.message : String(error),
    ...extra,
  });
}

// ──────────────────────────────────────────────────────────────────────────────
// Per-game calibration session helpers
// ──────────────────────────────────────────────────────────────────────────────

/**
 * Lightweight client-side record of a calibration session for a specific game.
 * This is used to bridge between game creation (Lobby) and game completion
 * (BackendGameHost) so that we can emit a started + completed pair of events
 * without requiring the server to persist calibration flags yet.
 */
export interface DifficultyCalibrationSession {
  boardType: BoardType;
  numPlayers: number;
  difficulty: number;
  isCalibrationOptIn: boolean;
}

const SESSION_STORAGE_KEY_PREFIX = 'rr_difficulty_calibration_game:';

function getSessionStorage(): Storage | null {
  if (typeof window === 'undefined') return null;
  try {
    if (!('sessionStorage' in window)) return null;
    return window.sessionStorage;
  } catch {
    // Access to sessionStorage can throw in some sandboxed environments; fail soft.
    return null;
  }
}

/**
 * Persist a calibration session for the given gameId in sessionStorage.
 * This is best-effort and silently no-ops when storage is unavailable.
 */
export function storeDifficultyCalibrationSession(
  gameId: string,
  session: DifficultyCalibrationSession
): void {
  const trimmedGameId = typeof gameId === 'string' ? gameId.trim() : '';
  if (!trimmedGameId) return;
  if (
    !session ||
    !isCalibrationBoard(session.boardType) ||
    !isCalibrationPlayerCount(session.numPlayers) ||
    !isCalibrationLevel(session.difficulty)
  ) {
    return;
  }
  const storage = getSessionStorage();
  if (!storage) return;

  const key = `${SESSION_STORAGE_KEY_PREFIX}${trimmedGameId}`;
  try {
    storage.setItem(
      key,
      JSON.stringify({
        boardType: session.boardType,
        numPlayers: session.numPlayers,
        difficulty: session.difficulty,
        isCalibrationOptIn: session.isCalibrationOptIn === true,
      })
    );
  } catch {
    // Swallow storage errors; calibration is strictly best-effort.
  }
}

/**
 * Look up a previously stored calibration session for the given gameId.
 * Returns null when no valid session is present.
 */
export function getDifficultyCalibrationSession(
  gameId: string
): DifficultyCalibrationSession | null {
  const trimmedGameId = typeof gameId === 'string' ? gameId.trim() : '';
  if (!trimmedGameId) return null;
  const storage = getSessionStorage();
  if (!storage) return null;

  const key = `${SESSION_STORAGE_KEY_PREFIX}${trimmedGameId}`;
  try {
    const raw = storage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<DifficultyCalibrationSession> | null;
    if (
      !parsed ||
      !isCalibrationBoard(parsed.boardType) ||
      !isCalibrationPlayerCount(parsed.numPlayers) ||
      !isCalibrationLevel(parsed.difficulty) ||
      typeof parsed.isCalibrationOptIn !== 'boolean'
    )
      return null;
    return {
      boardType: parsed.boardType,
      numPlayers: parsed.numPlayers,
      difficulty: parsed.difficulty,
      isCalibrationOptIn: parsed.isCalibrationOptIn,
    };
  } catch {
    return null;
  }
}

/**
 * Clear any stored calibration session metadata for the given gameId.
 */
export function clearDifficultyCalibrationSession(gameId: string): void {
  const trimmedGameId = typeof gameId === 'string' ? gameId.trim() : '';
  if (!trimmedGameId) return;
  const storage = getSessionStorage();
  if (!storage) return;
  const key = `${SESSION_STORAGE_KEY_PREFIX}${trimmedGameId}`;
  try {
    storage.removeItem(key);
  } catch {
    // Ignore removal failures.
  }
}

/**
 * Send a single difficulty-calibration telemetry event to the backend.
 *
 * - POSTs to /api/telemetry/difficulty-calibration via the shared axios
 *   client, so that authentication and CSRF behaviour mirror other API calls.
 * - Returns a resolved Promise even when the underlying request fails.
 * - Does not perform sampling; calibration events are expected to be low
 *   volume and explicitly opt-in.
 */
export async function sendDifficultyCalibrationEvent(
  event: DifficultyCalibrationEventPayload
): Promise<void> {
  if (
    !event ||
    event.isCalibrationOptIn !== true ||
    !isTelemetryEnabled() ||
    !isCalibrationBoard(event.boardType) ||
    !isCalibrationPlayerCount(event.numPlayers) ||
    !isCalibrationLevel(event.difficulty)
  ) {
    return;
  }

  try {
    // Fire-and-forget; callers do not depend on telemetry success.
    await api.post('/telemetry/difficulty-calibration', event);
  } catch (error) {
    logDevWarning('Failed to send difficulty calibration telemetry event', error, {
      type: event.type,
      boardType: event.boardType,
      difficulty: event.difficulty,
      isCalibrationOptIn: event.isCalibrationOptIn,
    });
  }
}
