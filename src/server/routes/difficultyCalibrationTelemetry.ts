import { Router } from 'express';
import type { Request, Response } from 'express';
import { asyncHandler, createError } from '../middleware/errorHandler';
import { telemetryRateLimiter } from '../middleware/rateLimiter';
import { getMetricsService } from '../services/MetricsService';
import {
  isDifficultyCalibrationEventType,
  isCalibrationBoard,
  isCalibrationLevel,
  isCalibrationPlayerCount,
  type DifficultyCalibrationEventPayload,
} from '../../shared/telemetry/difficultyCalibrationEvents';

const router = Router();

/**
 * Coerce and validate an arbitrary payload into a DifficultyCalibrationEventPayload.
 *
 * This performs minimal runtime validation to keep the telemetry surface
 * low-cardinality and free of obviously malformed events. Additional
 * normalisation is applied inside MetricsService.recordDifficultyCalibrationEvent.
 */
function coerceDifficultyCalibrationEventPayload(raw: unknown): DifficultyCalibrationEventPayload {
  const body = (raw ?? {}) as Record<string, unknown>;

  const {
    type,
    boardType,
    numPlayers,
    difficulty,
    isCalibrationOptIn,
    result,
    movesPlayed,
    perceivedDifficulty,
  } = body;

  if (!isDifficultyCalibrationEventType(type)) {
    throw createError(
      'Invalid difficulty calibration telemetry type',
      400,
      'INVALID_DIFFICULTY_CALIBRATION_EVENT_TYPE'
    );
  }

  if (!isCalibrationBoard(boardType)) {
    throw createError(
      'Invalid board type for difficulty calibration telemetry',
      400,
      'INVALID_DIFFICULTY_CALIBRATION_BOARD_TYPE'
    );
  }

  if (!isCalibrationPlayerCount(numPlayers)) {
    throw createError(
      'Invalid numPlayers for difficulty calibration telemetry (expected 1-4)',
      400,
      'INVALID_DIFFICULTY_CALIBRATION_NUM_PLAYERS'
    );
  }

  if (!isCalibrationLevel(difficulty)) {
    throw createError(
      'Invalid difficulty for difficulty calibration telemetry (expected 1-10)',
      400,
      'INVALID_DIFFICULTY_CALIBRATION_DIFFICULTY'
    );
  }

  if (typeof isCalibrationOptIn !== 'boolean') {
    throw createError(
      'Missing isCalibrationOptIn flag for difficulty calibration telemetry',
      400,
      'INVALID_DIFFICULTY_CALIBRATION_OPT_IN'
    );
  }

  const payload: DifficultyCalibrationEventPayload = {
    type,
    boardType,
    numPlayers,
    difficulty,
    isCalibrationOptIn,
  };

  if (result === 'win' || result === 'loss' || result === 'draw' || result === 'abandoned') {
    payload.result = result;
  }

  if (typeof movesPlayed === 'number' && Number.isFinite(movesPlayed) && movesPlayed >= 0) {
    payload.movesPlayed = Math.floor(movesPlayed);
  }

  if (typeof perceivedDifficulty === 'number' && Number.isFinite(perceivedDifficulty)) {
    const clamped = Math.min(5, Math.max(1, Math.round(perceivedDifficulty)));
    payload.perceivedDifficulty = clamped;
  }

  return payload;
}

const MAX_REQUEST_BODY_SIZE = 8192;

function isBodyOverLimit(body: unknown): boolean {
  if (body === undefined || body === null) {
    return false;
  }
  try {
    return Buffer.byteLength(JSON.stringify(body)) > MAX_REQUEST_BODY_SIZE;
  } catch {
    return true;
  }
}

/**
 * Core handler for POST /api/telemetry/difficulty-calibration.
 *
 * This endpoint is intentionally lightweight and privacy-aware:
 * - No user identifiers or raw board positions are recorded.
 * - Only coarse board / player / AI context and small enums are accepted.
 */
export function handleDifficultyCalibrationTelemetry(req: Request, res: Response): void {
  const rawContentLength = typeof req.get === 'function' ? req.get('content-length') : undefined;
  const contentLength = parseInt(rawContentLength || '0', 10);
  if (Number.isFinite(contentLength) && contentLength > MAX_REQUEST_BODY_SIZE) {
    throw createError('Request body too large', 413, 'PAYLOAD_TOO_LARGE');
  }
  if (isBodyOverLimit(req.body)) {
    throw createError('Request body too large', 413, 'PAYLOAD_TOO_LARGE');
  }

  const payload = coerceDifficultyCalibrationEventPayload(req.body);

  const metrics = getMetricsService();
  metrics.recordDifficultyCalibrationEvent(payload);

  // No body required; telemetry is fire-and-forget.
  res.status(204).send();
}

/**
 * @openapi
 * /telemetry/difficulty-calibration:
 *   post:
 *     summary: Record AI difficulty calibration telemetry event
 *     description: |
 *       Records coarse difficulty calibration telemetry for AI games.
 *       Payloads are sanitized to keep metrics low-cardinality.
 *     tags: [Telemetry]
 *     requestBody:
 *       required: true
 *       content:
 *         application/json:
 *           schema:
 *             type: object
 *     responses:
 *       204:
 *         description: Telemetry accepted
 *       400:
 *         description: Invalid telemetry payload
 */
router.post(
  '/difficulty-calibration',
  telemetryRateLimiter,
  asyncHandler(async (req, res) => {
    handleDifficultyCalibrationTelemetry(req, res);
  })
);

export default router;
