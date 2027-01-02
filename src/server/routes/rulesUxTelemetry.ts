import { Router } from 'express';
import type { Request, Response } from 'express';
import { asyncHandler, createError } from '../middleware/errorHandler';
import { telemetryRateLimiter } from '../middleware/rateLimiter';
import { getMetricsService } from '../services/MetricsService';
import { isRulesUxEventType, type RulesUxEventPayload } from '../../shared/telemetry/rulesUxEvents';
import { BOARD_CONFIGS, type BoardType } from '../../shared/types/game';

const router = Router();

// Payload size limits to prevent memory exhaustion and metric pollution
const MAX_STRING_LENGTH = 256;
const MAX_PAYLOAD_DEPTH = 3;
const MAX_PAYLOAD_KEYS = 20;
const MAX_PAYLOAD_SIZE_BYTES = 4096;

/**
 * Truncate a string to the maximum allowed length.
 */
function truncateString(value: string, maxLength = MAX_STRING_LENGTH): string {
  return value.length > maxLength ? value.slice(0, maxLength) : value;
}

const FORBIDDEN_NESTED_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Validate and sanitize the optional nested payload object.
 * Rejects payloads that are too deep, have too many keys, or exceed size limits.
 */
function sanitizeNestedPayload(raw: unknown, depth = 0): Record<string, unknown> | null {
  if (raw === null || raw === undefined || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }

  if (depth > MAX_PAYLOAD_DEPTH) {
    return null; // Too deep, reject
  }

  // Check serialized UTF-8 byte size as a rough bound
  try {
    const serialized = JSON.stringify(raw);
    if (typeof serialized !== 'string' || Buffer.byteLength(serialized) > MAX_PAYLOAD_SIZE_BYTES) {
      return null; // Too large or not serializable, reject
    }
  } catch {
    return null; // Not serializable, reject
  }

  const obj = raw as Record<string, unknown>;
  const keys = Object.keys(obj);

  if (keys.length > MAX_PAYLOAD_KEYS) {
    return null; // Too many keys, reject
  }

  const sanitized: Record<string, unknown> = {};
  for (const key of keys.slice(0, MAX_PAYLOAD_KEYS)) {
    if (FORBIDDEN_NESTED_KEYS.has(key)) {
      continue;
    }
    const value = obj[key];
    if (typeof value === 'string') {
      sanitized[key] = truncateString(value);
    } else if (
      (typeof value === 'number' && Number.isFinite(value)) ||
      typeof value === 'boolean'
    ) {
      sanitized[key] = value;
    } else if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
      const nested = sanitizeNestedPayload(value, depth + 1);
      if (nested !== null) {
        sanitized[key] = nested;
      }
    }
    // Skip functions, symbols, undefined, arrays, non-finite numbers
  }

  return sanitized;
}

type FieldRule<T> = (value: unknown) => T | undefined;

const text: FieldRule<string> = (value) =>
  typeof value === 'string' && value.length > 0 ? truncateString(value) : undefined;
const flag: FieldRule<boolean> = (value) => (typeof value === 'boolean' ? value : undefined);
const numberWhere =
  (allowed: (value: number) => boolean): FieldRule<number> =>
  (value) =>
    typeof value === 'number' && Number.isFinite(value) && allowed(value) ? value : undefined;
const seat = numberWhere((value) => Number.isInteger(value) && value >= 1 && value <= 4);
const positive = numberWhere((value) => value > 0);

type RequiredField = 'type' | 'boardType' | 'numPlayers';
/** No metric uses the fsm fields, so the server leaves them out. */
type OptionalField = Exclude<keyof RulesUxEventPayload, RequiredField | `fsm${string}`>;

/** How each optional field is read. The type asks for a rule when an event gets a new field. */
const OPTIONAL_FIELDS: {
  [K in OptionalField]-?: FieldRule<NonNullable<RulesUxEventPayload[K]>>;
} = {
  aiDifficulty: numberWhere(() => true),
  difficulty: text,
  rulesContext: text,
  source: text,
  gameId: text,
  isRanked: flag,
  isCalibrationGame: flag,
  isSandbox: flag,
  aiProfile: text,
  seatIndex: seat,
  perspectivePlayerCount: seat,
  ts: text,
  clientBuild: text,
  clientPlatform: text,
  locale: text,
  sessionId: text,
  helpSessionId: text,
  overlaySessionId: text,
  teachingFlowId: text,
  topic: text,
  rulesConcept: text,
  scenarioId: text,
  weirdStateType: text,
  reasonCode: text,
  undoStreak: positive,
  repeatCount: positive,
  secondsSinceWeirdState: numberWhere((value) => value >= 0),
  // Depth and size limits prevent abuse.
  payload: (value) => sanitizeNestedPayload(value) ?? undefined,
};

/**
 * Coerce and validate an arbitrary payload into a RulesUxEventPayload.
 *
 * This performs minimal runtime validation to keep the telemetry surface
 * low-cardinality and free of obviously malformed events. Additional
 * normalisation is applied inside MetricsService.recordRulesUxEvent.
 */
function coerceRulesUxEventPayload(raw: unknown): RulesUxEventPayload {
  const body = (raw ?? {}) as Record<string, unknown>;
  const { type, boardType, numPlayers } = body;

  if (!isRulesUxEventType(type)) {
    throw createError('Invalid rules UX telemetry type', 400, 'INVALID_RULES_UX_EVENT_TYPE');
  }

  const trimmedBoardType = typeof boardType === 'string' ? boardType.trim() : '';
  if (!Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, trimmedBoardType)) {
    throw createError(
      'Invalid board type for rules UX telemetry',
      400,
      'INVALID_RULES_UX_BOARD_TYPE'
    );
  }

  if (
    typeof numPlayers !== 'number' ||
    !Number.isInteger(numPlayers) ||
    numPlayers < 1 ||
    numPlayers > 4
  ) {
    throw createError(
      'Invalid numPlayers for rules UX telemetry (expected 1-4)',
      400,
      'INVALID_RULES_UX_NUM_PLAYERS'
    );
  }

  const optional: Record<string, unknown> = {};
  for (const [field, read] of Object.entries(OPTIONAL_FIELDS)) {
    const value = read(body[field]);
    if (value !== undefined) optional[field] = value;
  }

  return { type, boardType: trimmedBoardType as BoardType, numPlayers, ...optional };
}

// Maximum request body size for telemetry (8KB - larger than nested payload limit to allow metadata)
const MAX_REQUEST_BODY_SIZE = 8192;

/**
 * True when the parsed body's serialised size exceeds MAX_REQUEST_BODY_SIZE.
 * A body that cannot be serialised is treated as over the limit. A missing
 * body is left to the coercion step, as before.
 */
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
 * Core handler for POST /api/telemetry/rules-ux.
 *
 * This endpoint is intentionally lightweight and privacy-aware:
 * - No user identifiers or raw board positions are recorded.
 * - Only coarse board / player / AI context and small enums are accepted.
 */
export function handleRulesUxTelemetry(req: Request, res: Response): void {
  // Early size check before any processing to prevent memory exhaustion
  // Use content-length header as a fast check (not 100% accurate but good first barrier)
  const contentLength = parseInt(req.get('content-length') || '0', 10);
  if (contentLength > MAX_REQUEST_BODY_SIZE) {
    throw createError('Request body too large', 413, 'PAYLOAD_TOO_LARGE');
  }

  // Second barrier: the header may be missing (chunked transfer), non-numeric or
  // understated, so also measure the parsed body itself.
  if (isBodyOverLimit(req.body)) {
    throw createError('Request body too large', 413, 'PAYLOAD_TOO_LARGE');
  }

  const payload = coerceRulesUxEventPayload(req.body);

  const metrics = getMetricsService();
  metrics.recordRulesUxEvent(payload);

  // No body required; telemetry is fire-and-forget.
  res.status(204).send();
}

/**
 * @openapi
 * /telemetry/rules-ux:
 *   post:
 *     summary: Record rules UX telemetry event
 *     description: |
 *       Lightweight telemetry for rules UX events. No user identifiers or raw positions
 *       are recorded; payloads are sanitised to keep metrics low-cardinality.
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
 *       413:
 *         description: Payload too large
 */
router.post(
  '/rules-ux',
  telemetryRateLimiter,
  asyncHandler(async (req, res) => {
    handleRulesUxTelemetry(req, res);
  })
);

export default router;
