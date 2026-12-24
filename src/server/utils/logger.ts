import { redactInvitePath } from './redactInvite';
import winston from 'winston';
import fs from 'fs';
import path from 'path';
import { AsyncLocalStorage } from 'async_hooks';
import { config } from '../config';

// ============================================================================
// Types
// ============================================================================

export type LogMeta = Record<string, unknown>;

/**
 * Request context stored in AsyncLocalStorage for automatic propagation
 * throughout the request lifecycle.
 */
export interface RequestContext {
  requestId: string;
  userId?: string;
  method?: string;
  path?: string;
  startTime?: number;
}

// ============================================================================
// Request Context (AsyncLocalStorage)
// ============================================================================

/**
 * AsyncLocalStorage for propagating request context through async call chains.
 * This allows any code to access the current request's correlation ID without
 * explicitly passing it through function parameters.
 */
export const requestContextStorage = new AsyncLocalStorage<RequestContext>();

/**
 * Get the current request context from AsyncLocalStorage.
 * Returns undefined if called outside of a request context.
 */
export const getRequestContext = (): RequestContext | undefined => {
  return requestContextStorage.getStore();
};

/**
 * Run a function within a request context. All logs and async operations
 * within the callback will have access to the context.
 */
export const runWithContext = <T>(context: RequestContext, fn: () => T): T => {
  return requestContextStorage.run(context, fn);
};

// ============================================================================
// Sensitive Data Masking
// ============================================================================

/**
 * Patterns for detecting sensitive keys in objects.
 * These are matched case-insensitively.
 */
const SENSITIVE_KEY_PATTERNS = [
  /password/i,
  /secret/i,
  /token/i,
  /api[_-]?key/i,
  /auth/i,
  /bearer/i,
  /credential/i,
  /private[_-]?key/i,
  /access[_-]?key/i,
  /session/i,
  /cookie/i,
  /invite[_-]?code/i,
];

/**
 * Sensitive HTTP headers that should be redacted.
 */
const SENSITIVE_HEADERS = new Set([
  'authorization',
  'cookie',
  'set-cookie',
  'x-api-key',
  'x-auth-token',
  'x-access-token',
  'proxy-authorization',
]);

/**
 * Check if a key name indicates sensitive data.
 */
const isSensitiveKey = (key: string): boolean => {
  const lowerKey = key.toLowerCase();
  return SENSITIVE_KEY_PATTERNS.some((pattern) => pattern.test(lowerKey));
};

const isEmailKey = (key: string): boolean => key.toLowerCase().endsWith('email');

// One "?name=value", "&name=value" or "#name=value" part of an address in a text.
const URL_PARAMETER_PATTERN = /([?&#])([^=&#?\s"'<>]{1,64})=([^&#\s"'<>)]+)/g;

/**
 * Mask what a log text can quote from an address: the code of an invitation link
 * and the values of query parameters with a sensitive name. The rest stays readable.
 */
const maskLogText = (text: string): string =>
  redactInvitePath(text).replace(
    URL_PARAMETER_PATTERN,
    (parameter: string, separator: string, name: string) =>
      isSensitiveKey(name) || isEmailKey(name) ? `${separator}${name}=[REDACTED]` : parameter
  );

/**
 * Redact email addresses to show only first 3 characters of local part.
 * Example: "john.doe@example.com" -> "joh***@example.com"
 */
export const redactEmail = (email: string | null | undefined): string | undefined => {
  if (!email) return undefined;
  const trimmed = String(email).trim();
  const atIndex = trimmed.indexOf('@');
  if (atIndex <= 0 || atIndex === trimmed.length - 1) {
    return '[REDACTED_EMAIL]';
  }
  const local = trimmed.slice(0, atIndex);
  const domain = trimmed.slice(atIndex + 1);
  const visibleChars = Math.min(3, local.length);
  const visible = local.slice(0, visibleChars);
  return `${visible}***@${domain}`;
};

/**
 * Redact a sensitive string value.
 * Shows first 4 characters for debugging while hiding the rest.
 */
const redactSensitiveString = (value: string): string => {
  if (value.length <= 8) {
    return '[REDACTED]';
  }
  return `${value.slice(0, 4)}...[REDACTED]`;
};

const redactSecret = (value: unknown): unknown =>
  typeof value === 'string' ? redactSensitiveString(value) : '[REDACTED]';

const redactEmailValue = (value: unknown): unknown =>
  typeof value === 'string' ? redactEmail(value) : value;

/**
 * Mask what stands under a sensitive name. Every plain value in a list, or in a
 * list within it, is redacted like a single one. Objects are masked by their own names.
 */
const maskNamedValue = (
  value: unknown,
  redact: (value: unknown) => unknown,
  maxDepth: number,
  seen: WeakSet<object>
): unknown => {
  if (value === null || value === undefined) {
    return value;
  }
  if (typeof value !== 'object') {
    return redact(value);
  }
  if (!Array.isArray(value)) {
    return maskSensitiveData(value, maxDepth, seen);
  }
  if (maxDepth <= 0) {
    return '[MAX_DEPTH_EXCEEDED]';
  }
  if (seen.has(value)) {
    return '[Circular]';
  }
  seen.add(value);
  try {
    return value.map((item: unknown) => maskNamedValue(item, redact, maxDepth - 1, seen));
  } finally {
    seen.delete(value);
  }
};

/**
 * Recursively mask sensitive values in an object.
 * Returns a new object with sensitive values redacted.
 *
 * @param obj - The object to mask
 * @param maxDepth - Maximum recursion depth to prevent infinite loops (default: 5)
 */
export const maskSensitiveData = (
  obj: unknown,
  maxDepth: number = 5,
  seen: WeakSet<object> = new WeakSet()
): unknown => {
  if (maxDepth <= 0) {
    return '[MAX_DEPTH_EXCEEDED]';
  }

  if (obj === null || obj === undefined) {
    return obj;
  }

  if (typeof obj === 'string') {
    return maskLogText(obj);
  }

  if (obj instanceof Date) {
    return Number.isNaN(obj.getTime()) ? 'Invalid Date' : obj.toISOString();
  }

  if (obj instanceof Error) {
    return {
      name: obj.name,
      message: maskLogText(obj.message),
      ...(obj.stack ? { stack: maskLogText(obj.stack) } : {}),
    };
  }

  if (typeof obj !== 'object') {
    return obj;
  }

  if (seen.has(obj)) {
    return '[Circular]';
  }
  seen.add(obj);

  try {
    if (Array.isArray(obj)) {
      return obj.map((item) => maskSensitiveData(item, maxDepth - 1, seen));
    }

    const result: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(obj)) {
      if (isSensitiveKey(key)) {
        result[key] = maskNamedValue(value, redactSecret, maxDepth - 1, seen);
      } else if (isEmailKey(key)) {
        result[key] = maskNamedValue(value, redactEmailValue, maxDepth - 1, seen);
      } else {
        result[key] = maskSensitiveData(value, maxDepth - 1, seen);
      }
    }
    return result;
  } finally {
    seen.delete(obj);
  }
};

/**
 * Mask sensitive HTTP headers.
 * Returns a new headers object with sensitive headers redacted.
 */
export const maskHeaders = (
  headers: Record<string, string | string[] | undefined> | null | undefined
): Record<string, string | string[] | undefined> => {
  if (!headers || typeof headers !== 'object') {
    return {};
  }
  const result: Record<string, string | string[] | undefined> = {};
  for (const [key, value] of Object.entries(headers)) {
    if (SENSITIVE_HEADERS.has(key.toLowerCase())) {
      result[key] = '[REDACTED]';
    } else if (typeof value === 'string') {
      result[key] = maskLogText(value);
    } else if (Array.isArray(value)) {
      result[key] = value.map((v) => (typeof v === 'string' ? maskLogText(v) : v));
    } else {
      result[key] = value;
    }
  }
  return result;
};

// ============================================================================
// Winston Logger Configuration
// ============================================================================

const logsDir = path.join(process.cwd(), 'logs');
const configuredLogFile = config.logging.file?.trim();
const combinedLogPath = configuredLogFile
  ? path.resolve(configuredLogFile)
  : path.join(logsDir, 'combined.log');

if (!fs.existsSync(logsDir)) {
  fs.mkdirSync(logsDir, { recursive: true });
}
if (configuredLogFile) {
  const logDir = path.dirname(combinedLogPath);
  if (!fs.existsSync(logDir)) {
    fs.mkdirSync(logDir, { recursive: true });
  }
}

/**
 * Custom format to add request context from AsyncLocalStorage to log entries.
 */
const addRequestContext = winston.format((info) => {
  const context = getRequestContext();
  if (context) {
    info.requestId = context.requestId;
    if (context.userId) {
      info.userId = context.userId;
    }
    if (context.method) {
      info.method = context.method;
    }
    if (context.path) {
      info.path = context.path;
    }
  }
  return info;
});

/**
 * Custom format to structure log metadata consistently.
 */
const structuredFormat = winston.format((info) => {
  // Ensure standard fields are always present
  if (!info.service) {
    info.service = 'ringrift-api';
  }
  if (!info.environment) {
    info.environment = config.nodeEnv;
  }

  // Handle Error objects specially
  if (info.error instanceof Error) {
    info.error = {
      message: info.error.message,
      name: info.error.name,
      stack: info.error.stack,
    };
  }

  // Mask any sensitive data in the log entry
  const { level, message, timestamp, ...rest } = info;
  const masked = maskSensitiveData(rest);
  return {
    level,
    // maskSensitiveData copies string fields only. Winston needs its
    // original level symbol for colorization. Never copy raw MESSAGE or
    // SPLAT fields back over the redacted payload.
    [Symbol.for('level')]: info[Symbol.for('level')] ?? level,
    message: typeof message === 'string' ? maskLogText(message) : message,
    timestamp,
    ...(masked as Record<string, unknown>),
  };
});

/**
 * Format for structured JSON logging (used in production and file transports).
 */
const jsonFormat = winston.format.combine(
  winston.format.timestamp({
    format: () => new Date().toISOString(),
  }),
  winston.format.errors({ stack: true }),
  addRequestContext(),
  structuredFormat(),
  winston.format.json()
);

/**
 * Format for human-readable console output (used in development).
 */
const consoleFormat = winston.format.combine(
  winston.format.timestamp({
    format: 'YYYY-MM-DD HH:mm:ss',
  }),
  winston.format.errors({ stack: true }),
  addRequestContext(),
  structuredFormat(),
  winston.format.colorize(),
  winston.format.printf(({ timestamp, level, message, requestId, ...meta }) => {
    const reqIdStr = requestId ? ` [${requestId}]` : '';
    let metaStr = '';
    if (Object.keys(meta).length > 0) {
      try {
        metaStr = ` ${JSON.stringify(meta, (_k, v) => (typeof v === 'bigint' ? v.toString() : v))}`;
      } catch {
        metaStr = ' [UNSERIALIZABLE_META]';
      }
    }
    return `${timestamp} ${level}${reqIdStr}: ${message}${metaStr}`;
  })
);

/**
 * Create the Winston logger instance.
 */
const logger = winston.createLogger({
  level: config.logging.level,
  defaultMeta: {
    service: 'ringrift-api',
    environment: config.nodeEnv,
  },
  transports: [
    // File transport for errors - always use JSON format
    new winston.transports.File({
      filename: path.join(logsDir, 'error.log'),
      level: 'error',
      format: jsonFormat,
      maxsize: 5242880, // 5MB
      maxFiles: 5,
    }),
    // File transport for all logs - always use JSON format
    new winston.transports.File({
      filename: combinedLogPath,
      format: jsonFormat,
      maxsize: 5242880, // 5MB
      maxFiles: 5,
    }),
  ],
});

const consoleFormatForEnv = config.logging.format === 'json' ? jsonFormat : consoleFormat;

logger.add(
  new winston.transports.Console({
    format: consoleFormatForEnv,
  })
);

// ============================================================================
// Legacy Compatibility Helpers
// ============================================================================

/**
 * Merge a per-request correlation id into log metadata when available.
 * @deprecated Use AsyncLocalStorage context instead. This function is kept
 * for backward compatibility with existing code.
 */
export const withRequestContext = (req: unknown, meta: LogMeta = {}): LogMeta => {
  const requestId = (req as { requestId?: string })?.requestId;
  if (requestId) {
    return { requestId, ...meta };
  }
  return meta;
};

/**
 * Convenience logger for HTTP handlers where an Express Request (or
 * compatible object) is available. Ensures requestId is consistently
 * attached to log metadata.
 *
 * @deprecated Prefer using the standard `logger` with AsyncLocalStorage context.
 * This object is kept for backward compatibility.
 */
export const httpLogger = {
  info: (req: unknown, message: string, meta?: LogMeta) =>
    logger.info(message, withRequestContext(req, meta)),
  warn: (req: unknown, message: string, meta?: LogMeta) =>
    logger.warn(message, withRequestContext(req, meta)),
  error: (req: unknown, message: string, meta?: LogMeta) =>
    logger.error(message, withRequestContext(req, meta)),
  debug: (req: unknown, message: string, meta?: LogMeta) =>
    logger.debug(message, withRequestContext(req, meta)),
};

// ============================================================================
// Stream for Morgan (legacy compatibility)
// ============================================================================

/**
 * Create a stream object for Morgan HTTP logger.
 * @deprecated Use the new requestLogger middleware instead of Morgan.
 */
export const stream = {
  write: (message: string) => {
    logger.info(message.trim());
  },
};

// ============================================================================
// Exports
// ============================================================================

export { logger };
