/**
 * Bound the size of every field the unauthenticated POST /client-errors
 * endpoint writes to the server log.
 */

const MAX_TIMESTAMP_LENGTH = 64;
const MAX_CONTEXT_JSON_LENGTH = 2000;

export interface SanitizedClientErrorReport {
  name?: string | undefined;
  message?: string | undefined;
  stack?: string | undefined;
  type?: string | undefined;
  url?: string | undefined;
  userAgent?: string | undefined;
  timestamp?: string | undefined;
  context?: unknown;
}

function cut(value: unknown, max: number): string | undefined {
  return typeof value === 'string' ? value.slice(0, max) : undefined;
}

function sanitizeContext(context: unknown): unknown {
  if (typeof context !== 'object' || context === null || Array.isArray(context)) {
    return undefined;
  }
  let json: string | undefined;
  try {
    json = JSON.stringify(context);
  } catch {
    return undefined; // e.g. circular reference
  }
  if (json === undefined) {
    return undefined;
  }
  if (json.length > MAX_CONTEXT_JSON_LENGTH) {
    return { truncated: true, originalLength: json.length };
  }
  return context;
}

export function sanitizeClientErrorReport(body: unknown): SanitizedClientErrorReport {
  const b = (typeof body === 'object' && body !== null ? body : {}) as Record<string, unknown>;
  return {
    name: cut(b.name, 200),
    message: cut(b.message, 500),
    stack: cut(b.stack, 2000),
    type: cut(b.type, 100),
    url: cut(b.url, 500),
    userAgent: cut(b.userAgent, 500),
    timestamp:
      typeof b.timestamp === 'string' && b.timestamp.length <= MAX_TIMESTAMP_LENGTH
        ? b.timestamp
        : undefined,
    context: sanitizeContext(b.context),
  };
}
