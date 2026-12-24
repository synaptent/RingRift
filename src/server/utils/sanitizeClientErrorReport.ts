/**
 * Bound the size of every field the unauthenticated POST /client-errors
 * endpoint writes to the server log.
 */

import { redactInvitePath } from './redactInvite';

const MAX_TIMESTAMP_LENGTH = 64;
const MAX_CONTEXT_JSON_LENGTH = 2000;
const FORBIDDEN_CONTEXT_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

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

function sanitizeUrl(value: unknown): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  const withoutQueryOrHash = value.split(/[?#]/, 1)[0] ?? '';
  return cut(redactInvitePath(withoutQueryOrHash), 500);
}

function stripForbiddenKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(stripForbiddenKeys);
  }
  if (typeof value === 'object' && value !== null) {
    const out: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      if (FORBIDDEN_CONTEXT_KEYS.has(key)) {
        continue;
      }
      out[key] = stripForbiddenKeys(entry);
    }
    return out;
  }
  return value;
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
  try {
    return stripForbiddenKeys(JSON.parse(json));
  } catch {
    return undefined;
  }
}

export function sanitizeClientErrorReport(body: unknown): SanitizedClientErrorReport {
  const b = (typeof body === 'object' && body !== null ? body : {}) as Record<string, unknown>;
  return {
    name: cut(b.name, 200),
    message: cut(b.message, 500),
    stack: cut(b.stack, 2000),
    type: cut(b.type, 100),
    url: sanitizeUrl(b.url),
    userAgent: cut(b.userAgent, 500),
    timestamp:
      typeof b.timestamp === 'string' && b.timestamp.length <= MAX_TIMESTAMP_LENGTH
        ? b.timestamp
        : undefined,
    context: sanitizeContext(b.context),
  };
}
