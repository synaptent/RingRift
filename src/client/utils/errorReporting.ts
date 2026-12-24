import { getClientEnv } from './clientEnv';

/**
 * Minimal, env-gated client-side error reporting utilities.
 *
 * This module intentionally keeps configuration surface small and
 * avoids any third-party SDKs. When disabled, all helpers are
 * cheap no-ops so they are safe to import in any client code.
 */
export interface ClientErrorContext {
  [key: string]: unknown;
}

interface NormalizedError {
  name: string;
  message: string;
  stack?: string | undefined;
}

interface ClientErrorPayload extends NormalizedError {
  context?: ClientErrorContext | undefined;
  url?: string | undefined;
  userAgent?: string | undefined;
  timestamp: string;
  type: string;
}

const env = getClientEnv();

const ERROR_REPORTING_ENABLED: boolean = env.VITE_ERROR_REPORTING_ENABLED === 'true';
const ERROR_REPORTING_ENDPOINT: string =
  (env.VITE_ERROR_REPORTING_ENDPOINT as string | undefined) || '/api/client-errors';

function parseMaxReportsPerSession(raw: unknown): number {
  if (raw === undefined || raw === null) return 50;
  if (typeof raw === 'string' && raw.trim() === '') return 50;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0) return 50;
  return Math.floor(parsed);
}

const MAX_REPORTS_PER_SESSION: number = parseMaxReportsPerSession(
  env.VITE_ERROR_REPORTING_MAX_EVENTS
);

function safeSerializePayload(payload: ClientErrorPayload): string {
  const seen = new WeakSet<object>();
  return JSON.stringify(payload, (_key, value: unknown) => {
    if (typeof value === 'bigint') {
      return value.toString();
    }
    if (typeof value === 'object' && value !== null) {
      if (seen.has(value)) {
        return '[Circular]';
      }
      seen.add(value);
    }
    return value;
  });
}

let reportsSent = 0;
let globalHandlersInstalled = false;

export function isErrorReportingEnabled(): boolean {
  return ERROR_REPORTING_ENABLED;
}

function shouldReport(): boolean {
  if (!ERROR_REPORTING_ENABLED) return false;
  if (reportsSent >= MAX_REPORTS_PER_SESSION) return false;
  reportsSent += 1;
  return true;
}

function normalizeError(error: unknown): NormalizedError {
  if (error instanceof Error) {
    return {
      name: error.name || 'Error',
      message: error.message || 'Unknown error',
      stack: error.stack,
    };
  }

  if (typeof error === 'string') {
    return {
      name: 'Error',
      message: error,
    };
  }

  // Unhandled rejections can contain the entire request or board. Read only
  // own string data properties, without invoking getters or JSON serializers.
  const kind = error === null ? 'null' : typeof error;
  const fallback = `Non-Error rejection (${kind})`;
  if (error === null || typeof error !== 'object') {
    return { name: 'Error', message: fallback };
  }

  function field(key: string, limit: number): string {
    const value: unknown = Object.getOwnPropertyDescriptor(error, key)?.value;
    return typeof value === 'string' ? value.slice(0, limit) : '';
  }

  // Match the receiver's name and message limits. Leave room for the message
  // even if a producer uses a long code.
  const code = field('code', 100);
  const message = field('message', 500) || fallback;
  return {
    name: field('name', 200) || 'Error',
    message: code ? `[${code}] ${message}`.slice(0, 500) : message,
  };
}

function buildPayload(error: unknown, context?: ClientErrorContext): ClientErrorPayload {
  const normalized = normalizeError(error);

  let url: string | undefined;
  let userAgent: string | undefined;

  // Search and hash may contain account or replay data. Check the decoded
  // route for invitation links, but keep ordinary paths in their encoded form.
  if (typeof window !== 'undefined' && window.location) {
    const { origin, pathname } = window.location;
    try {
      const invite = /\/(join|invite)\//i.exec(decodeURIComponent(pathname));
      url = origin + (invite ? `/${invite[1].toLowerCase()}/:code` : pathname);
    } catch {
      // Omit an undecodable address without losing the report.
    }
  }

  if (typeof navigator !== 'undefined') {
    userAgent = navigator.userAgent;
  }

  return {
    ...normalized,
    context,
    url,
    userAgent,
    timestamp: new Date().toISOString(),
    type:
      context && 'type' in context && typeof context.type === 'string'
        ? context.type
        : 'client_error',
  };
}

export async function reportClientError(
  error: unknown,
  context?: ClientErrorContext
): Promise<void> {
  if (!shouldReport()) return;

  // Avoid throwing from the reporter; failures are best-effort only.
  try {
    if (typeof fetch !== 'function') {
      return;
    }

    const payload = buildPayload(error, context);

    // Fire-and-forget; callers do not await diagnostics.
    void fetch(ERROR_REPORTING_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      // A same-origin request would otherwise send the page URL again.
      referrerPolicy: 'no-referrer',
      body: safeSerializePayload(payload),
      keepalive: true,
    }).catch((e: unknown) => {
      // A failed report must not raise unhandledrejection, which would be reported again.
      if ((env.MODE as string | undefined) === 'development') {
        console.warn('Failed to report client error', e);
      }
    });
  } catch (e) {
    // Swallow any errors. Optionally emit a console warning in dev builds.
    if ((env.MODE as string | undefined) === 'development') {
      console.warn('Failed to report client error', e);
    }
  }
}

/**
 * Attach window-level listeners for uncaught errors and unhandled promise
 * rejections. Safe to call multiple times; handlers are installed once.
 */
/**
 * Extract a user-friendly error message from an unknown error.
 * Handles axios-style errors with nested response.data.error.message,
 * standard Error objects, and falls back to a default message.
 */
export function extractErrorMessage(error: unknown, defaultMessage: string): string {
  if (error && typeof error === 'object') {
    const e = error as Record<string, unknown>;

    // Handle axios-style error responses
    const response = e.response as Record<string, unknown> | undefined;
    if (response) {
      const data = response.data as Record<string, unknown> | undefined;
      if (data) {
        // Nested error object: { error: { message: "..." } }
        const errorObj = data.error as Record<string, unknown> | undefined;
        if (typeof errorObj?.message === 'string' && errorObj.message.trim().length > 0) {
          return errorObj.message;
        }
        // Check for error.code for special handling
        if (typeof errorObj?.code === 'string') {
          // Return both code and message for caller to handle
        }
        // Direct message on data: { message: "..." }
        if (typeof data.message === 'string' && data.message.trim().length > 0) {
          return data.message;
        }
      }
    }

    // Standard Error.message
    if (typeof e.message === 'string' && e.message.trim().length > 0) {
      return e.message;
    }
  }

  // String errors
  if (typeof error === 'string' && error.trim().length > 0) {
    return error;
  }

  return defaultMessage;
}

/**
 * Extract axios-style error code if present.
 * Returns undefined if no code is found.
 */
export function extractErrorCode(error: unknown): string | undefined {
  if (error && typeof error === 'object') {
    const e = error as Record<string, unknown>;
    const response = e.response as Record<string, unknown> | undefined;
    const data = response?.data as Record<string, unknown> | undefined;
    const errorObj = data?.error as Record<string, unknown> | undefined;
    if (typeof errorObj?.code === 'string') {
      return errorObj.code;
    }
  }
  return undefined;
}

/** No clear answer: the server may have acted on the request. */
export function isUnconfirmed(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false;
  const { code, response } = error as { code?: unknown; response?: { status?: unknown } };
  // A gateway sends 502 or 504 when it gets no usable answer from the server.
  if (response) return response.status === 502 || response.status === 504;
  return code === 'ECONNABORTED' || code === 'ETIMEDOUT' || code === 'ERR_NETWORK';
}

export function setupGlobalErrorHandlers(): void {
  if (!ERROR_REPORTING_ENABLED) return;
  if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') {
    return;
  }
  if (globalHandlersInstalled) return;
  globalHandlersInstalled = true;

  window.addEventListener('error', (event: ErrorEvent) => {
    // Ignore script load errors and similar noise; focus on actual Error objects.
    const error = event.error ?? event.message ?? 'Unknown window error';
    void reportClientError(error, { type: 'window_error' });
  });

  window.addEventListener('unhandledrejection', (event: PromiseRejectionEvent) => {
    void reportClientError(event.reason, { type: 'unhandledrejection' });
  });
}
