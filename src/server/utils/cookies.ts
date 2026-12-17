import type { Request } from 'express';

/**
 * Read one cookie from a request.
 *
 * The server mounts no cookie parser, so `req.cookies` was always undefined
 * and the httpOnly refresh-token cookie (the only copy the web client sends)
 * was never read: every refresh failed and sessions ended when the 15-minute
 * access token expired. This reads `req.cookies` when a parser has set it and
 * otherwise parses the Cookie header.
 */
export function readCookie(req: Request, name: string): string | undefined {
  const parsed = (req as Request & { cookies?: Record<string, unknown> }).cookies?.[name];
  if (typeof parsed === 'string' && parsed) return parsed;

  const header = req.headers.cookie;
  if (!header) return undefined;
  for (const part of header.split(';')) {
    const eq = part.indexOf('=');
    if (eq < 0 || part.slice(0, eq).trim() !== name) continue;
    const raw = part
      .slice(eq + 1)
      .trim()
      .replace(/^"(.*)"$/, '$1');
    if (!raw) return undefined;
    try {
      return decodeURIComponent(raw);
    } catch {
      return raw;
    }
  }
  return undefined;
}
