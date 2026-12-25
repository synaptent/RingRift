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
  const cookies = (req as Request & { cookies?: Record<string, unknown> }).cookies;
  if (cookies && Object.prototype.hasOwnProperty.call(cookies, name)) {
    const parsed = cookies[name];
    if (typeof parsed === 'string' && parsed) return parsed;
  }

  const rawHeader = req.headers?.cookie;
  const header = Array.isArray(rawHeader) ? rawHeader.join('; ') : rawHeader;
  if (typeof header !== 'string' || !header) return undefined;
  for (const part of header.split(';')) {
    const eq = part.indexOf('=');
    if (eq < 0 || part.slice(0, eq).trim() !== name) continue;
    const raw = part
      .slice(eq + 1)
      .trim()
      .replace(/^"(.*)"$/, '$1');
    if (!raw) continue;
    try {
      return decodeURIComponent(raw);
    } catch {
      return raw;
    }
  }
  return undefined;
}
