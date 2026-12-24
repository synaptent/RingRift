import type { Request } from 'express';

/**
 * Read a named route parameter as a string.
 *
 * Express 5 returns an array for wildcard segments, so its types give every
 * parameter as `string | string[]`. Named segments (`/:gameId`) are always
 * strings. A wildcard value is joined back into the path it matched.
 */
export function routeParam(req: Pick<Request, 'params'>, name: string): string {
  const value = req.params[name];
  return Array.isArray(value) ? value.join('/') : value;
}
