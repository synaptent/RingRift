/**
 * Everything that answers below /api/games, in the order in which it is asked.
 * The order matters: a fixed path must come before /:gameId, and the sandbox
 * helpers are open while everything after `authenticate` needs a signed-in user.
 */

import type { Router } from 'express';

jest.mock('../../src/server/middleware/rateLimiter', () => {
  const actual = jest.requireActual('../../src/server/middleware/rateLimiter');
  const named = (name: string) =>
    Object.defineProperty((_req: unknown, _res: unknown, next: () => void) => next(), 'name', {
      value: name,
    });
  const limiters = Object.keys(actual).filter((key) => /RateLimiter$/.test(key));
  return {
    ...actual,
    ...Object.fromEntries(limiters.map((key) => [key, named(key)])),
    adaptiveRateLimiter: (...keys: string[]) => named(`adaptiveRateLimiter(${keys.join(', ')})`),
  };
});

jest.mock('../../src/server/middleware/validateRequest', () => {
  const actual = jest.requireActual('../../src/server/middleware/validateRequest');
  const schemas = jest.requireActual('../../src/shared/validation/schemas');
  const named = (check: string) => (schema: unknown) => {
    const name = Object.keys(schemas).find((key) => schemas[key] === schema) ?? 'unknown';
    return Object.defineProperty(actual[check](schema), 'name', { value: `${check}(${name})` });
  };
  return {
    ...actual,
    validateBody: named('validateBody'),
    validateQuery: named('validateQuery'),
    validateParams: named('validateParams'),
  };
});

import { setupRoutes } from '../../src/server/routes';
import type { WebSocketServer } from '../../src/server/websocket/server';

interface Layer {
  name: string;
  handle: Partial<Router> & { stack?: Layer[] };
  match(path: string): boolean;
  route?: { path: string; stack: { method: string; name: string }[] };
}

/** One line per router step: a route with its checks, or a step for all routes after it. */
function steps(layers: Layer[]): string[] {
  return layers.flatMap(({ name, handle, route }) => {
    if (route) {
      const method = route.stack[0].method.toUpperCase();
      const checks = route.stack.slice(0, -1).map((handler) => handler.name);
      return [[method, route.path, ...checks].join(' ')];
    }
    return handle.stack ? steps(handle.stack) : [`all: ${name}`];
  });
}

it('answers below /api/games in this order', () => {
  const api = setupRoutes({} as WebSocketServer) as unknown as { stack: Layer[] };
  const games = api.stack.filter((layer) => !layer.route && layer.match('/games'));

  expect(steps(games)).toEqual([
    'all: sandboxAiRateLimiter',
    'POST /sandbox/evaluate',
    'GET /sandbox/ai/health',
    'POST /sandbox/ai/move',
    'GET /sandbox/ai/ladder/health',
    'all: authenticate',
    'all: adaptiveRateLimiter(apiAuthenticated, api)',
    'POST /fixtures/decision-phase',
    'GET / validateQuery(GameListingQuerySchema)',
    'GET /invite/:inviteCode validateParams(InviteCodeParamSchema)',
    'POST /invite/:inviteCode/join validateParams(InviteCodeParamSchema)',
    'GET /:gameId',
    'POST /',
    'POST /:gameId/join validateParams(GameIdParamSchema)',
    'POST /:gameId/leave validateParams(GameIdParamSchema)',
    'GET /:gameId/moves validateParams(GameIdParamSchema)',
    'POST /:gameId/moves',
    'GET /:gameId/history validateParams(GameIdParamSchema)',
    'GET /user/:userId',
    'GET /:gameId/diagnostics/session validateParams(GameIdParamSchema)',
    'GET /lobby/available validateQuery(GameListingQuerySchema)',
    'GET /matchmaking/stats',
  ]);
});
