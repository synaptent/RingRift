import { Router } from 'express';
import swaggerUi from 'swagger-ui-express';
import authRoutes from './auth';
import gameRoutes, {
  sandboxHelperRoutes,
  setWebSocketServer as setGameWebSocketServer,
} from './game';
import userRoutes, { setWebSocketServer as setUserWebSocketServer } from './user';
import adminRoutes from './admin';
import selfplayRoutes from './selfplay';
import internalRoutes from './internal';
import rulesUxTelemetryRoutes from './rulesUxTelemetry';
import difficultyCalibrationTelemetryRoutes from './difficultyCalibrationTelemetry';
import trainingExportRoutes from './training-export';
import { authenticate } from '../middleware/auth';
import { clientErrorsRateLimiter } from '../middleware/rateLimiter';
import { httpLogger } from '../utils/logger';
import { sanitizeClientErrorReport } from '../utils/sanitizeClientErrorReport';
import { swaggerSpec } from '../openapi/config';
import { getDatabaseClient } from '../database/connection';
import type { WebSocketServer } from '../websocket/server';

export const setupRoutes = (wsServer: WebSocketServer): Router => {
  const router = Router();

  // Inject WebSocket server into routes that need it.
  // In production we always attach a WebSocketServer instance here; tests that
  // need to exercise routes without WebSocket integration should wire the game
  // and user routers directly rather than going through setupRoutes.
  setGameWebSocketServer(wsServer);
  setUserWebSocketServer(wsServer);

  // OpenAPI Documentation
  // Swagger UI at /api/docs
  router.use(
    '/docs',
    swaggerUi.serve,
    swaggerUi.setup(swaggerSpec, {
      customCss: '.swagger-ui .topbar { display: none }',
      customSiteTitle: 'RingRift API Documentation',
    })
  );

  // Raw OpenAPI spec at /api/docs.json
  router.get('/docs.json', (_req, res) => {
    res.setHeader('Content-Type', 'application/json');
    res.send(swaggerSpec);
  });

  /**
   * @openapi
   * /health:
   *   get:
   *     summary: Simple health check
   *     description: |
   *       Returns a simple health status. For detailed health checks, use /api/internal/health/live
   *       or /api/internal/health/ready.
   *     responses:
   *       200:
   *         description: Service is healthy
   *         content:
   *           application/json:
   *             schema:
   *               type: object
   *               properties:
   *                 status:
   *                   type: string
   *                   example: ok
   *                 timestamp:
   *                   type: string
   *                   format: date-time
   */
  router.get('/health', (_req, res) => {
    res.json({
      status: 'ok',
      timestamp: new Date().toISOString(),
    });
  });

  // Share one refresh per router so a burst of visitors cannot race the
  // completed-game count or roll the cache back with an older result.
  const statsTtlMs = 30_000;
  const statsRetryMs = 5_000;
  const countTimeoutMs = 5_000;
  let cachedStats = {
    playersOnline: 0,
    activeGames: 0,
    gamesPlayed: null as number | null,
    timestamp: '',
  };
  let statsCacheExpiry = 0;
  let refreshing: Promise<typeof cachedStats> | undefined;

  async function refreshStats() {
    let count: number | null = null;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    try {
      const db = getDatabaseClient();
      if (db) {
        const countPromise = db.game.count({
          where: { status: { in: ['completed', 'finished'] } },
        });
        // Prevent late rejections after timeout from becoming unhandled rejections.
        void countPromise.catch(() => undefined);
        count = await Promise.race([
          countPromise,
          new Promise<null>((resolve) => {
            timeout = setTimeout(() => resolve(null), countTimeoutMs);
          }),
        ]);
      }
    } catch {
      // Preserve a real zero and leave an unknown count null on a cold start.
    } finally {
      clearTimeout(timeout);
    }

    let wsStats = {
      playersOnline: cachedStats.playersOnline,
      activeGames: cachedStats.activeGames,
    };
    try {
      wsStats = wsServer.getPublicStats();
    } catch {
      // Keep last known live counts if WebSocket stats lookup fails transiently.
    }

    cachedStats = {
      ...wsStats,
      gamesPlayed: count ?? cachedStats.gamesPlayed,
      timestamp: new Date().toISOString(),
    };
    statsCacheExpiry = Date.now() + (count === null ? statsRetryMs : statsTtlMs);
    return cachedStats;
  }

  router.get('/stats', async (_req, res) => {
    if (Date.now() < statsCacheExpiry) {
      res.json(cachedStats);
      return;
    }
    refreshing ??= refreshStats().finally(() => {
      refreshing = undefined;
    });
    res.json(await refreshing);
  });

  // Public routes
  router.use('/auth', authRoutes);
  router.use('/selfplay', selfplayRoutes); // Read-only access to recorded self-play games
  router.use('/internal', internalRoutes);
  router.use('/telemetry', rulesUxTelemetryRoutes);
  router.use('/telemetry', difficultyCalibrationTelemetryRoutes);
  router.use('/games', sandboxHelperRoutes);

  // Protected routes (require authentication)
  router.use('/games', authenticate, gameRoutes);
  router.use('/users', authenticate, userRoutes);
  router.use('/admin', authenticate, adminRoutes);
  router.use('/training-export', trainingExportRoutes); // Router enforces administrator review access

  /**
   * @openapi
   * /client-errors:
   *   post:
   *     summary: Report client-side errors from the SPA
   *     description: |
   *       Accepts error reports from the RingRift web client and logs them for diagnostics.
   *       This endpoint is unauthenticated and returns no content.
   *     requestBody:
   *       required: true
   *       content:
   *         application/json:
   *           schema:
   *             type: object
   *             description: Arbitrary error payload from the client
   *             additionalProperties: true
   *     responses:
   *       204:
   *         description: Error report accepted
   */
  // Client-side error reporting endpoint (no auth; used by SPA error reporter)
  router.post('/client-errors', clientErrorsRateLimiter, (req, res) => {
    const safe = sanitizeClientErrorReport(req.body);

    httpLogger.error(req, 'Client error reported from SPA', {
      ...safe,
      event: 'client_error',
    });

    res.status(204).send();
  });

  /**
   * @openapi
   * /:
   *   get:
   *     summary: API info
   *     description: |
   *       Returns basic metadata about the RingRift API and links to documentation.
   *     responses:
   *       200:
   *         description: API information
   */
  // API info endpoint
  router.get('/', (_req, res) => {
    res.json({
      success: true,
      message: 'RingRift API',
      version: '1.0.0',
      endpoints: {
        auth: '/api/auth',
        games: '/api/games',
        users: '/api/users',
        selfplay: '/api/selfplay',
        internal: '/api/internal',
        docs: '/api/docs',
      },
      documentation: '/api/docs',
      openApiSpec: '/api/docs.json',
      timestamp: new Date().toISOString(),
    });
  });

  return router;
};

export default setupRoutes;
