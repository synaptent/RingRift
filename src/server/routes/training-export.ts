/** Legacy URL retained for administrator review. Human games are evaluation
 * holdouts under ai-service/TRAINING_DATA_REGISTRY.md. */
import { Router } from 'express';
import { pipeline } from 'node:stream/promises';
import { z } from 'zod';
import { authenticate, authorize } from '../middleware/auth';
import { GameRecordRepository, GameRecordFilter } from '../services/GameRecordRepository';
import { httpLogger } from '../utils/logger';

const router = Router();
const repo = new GameRecordRepository();
router.use(authenticate, authorize(['ADMIN']), (_req, res, next) => {
  res.setHeader('Cache-Control', 'private, no-store');
  res.setHeader('X-Training-Eligible', 'false');
  next();
});

const since = z.iso
  .datetime({ offset: true })
  .transform((value) => new Date(value))
  .optional();
const filters = z
  .object({
    since,
    boardType: z
      .string()
      .toLowerCase()
      .pipe(z.enum(['square8', 'square19', 'hex8', 'hexagonal']))
      .optional(),
    limit: z
      .string()
      .regex(/^[1-9][0-9]*$/)
      .transform(Number)
      .pipe(z.number().int().max(1000))
      .default(500),
    numPlayers: z.enum(['2', '3', '4']).transform(Number).optional(),
  })
  .strict();

/**
 * @openapi
 * /training-export/human-games:
 *   get:
 *     summary: Review spectator-visible human versus AI games
 *     description: Admin only. Player names and ratings are removed. All rows are excluded from training.
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: since
 *         schema: {type: string, format: date-time}
 *       - in: query
 *         name: limit
 *         schema: {type: integer, minimum: 1, default: 500, maximum: 1000}
 *       - in: query
 *         name: boardType
 *         schema: {type: string, enum: [square8, square19, hex8, hexagonal]}
 *       - in: query
 *         name: numPlayers
 *         schema: {type: integer, enum: [2, 3, 4]}
 *     responses:
 *       200:
 *         description: One held-out game per line
 *         headers:
 *           X-Total-Count:
 *             description: Matching database rows before limit and record verification
 *             schema: {type: integer}
 *         content:
 *           application/x-ndjson:
 *             schema: {type: string}
 *       400: {description: Invalid filters}
 *       401: {description: Sign-in required}
 *       403: {description: Administrator access required}
 */
router.get('/human-games', async (req, res) => {
  const parsed = filters.safeParse(req.query);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid review filters' });
    return;
  }
  const { since: fromDate, boardType, limit, numPlayers } = parsed.data;
  const filter: GameRecordFilter = {
    limit,
    ...(fromDate && { fromDate }),
    ...(boardType && { boardType }),
    ...(numPlayers && { numPlayers }),
  };
  try {
    const count = await repo.countHumanVsAiGames(filter);
    const iterator = repo.exportHumanVsAiGamesAsJsonl(filter)[Symbol.asyncIterator]();
    let iteratorClosed = false;
    const closeIterator = async (): Promise<void> => {
      if (iteratorClosed) return;
      iteratorClosed = true;
      if (typeof iterator.return === 'function') {
        try {
          await iterator.return();
        } catch {
          // Ignore cleanup errors so primary failure reporting is never masked.
        }
      }
    };
    try {
      // Advance once before committing streaming headers so immediate exporter
      // errors still return a clean HTTP 500 JSON response instead of resetting
      // the socket via pipeline().
      const first = await iterator.next();
      if (first.done) {
        iteratorClosed = true;
        res.setHeader('Content-Type', 'application/x-ndjson');
        res.setHeader('X-Total-Count', String(count));
        res.status(200).end();
        return;
      }
      res.setHeader('Content-Type', 'application/x-ndjson');
      res.setHeader('X-Total-Count', String(count));
      if (res.destroyed || res.writableEnded) {
        return;
      }
      const firstRow = first.value;
      const formatLine = (row: string): string => (row.endsWith('\n') ? row : row + '\n');
      async function* lines() {
        try {
          yield formatLine(firstRow);
          for (;;) {
            const next = await iterator.next();
            if (next.done) {
              iteratorClosed = true;
              break;
            }
            yield formatLine(next.value);
          }
        } finally {
          await closeIterator();
        }
      }
      await pipeline(lines(), res);
    } finally {
      await closeIterator();
    }
  } catch {
    httpLogger.error(req, 'Human game review failed');
    if (!res.headersSent && !res.destroyed) {
      res.removeHeader('Content-Type');
      res.removeHeader('X-Total-Count');
      res.status(500).json({ error: 'Review failed' });
    }
  }
});

/**
 * @openapi
 * /training-export/stats:
 *   get:
 *     summary: Counts of spectator-visible evaluation games for administrators
 *     security:
 *       - bearerAuth: []
 *     parameters:
 *       - in: query
 *         name: since
 *         schema: {type: string, format: date-time}
 *     responses:
 *       200: {description: Human versus AI review statistics}
 *       400: {description: Invalid date}
 *       401: {description: Sign-in required}
 *       403: {description: Administrator access required}
 */
router.get('/stats', async (req, res) => {
  const parsed = z.object({ since }).strict().safeParse(req.query);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid review filters' });
    return;
  }
  try {
    const stats = await repo.getHumanVsAiStats(parsed.data.since);
    res.json({ success: true, stats, generatedAt: new Date().toISOString() });
  } catch {
    httpLogger.error(req, 'Human game review stats failed');
    res.status(500).json({ error: 'Stats retrieval failed' });
  }
});

export default router;
