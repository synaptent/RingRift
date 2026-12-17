import express from 'express';
import request from 'supertest';
import { ZodError } from 'zod';
import { getValidatedQuery, validateQuery } from '../../../src/server/middleware/validateRequest';
import { GameListingQuerySchema } from '../../../src/shared/validation/schemas';

describe('Express query validation', () => {
  const app = express();
  app.get('/lobby', validateQuery(GameListingQuerySchema), (req, res) => {
    const query = getValidatedQuery(req);
    res.json({ query, stable: query === getValidatedQuery(req) });
  });
  const errors: express.ErrorRequestHandler = (err, _req, res, _next) => {
    res.sendStatus(err instanceof ZodError ? 400 : 500);
  };
  app.use(errors);
  it('retains coercions, strips unrelated keys and isolates defaults per request', async () => {
    await request(app)
      .get('/lobby?boardType=hex8&maxPlayers=2&limit=6&unknown=1')
      .expect(200, {
        query: { boardType: 'hex8', maxPlayers: 2, limit: 6, offset: 0 },
        stable: true,
      });
    await request(app)
      .get('/lobby')
      .expect(200, { query: { limit: 20, offset: 0 }, stable: true });
  });
  it('keeps invalid input on the normal field error path', async () => {
    await request(app).get('/lobby?maxPlayers=5').expect(400);
  });
});
