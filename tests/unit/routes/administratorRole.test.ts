import { UserRole } from '@prisma/client';
import express from 'express';
import request from 'supertest';
import { useLoopbackApp } from '../../helpers/loopbackApp';
import { generateToken } from '../../../src/server/middleware/auth';
import { errorHandler } from '../../../src/server/middleware/errorHandler';
import adminRoutes from '../../../src/server/routes/admin';
import trainingExportRoutes from '../../../src/server/routes/training-export';

let mockRole: UserRole;
const mockGames = {
  count: jest.fn(async () => 0),
  findMany: jest.fn(async () => []),
  findFirst: jest.fn(async () => null),
  groupBy: jest.fn(async () => []),
};
jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({
    game: mockGames,
    user: {
      findUnique: async ({ where }: { where: { id: string } }) => ({
        id: where.id,
        email: 'someone@example.test',
        username: 'someone',
        role: mockRole,
        isActive: true,
        tokenVersion: 0,
      }),
    },
  }),
}));

// Nothing about the sign-in is mocked: the role comes from the account's row,
// with the names the database really stores.
describe.each([
  '/api/admin/orchestrator/status',
  '/api/training-export/stats',
  '/api/training-export/human-games',
])('%s', (path) => {
  const server = useLoopbackApp(() => {
    const app = express();
    app.use('/api/admin', adminRoutes);
    app.use('/api/training-export', trainingExportRoutes);
    app.use(errorHandler);
    return app;
  });
  const token = generateToken({ id: 'someone', email: 'someone@example.test', tokenVersion: 0 });

  it('needs a sign-in', async () => {
    await request(server()).get(path).expect(401);
  });

  it.each(Object.values(UserRole))('answers only an administrator: %s', async (role) => {
    mockRole = role;
    jest.clearAllMocks();
    await request(server())
      .get(path)
      .set('Authorization', 'Bearer ' + token)
      .expect(role === 'ADMIN' ? 200 : 403);
    if (role !== 'ADMIN') expect(mockGames.count).not.toHaveBeenCalled();
  });
});
