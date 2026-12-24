const mockChatFindMany = jest.fn();
const mockChatCreate = jest.fn();
const mockRematchFindFirst = jest.fn();

jest.mock('../../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    chatMessage: {
      findMany: mockChatFindMany,
      create: mockChatCreate,
    },
    rematchRequest: {
      findFirst: mockRematchFindFirst,
    },
  })),
}));

jest.mock('../../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), error: jest.fn(), warn: jest.fn(), debug: jest.fn() },
  httpLogger: { info: jest.fn(), error: jest.fn(), warn: jest.fn() },
  getRequestContext: jest.fn(() => ({})),
  withRequestContext: jest.fn((_req: unknown, meta: unknown) => meta),
}));

import { ChatPersistenceService } from '../../../src/server/services/ChatPersistenceService';
import { RematchService } from '../../../src/server/services/RematchService';

describe('Deleted account display-name normalization in chat and rematch DTOs', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('normalizes anonymized DeletedPlayer_<id> usernames to "Deleted Player" in chat history', async () => {
    const now = new Date('2026-12-24T12:00:00.000Z');
    mockChatFindMany.mockResolvedValueOnce([
      {
        id: 'msg-1',
        gameId: 'game-1',
        userId: 'user-deleted',
        message: 'gg',
        createdAt: now,
        user: { username: 'DeletedPlayer_ab12cd34' },
      },
      {
        id: 'msg-2',
        gameId: 'game-1',
        userId: 'user-active',
        message: 'well played',
        createdAt: new Date(now.getTime() + 1000),
        user: { username: 'Alice' },
      },
      {
        id: 'msg-3',
        gameId: 'game-1',
        userId: 'user-missing',
        message: 'hello',
        createdAt: new Date(now.getTime() + 2000),
        user: null,
      },
    ]);

    const service = new ChatPersistenceService();
    const messages = await service.getMessagesForGame('game-1');
    const byId = Object.fromEntries(messages.map((m) => [m.id, m.username]));

    expect(byId['msg-1']).toBe('Deleted Player');
    expect(byId['msg-2']).toBe('Alice');
    expect(byId['msg-3']).toBe('Unknown');
  });

  it('normalizes anonymized DeletedPlayer_<id> requester usernames to "Deleted Player" in rematch DTOs', async () => {
    const now = new Date('2026-12-24T12:00:00.000Z');
    mockRematchFindFirst.mockResolvedValueOnce({
      id: 'req-1',
      gameId: 'game-1',
      requesterId: 'user-deleted',
      status: 'pending',
      expiresAt: new Date(now.getTime() + 30_000),
      createdAt: now,
      respondedAt: null,
      newGameId: null,
      requester: { username: 'DeletedPlayer_ef56gh78' },
    });

    const service = new RematchService();
    const pending = await service.getPendingRequest('game-1');

    expect(pending).not.toBeNull();
    expect(pending?.requesterUsername).toBe('Deleted Player');
  });
});
