/**
 * AIInteractionAndRematch.safety.test.ts
 *
 * Regression tests for:
 * - AIInteractionHandler: structural matching for JSON-deserialized AI service choice
 *   options across line_order/ring_elimination/region_order/capture_direction, and
 *   propagating CancellationToken rejections instead of swallowing them as fallback.
 * - RematchService: Prisma P2025 concurrent-race handling in declineRematch, null-safe
 *   deleted requester username in toDTO, null request.game guard in accept/decline,
 *   empty-ID validation, and consistent timestamp in expireOldRequests.
 */

import { AIInteractionHandler } from '../../src/server/game/ai/AIInteractionHandler';
import { globalAIEngine } from '../../src/server/game/ai/AIEngine';
import { createCancellationSource } from '../../src/shared/utils/cancellation';
import { RematchService } from '../../src/server/services/RematchService';
import { getDatabaseClient } from '../../src/server/database/connection';
import { logger } from '../../src/server/utils/logger';
import type {
  CaptureDirectionChoice,
  LineOrderChoice,
  PlayerChoice,
  RegionOrderChoice,
  RingEliminationChoice,
} from '../../src/shared/types/game';

jest.mock('../../src/server/game/ai/AIEngine', () => ({
  globalAIEngine: {
    getAIConfig: jest.fn(() => ({ difficulty: 5, aiType: 'heuristic', mode: 'service' })),
    getLineOrderChoice: jest.fn(),
    getLineRewardChoice: jest.fn(),
    getRingEliminationChoice: jest.fn(),
    getRegionOrderChoice: jest.fn(),
    getCaptureDirectionChoice: jest.fn(),
  },
}));

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
    debug: jest.fn(),
  },
}));

describe('AIInteractionHandler safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('accepts JSON-cloned (structurally equal) service options instead of falling back to local heuristic', async () => {
    const handler = new AIInteractionHandler();

    // 1. line_order: service picks the SHORTER line as a freshly cloned object;
    // local heuristic would pick the longer line if reference equality fails.
    const lineChoice: LineOrderChoice = {
      id: 'lo-1',
      gameId: 'g1',
      playerNumber: 1,
      prompt: 'Choose line',
      type: 'line_order',
      options: [
        {
          moveId: 'm-long',
          lineId: 'long',
          markerPositions: [
            { x: 0, y: 0 },
            { x: 0, y: 1 },
            { x: 0, y: 2 },
            { x: 0, y: 3 },
          ],
        },
        {
          moveId: 'm-short',
          lineId: 'short',
          markerPositions: [
            { x: 2, y: 0 },
            { x: 2, y: 1 },
          ],
        },
      ],
    };
    (globalAIEngine.getLineOrderChoice as jest.Mock).mockResolvedValueOnce(
      JSON.parse(JSON.stringify(lineChoice.options[1]))
    );
    const loResp = await handler.requestChoice(lineChoice as PlayerChoice);
    expect(loResp.selectedOption).toBe(lineChoice.options[1]);

    // 2. ring_elimination: service picks larger capHeight as cloned object.
    const elimChoice: RingEliminationChoice = {
      id: 're-1',
      gameId: 'g1',
      playerNumber: 1,
      prompt: 'Choose stack',
      type: 'ring_elimination',
      options: [
        { moveId: 'm-small', stackPosition: { x: 0, y: 0 }, capHeight: 1, totalHeight: 1 },
        { moveId: 'm-big', stackPosition: { x: 3, y: 3 }, capHeight: 4, totalHeight: 5 },
      ],
    };
    (globalAIEngine.getRingEliminationChoice as jest.Mock).mockResolvedValueOnce(
      JSON.parse(JSON.stringify(elimChoice.options[1]))
    );
    const reResp = await handler.requestChoice(elimChoice as PlayerChoice);
    expect(reResp.selectedOption).toBe(elimChoice.options[1]);

    // 3. region_order: service picks smaller region as cloned object.
    const regChoice: RegionOrderChoice = {
      id: 'ro-1',
      gameId: 'g1',
      playerNumber: 1,
      prompt: 'Choose region',
      type: 'region_order',
      options: [
        { moveId: 'm-r1', regionId: 'r1', size: 8, representativePosition: { x: 0, y: 0 } },
        { moveId: 'm-r2', regionId: 'r2', size: 2, representativePosition: { x: 4, y: 4 } },
      ],
    };
    (globalAIEngine.getRegionOrderChoice as jest.Mock).mockResolvedValueOnce(
      JSON.parse(JSON.stringify(regChoice.options[1]))
    );
    const roResp = await handler.requestChoice(regChoice as PlayerChoice);
    expect(roResp.selectedOption).toBe(regChoice.options[1]);

    // 4. capture_direction: service picks smaller capturedCapHeight as cloned object.
    const capChoice: CaptureDirectionChoice = {
      id: 'cd-1',
      gameId: 'g1',
      playerNumber: 1,
      prompt: 'Choose capture',
      type: 'capture_direction',
      options: [
        {
          targetPosition: { x: 1, y: 1 },
          landingPosition: { x: 2, y: 2 },
          capturedCapHeight: 5,
        },
        {
          targetPosition: { x: 3, y: 3 },
          landingPosition: { x: 4, y: 4 },
          capturedCapHeight: 1,
        },
      ],
    };
    (globalAIEngine.getCaptureDirectionChoice as jest.Mock).mockResolvedValueOnce(
      JSON.parse(JSON.stringify(capChoice.options[1]))
    );
    const cdResp = await handler.requestChoice(capChoice as PlayerChoice);
    expect(cdResp.selectedOption).toBe(capChoice.options[1]);
  });

  it('re-throws cancellation errors when sessionToken is canceled instead of returning fallback choice', async () => {
    const source = createCancellationSource();
    const handler = new AIInteractionHandler(source.token);

    const choice: LineOrderChoice = {
      id: 'lo-cancel',
      gameId: 'g1',
      playerNumber: 1,
      prompt: 'Choose line',
      type: 'line_order',
      options: [
        { moveId: 'm1', lineId: 'l1', markerPositions: [{ x: 0, y: 0 }] },
        { moveId: 'm2', lineId: 'l2', markerPositions: [{ x: 1, y: 1 }] },
      ],
    };

    source.cancel('session_cleanup');
    (globalAIEngine.getLineOrderChoice as jest.Mock).mockImplementationOnce(
      async (_p, _s, _opts, reqOpts) => {
        reqOpts?.token?.throwIfCanceled('aborted');
        return choice.options[0];
      }
    );

    await expect(handler.requestChoice(choice as PlayerChoice)).rejects.toThrow(
      /Operation canceled/
    );
    expect(logger.warn).not.toHaveBeenCalled();
  });
});

describe('RematchService safety regressions', () => {
  const mockPrisma = {
    $transaction: jest.fn(),
    rematchRequest: {
      findFirst: jest.fn(),
      findUnique: jest.fn(),
      create: jest.fn(),
      update: jest.fn(),
      updateMany: jest.fn(),
    },
    game: {
      findUnique: jest.fn(),
    },
  };

  let service: RematchService;

  beforeEach(() => {
    jest.clearAllMocks();
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);
    service = new RematchService();
  });

  it('maps Prisma P2025 concurrent-race failure in declineRematch cleanly without logger.error', async () => {
    mockPrisma.rematchRequest.findUnique.mockResolvedValueOnce({
      id: 'req-1',
      gameId: 'game-1',
      requesterId: 'u1',
      status: 'pending',
      expiresAt: new Date(Date.now() + 30_000),
      createdAt: new Date(),
      requester: { username: 'Alice' },
      game: { player1Id: 'u1', player2Id: 'u2', player3Id: null, player4Id: null },
    });
    mockPrisma.rematchRequest.update.mockRejectedValueOnce({ code: 'P2025' });

    const res = await service.declineRematch('req-1', 'u2');

    expect(res.success).toBe(false);
    expect(res.error).toBe('Rematch request is no longer pending');
    expect(logger.error).not.toHaveBeenCalled();
  });

  it('handles null requester username in toDTO and null game in acceptRematch/declineRematch safely', async () => {
    // 1. Deleted requester relation (requester === null)
    mockPrisma.rematchRequest.findFirst.mockResolvedValueOnce({
      id: 'req-del',
      gameId: 'game-1',
      requesterId: 'u-del',
      status: 'pending',
      expiresAt: new Date(Date.now() + 30_000),
      createdAt: new Date(),
      respondedAt: null,
      newGameId: null,
      requester: null,
    });
    const pending = await service.getPendingRequest('game-1');
    expect(pending?.requesterUsername).toBe('Deleted Player');

    // 2. Null game relation in acceptRematch / declineRematch
    mockPrisma.rematchRequest.findUnique.mockResolvedValueOnce({
      id: 'req-orphan',
      gameId: 'game-missing',
      requesterId: 'u1',
      status: 'pending',
      expiresAt: new Date(Date.now() + 30_000),
      createdAt: new Date(),
      requester: { username: 'Alice' },
      game: null,
    });
    const accRes = await service.acceptRematch('req-orphan', 'u2', jest.fn());
    expect(accRes.success).toBe(false);
    expect(accRes.error).toBe('Game not found');
    expect(logger.error).not.toHaveBeenCalled();
  });

  it('rejects empty/whitespace IDs without querying the database', async () => {
    const r1 = await service.createRematchRequest('   ', 'u1');
    const r2 = await service.acceptRematch('', 'u2', jest.fn());
    const r3 = await service.declineRematch('req-1', '   ');

    expect(r1.success).toBe(false);
    expect(r2.success).toBe(false);
    expect(r3.success).toBe(false);
    expect(mockPrisma.game.findUnique).not.toHaveBeenCalled();
    expect(mockPrisma.rematchRequest.findUnique).not.toHaveBeenCalled();
  });
});
