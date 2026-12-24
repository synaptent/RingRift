import { GamePersistenceService } from '../../src/server/services/GamePersistenceService';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import type { GameResult, GameState, Player } from '../../src/shared/types/game';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
  withTransaction: jest.fn(),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: {
    info: jest.fn(),
    debug: jest.fn(),
    warn: jest.fn(),
    error: jest.fn(),
  },
}));

jest.mock('../../src/server/services/RatingService', () => ({
  RatingService: {
    processGameResult: jest.fn(),
  },
}));

import { getDatabaseClient } from '../../src/server/database/connection';

function makeFinalState(players: Player[]): GameState {
  const base = createInitialGameState(
    'game-multi-human',
    'square8',
    players,
    { type: 'rapid', initialTime: 600, increment: 0 },
    false
  );
  return {
    ...base,
    gameStatus: 'completed',
    currentPhase: 'game_over',
  };
}

describe('GamePersistenceService.finishGame completedRecord multi-human+AI regression (RR21-1)', () => {
  let mockPrisma: {
    game: {
      findUnique: jest.Mock;
      update: jest.Mock;
    };
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockPrisma = {
      game: {
        findUnique: jest.fn(),
        update: jest.fn(async () => ({})),
      },
    };
    (getDatabaseClient as jest.Mock).mockReturnValue(mockPrisma);
  });

  it('omits single-human humanPlayer/humanWon metadata on 3P mixed multi-human+AI games instead of recording false humanWon when human seat 2 wins', async () => {
    mockPrisma.game.findUnique.mockResolvedValue({
      id: 'game-3p-mixed',
      isRated: false,
      status: 'active',
      winnerId: null,
      player1Id: 'human-1',
      player2Id: 'human-2',
      player3Id: null,
      player4Id: null,
      gameState: JSON.stringify({}),
      ratingJob: null,
    });

    const finalState = makeFinalState([
      {
        id: 'human-1',
        username: 'Alice',
        type: 'human',
        playerNumber: 1,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'human-2',
        username: 'Bob',
        type: 'human',
        playerNumber: 2,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'ai-3',
        username: 'Bot',
        type: 'ai',
        playerNumber: 3,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
        aiDifficulty: 5,
      },
    ]);

    const result: GameResult = {
      winner: 2,
      reason: 'ring_elimination',
      finalScore: {
        ringsEliminated: { 1: 0, 2: 18, 3: 0 },
        territorySpaces: { 1: 0, 2: 0, 3: 0 },
        ringsRemaining: { 1: 10, 2: 18, 3: 0 },
      },
    };

    await GamePersistenceService.finishGame('game-3p-mixed', 'human-2', finalState, result);

    expect(mockPrisma.game.update).toHaveBeenCalledTimes(1);
    const updateArg = mockPrisma.game.update.mock.calls[0][0];
    const recordMetadata = updateArg.data.recordMetadata as Record<string, unknown>;

    expect(recordMetadata.eligibleForTraining).toBe(false);
    // Fails on unpatched origin/main (d375d1ffe), which sets humanPlayer: 1 and humanWon: false
    // even though human seat 2 (Bob) won the game.
    expect(recordMetadata.humanPlayer).toBeUndefined();
    expect(recordMetadata.humanWon).toBeUndefined();
  });

  it('preserves humanPlayer and humanWon on standard 1-human vs AI games', async () => {
    mockPrisma.game.findUnique.mockResolvedValue({
      id: 'game-2p-ai',
      isRated: false,
      status: 'active',
      winnerId: null,
      player1Id: 'human-1',
      player2Id: null,
      player3Id: null,
      player4Id: null,
      gameState: JSON.stringify({}),
      ratingJob: null,
    });

    const finalState = makeFinalState([
      {
        id: 'human-1',
        username: 'Alice',
        type: 'human',
        playerNumber: 1,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'ai-2',
        username: 'Bot',
        type: 'ai',
        playerNumber: 2,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
        aiDifficulty: 5,
      },
    ]);

    const result: GameResult = {
      winner: 1,
      reason: 'ring_elimination',
      finalScore: {
        ringsEliminated: { 1: 18, 2: 0 },
        territorySpaces: { 1: 0, 2: 0 },
        ringsRemaining: { 1: 18, 2: 0 },
      },
    };

    await GamePersistenceService.finishGame('game-2p-ai', 'human-1', finalState, result);

    const updateArg = mockPrisma.game.update.mock.calls[0][0];
    const recordMetadata = updateArg.data.recordMetadata as Record<string, unknown>;

    expect(recordMetadata.source).toBe('human_vs_ai');
    expect(recordMetadata.eligibleForTraining).toBe(false);
    expect(recordMetadata.humanPlayer).toBe(1);
    expect(recordMetadata.humanWon).toBe(true);
    expect(recordMetadata.aiDifficulty).toBe(5);
  });
});
