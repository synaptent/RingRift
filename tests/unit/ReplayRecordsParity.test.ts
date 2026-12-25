/**
 * RED -> GREEN parity & integrity tests for Wave 28 server replay/record services:
 * - src/server/services/hostedHistory.ts
 * - src/server/services/GameRecordRepository.ts
 * - src/server/services/verifiedSelfPlayRecord.ts
 * - src/server/services/checkpointHash.ts
 */

import {
  verifyHostedHistory,
  HostedHistoryConflict,
} from '../../src/server/services/hostedHistory';
import { GameRecordRepository } from '../../src/server/services/GameRecordRepository';
import { verifiedSelfPlayRecord } from '../../src/server/services/verifiedSelfPlayRecord';
import { matchesCheckpoint, type CheckpointHash } from '../../src/server/services/checkpointHash';
import { getDatabaseClient } from '../../src/server/database/connection';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import { legacyCheckpointHash } from '../../src/shared/engine/core';
import type { GameState, Player, TimeControl } from '../../src/shared/types/game';
import type { SelfPlayGameDetail } from '../../src/server/services/SelfPlayGameService';
import type { Move as PrismaMove } from '@prisma/client';

jest.mock('../../src/server/database/connection');
jest.mock('../../src/server/utils/logger');
jest.mock('../../src/shared/engine/aggregates/VictoryAggregate', () => {
  const actual = jest.requireActual('../../src/shared/engine/aggregates/VictoryAggregate');
  return { ...actual, evaluateVictory: jest.fn(actual.evaluateVictory) };
});
jest.mock('../../src/shared/engine/replayHelpers', () => {
  const actual = jest.requireActual('../../src/shared/engine/replayHelpers');
  return { ...actual, reconstructStateAtMove: jest.fn(actual.reconstructStateAtMove) };
});

function make2pState(): GameState {
  const players: Player[] = [1, 2].map((n) => ({
    id: `p${n}`,
    username: `P${n}`,
    type: 'ai',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  const tc: TimeControl = { initialTime: 600, increment: 0, type: 'rapid' };
  return createInitialGameState('w28-g', 'square8', players, tc, false, 123, {
    swapRuleEnabled: false,
  });
}

describe('Wave 28: hostedHistory, GameRecordRepository, verifiedSelfPlayRecord, checkpointHash', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('hostedHistory', () => {
    it('accepts valid draw with winner: null and rejects decisive outcome with winner: null', async () => {
      const drawGame = {
        status: 'completed',
        outcome: 'draw',
        winnerId: null,
        maxPlayers: 2,
        player1Id: 'u1',
        player2Id: 'u2',
        player3Id: null,
        player4Id: null,
        finalState: { winner: null },
        gameState: {
          result: { reason: 'draw', winner: null },
        },
      };
      await expect(verifyHostedHistory(drawGame, [])).resolves.toBeUndefined();

      // Decisive outcome with winner: null must throw HostedHistoryConflict
      const badDecisive = {
        ...drawGame,
        outcome: 'ring_elimination',
        gameState: { result: { reason: 'ring_elimination', winner: null } },
      };
      await expect(verifyHostedHistory(badDecisive, [])).rejects.toThrow(HostedHistoryConflict);
    });

    it('wraps malformed JSON moveData in HostedHistoryConflict instead of leaking SyntaxError', async () => {
      const game = {
        status: 'active',
        maxPlayers: 2,
        player1Id: 'u1',
        player2Id: 'u2',
        player3Id: null,
        player4Id: null,
        gameState: {
          _checkpoint: 1,
          _stateHash: 'abc',
        },
      };
      const badRow = {
        id: 'm1',
        gameId: 'g1',
        playerId: 'u1',
        moveNumber: 1,
        moveType: 'place_ring',
        timestamp: new Date(0),
        position: '{}',
        moveData: '{not-valid-json',
      } as unknown as PrismaMove;

      await expect(verifyHostedHistory(game, [badRow])).rejects.toThrow(HostedHistoryConflict);
    });
  });

  describe('GameRecordRepository', () => {
    it('rejects negative/non-integer limit and offset in listGameRecords and exportAsJsonl', async () => {
      const mockDb = {
        game: {
          findMany: jest.fn().mockResolvedValue([]),
        },
      };
      (getDatabaseClient as jest.Mock).mockReturnValue(mockDb);
      const repo = new GameRecordRepository();

      await expect(repo.listGameRecords({ limit: -1 })).rejects.toThrow(RangeError);
      await expect(repo.listGameRecords({ offset: -5 })).rejects.toThrow(RangeError);
      await expect(repo.listGameRecords({ limit: 1.5 })).rejects.toThrow(RangeError);
      await expect(repo.exportAsJsonl({ limit: -1 }).next()).rejects.toThrow(RangeError);
      await expect(repo.exportHumanVsAiGamesAsJsonl({ offset: -1 }).next()).rejects.toThrow(
        RangeError
      );
      expect(mockDb.game.findMany).not.toHaveBeenCalled();
    });

    it('clamps negative durationMs to 0 in listGameRecords summary', async () => {
      const mockDb = {
        game: {
          findMany: jest.fn().mockResolvedValue([
            {
              id: 'g-skew',
              boardType: 'square8',
              maxPlayers: 2,
              status: 'completed',
              outcome: 'ring_elimination',
              winnerId: 'u1',
              player1Id: 'u1',
              player2Id: 'u2',
              player3Id: null,
              player4Id: null,
              startedAt: new Date(5000),
              createdAt: new Date(5000),
              endedAt: new Date(2000), // clock skew: endedAt < startedAt
              gameState: {},
              finalState: {},
              recordMetadata: { source: 'online_game' },
              _count: { moves: 10 },
              moves: [],
            },
          ]),
        },
      };
      (getDatabaseClient as jest.Mock).mockReturnValue(mockDb);
      const repo = new GameRecordRepository();
      const summaries = await repo.listGameRecords({ limit: 10 });
      expect(summaries[0].totalDurationMs).toBe(0);
    });
  });

  describe('verifiedSelfPlayRecord', () => {
    it('accepts undefined durationMs (falling back to elapsed) and clones rulesOptions', () => {
      const state = make2pState();
      state.gameStatus = 'completed';
      state.currentPhase = 'game_over';
      state.winner = 1;
      state.players[0].eliminatedRings = 18;
      state.totalRingsEliminated = 18;
      state.moveHistory = [
        {
          id: 'm1',
          type: 'place_ring',
          player: 1,
          to: { x: 0, y: 0 },
          timestamp: new Date(1000),
          thinkTime: 0,
          moveNumber: 1,
        },
      ];

      (evaluateVictory as jest.Mock).mockReturnValueOnce({
        isGameOver: true,
        winner: 1,
        reason: 'ring_elimination',
      });
      (reconstructStateAtMove as jest.Mock).mockReturnValueOnce(state);

      const detail = {
        gameId: 'sp-1',
        boardType: 'square8',
        numPlayers: 2,
        winner: 1,
        terminationReason: 'ring_elimination',
        totalMoves: 1,
        createdAt: new Date(1000).toISOString(),
        completedAt: new Date(2500).toISOString(),
        durationMs: undefined as unknown as number | null,
        initialState: {},
        moves: [{}],
        players: [
          { playerNumber: 1, playerType: 'ai', finalEliminatedRings: 18, finalTerritorySpaces: 0 },
          { playerNumber: 2, playerType: 'ai', finalEliminatedRings: 0, finalTerritorySpaces: 0 },
        ],
      } as unknown as SelfPlayGameDetail;

      const record = verifiedSelfPlayRecord(detail, state);
      expect(record.totalDurationMs).toBe(1500);
      // Mutating state.rulesOptions afterwards must not mutate record.rulesOptions
      if (state.rulesOptions) state.rulesOptions.swapRuleEnabled = true;
      expect(record.rulesOptions?.swapRuleEnabled).toBe(false);
    });
  });

  describe('checkpointHash', () => {
    it('returns false for null saved snapshot and rejects prototype-inherited rings in legacy stacks', () => {
      const state = make2pState();
      state.board.stacks.set('0,0', {
        position: { x: 0, y: 0 },
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });

      expect(matchesCheckpoint(null as unknown as CheckpointHash, state)).toBe(false);

      const legacyHash = legacyCheckpointHash(state);
      const spoofedStack = Object.create({ rings: [1] });
      const spoofed: CheckpointHash = {
        _stateHash: legacyHash,
        board: { stacks: [['0,0', spoofedStack]] },
      };
      expect(matchesCheckpoint(spoofed, state)).toBe(false);
    });
  });
});
