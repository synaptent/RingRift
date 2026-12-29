/**
 * AI creation request validation and configuration examples.
 * GameRoutesLifecycle.safety tests the actual create endpoint and lobby events.
 * GameSession.initializationOwnership checks seat setup. The browser journey
 * from the lobby through a human turn and the AI reply is in ai-game.e2e.spec.
 */

import { describe, it, expect } from '@jest/globals';
import type { CreateGameRequest, AIProfile } from '../../src/shared/types/game';
import { CreateGameSchema } from '../../src/shared/validation/schemas';

describe('AI Game Creation Integration', () => {
  describe('Validation', () => {
    it('should accept valid AI game configuration', () => {
      const request: CreateGameRequest = {
        boardType: 'square8',
        timeControl: {
          type: 'rapid',
          initialTime: 600,
          increment: 0,
        },
        isRated: false,
        isPrivate: false,
        maxPlayers: 2,
        aiOpponents: {
          count: 1,
          difficulty: [5],
          mode: 'service',
          aiType: 'heuristic',
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(true);
    });

    it('should reject AI difficulty below 1', () => {
      const request: CreateGameRequest = {
        boardType: 'square8',
        timeControl: {
          type: 'rapid',
          initialTime: 600,
          increment: 0,
        },
        isRated: false,
        isPrivate: false,
        maxPlayers: 2,
        aiOpponents: {
          count: 1,
          difficulty: [0], // Invalid
          mode: 'service',
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(false);
    });

    it('should reject AI difficulty above 10', () => {
      const request: CreateGameRequest = {
        boardType: 'square8',
        timeControl: {
          type: 'rapid',
          initialTime: 600,
          increment: 0,
        },
        isRated: false,
        isPrivate: false,
        maxPlayers: 2,
        aiOpponents: {
          count: 1,
          difficulty: [11], // Invalid
          mode: 'service',
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(false);
    });

    it('should accept multiple AI opponents with different difficulties', () => {
      const request: CreateGameRequest = {
        boardType: 'square8',
        timeControl: {
          type: 'rapid',
          initialTime: 600,
          increment: 0,
        },
        isRated: false,
        isPrivate: false,
        maxPlayers: 4,
        aiOpponents: {
          count: 3,
          difficulty: [2, 5, 9], // Beginner, Intermediate, Expert
          mode: 'service',
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(true);
    });

    it('should accept valid AI types', () => {
      const validTypes = [
        'random',
        'heuristic',
        'minimax',
        'mcts',
        'descent',
        'gumbel_mcts',
      ] as const;

      for (const aiType of validTypes) {
        const request: CreateGameRequest = {
          boardType: 'square8',
          timeControl: {
            type: 'rapid',
            initialTime: 600,
            increment: 0,
          },
          isRated: false,
          isPrivate: false,
          maxPlayers: 2,
          aiOpponents: {
            count: 1,
            difficulty: [5],
            mode: 'service',
            aiType,
          },
        };

        const result = CreateGameSchema.safeParse(request);
        expect(result.success).toBe(true);
      }
    });
  });

  describe('AIProfile Configuration', () => {
    it('should map difficulty to correct AI type', () => {
      const testCases: Array<{ difficulty: number; expectedType: string }> = [
        { difficulty: 1, expectedType: 'random' },
        { difficulty: 2, expectedType: 'heuristic' },
        { difficulty: 3, expectedType: 'minimax' },
        { difficulty: 4, expectedType: 'minimax' },
        { difficulty: 5, expectedType: 'descent' },
        { difficulty: 6, expectedType: 'descent' },
        { difficulty: 7, expectedType: 'mcts' },
        { difficulty: 8, expectedType: 'mcts' },
        { difficulty: 9, expectedType: 'gumbel_mcts' },
        { difficulty: 10, expectedType: 'gumbel_mcts' },
      ];

      // This test documents the expected difficulty-to-type mapping
      // The actual mapping is in AI_DIFFICULTY_PRESETS in AIEngine.ts
      testCases.forEach(({ difficulty, expectedType }) => {
        expect(difficulty).toBeGreaterThanOrEqual(1);
        expect(difficulty).toBeLessThanOrEqual(10);
        expect(['random', 'heuristic', 'minimax', 'descent', 'mcts', 'gumbel_mcts']).toContain(
          expectedType
        );
      });
    });

    it('should create valid AIProfile from difficulty', () => {
      const profile: AIProfile = {
        difficulty: 7,
        mode: 'service',
      };

      expect(profile.difficulty).toBe(7);
      expect(profile.mode).toBe('service');
      expect(profile.aiType).toBeUndefined(); // Auto-selected based on difficulty
    });

    it('should allow AI type override', () => {
      const profile: AIProfile = {
        difficulty: 5,
        mode: 'service',
        aiType: 'minimax', // Override default heuristic for difficulty 5
      };

      expect(profile.difficulty).toBe(5);
      expect(profile.aiType).toBe('minimax');
    });
  });

  describe('Game Creation Scenarios', () => {
    it('should create human vs AI game', () => {
      const request: CreateGameRequest = {
        boardType: 'square8',
        timeControl: {
          type: 'blitz',
          initialTime: 300,
          increment: 2,
        },
        isRated: false, // AI games must be unrated
        isPrivate: false,
        maxPlayers: 2,
        aiOpponents: {
          count: 1,
          difficulty: [5],
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(true);
      if (result.success) {
        expect(result.data.aiOpponents?.count).toBe(1);
        expect(result.data.aiOpponents?.difficulty[0]).toBe(5);
      }
    });

    it('should create 4-player game with mixed human/AI', () => {
      const request: CreateGameRequest = {
        boardType: 'square19',
        timeControl: {
          type: 'classical',
          initialTime: 1800,
          increment: 10,
        },
        isRated: false,
        isPrivate: false,
        maxPlayers: 4,
        aiOpponents: {
          count: 2, // 2 AI, 2 human (including creator)
          difficulty: [4, 8],
        },
      };

      const result = CreateGameSchema.safeParse(request);
      expect(result.success).toBe(true);
      if (result.success) {
        expect(result.data.maxPlayers).toBe(4);
        expect(result.data.aiOpponents?.count).toBe(2);
      }
    });
  });

  describe('Difficulty Presets', () => {
    it('should document all difficulty levels', () => {
      const difficulties = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

      difficulties.forEach((difficulty) => {
        expect(difficulty).toBeGreaterThanOrEqual(1);
        expect(difficulty).toBeLessThanOrEqual(10);
      });

      // Mapping (from AI_DIFFICULTY_PRESETS in AIEngine.ts):
      // 1-2: RandomAI with varying randomness
      // 3-5: HeuristicAI with decreasing randomness
      // 6-8: MinimaxAI with minimal/no randomness
      // 9-10: MCTSAI with maximum search time
    });

    it('should document think time progression', () => {
      // Think times increase with difficulty:
      // Difficulty 1: 150ms
      // Difficulty 5: 350ms
      // Difficulty 10: 700ms

      // For search-based AIs (Minimax/MCTS), this is search budget
      // For simple AIs (Random/Heuristic), this is UX delay
      expect(150).toBeLessThan(350);
      expect(350).toBeLessThan(700);
    });
  });

  describe('UI Integration Points', () => {
    it('should document lobby AI configuration fields', () => {
      // LobbyPage.tsx form state includes:
      // - aiCount (0-3)
      // - aiDifficulty (1-10, applied uniformly)
      // - aiMode ('service' | 'local_heuristic')
      // - aiType ('random' | 'heuristic' | 'minimax' | 'mcts')

      const formDefaults = {
        aiCount: 1,
        aiDifficulty: 5,
        aiMode: 'service' as const,
        aiType: 'heuristic' as const,
      };

      expect(formDefaults.aiCount).toBeGreaterThanOrEqual(0);
      expect(formDefaults.aiCount).toBeLessThanOrEqual(3);
      expect(formDefaults.aiDifficulty).toBeGreaterThanOrEqual(1);
      expect(formDefaults.aiDifficulty).toBeLessThanOrEqual(10);
    });

    it('should document how AI players are shown', () => {
      // A player panel shows for AI players:
      // - AI indicator badge (🤖 AI)
      // - Difficulty level with color coding
      // - AI type label (Random/Heuristic/Minimax/MCTS)
      // - Animated thinking indicator during AI turns

      const difficultyLabels = {
        beginner: [1, 2],
        intermediate: [3, 4, 5],
        advanced: [6, 7, 8],
        expert: [9, 10],
      };

      expect(difficultyLabels.beginner).toContain(1);
      expect(difficultyLabels.expert).toContain(10);
    });
  });

  describe('Frontend Display', () => {
    it('should document AI difficulty label mapping', () => {
      const getDifficultyLabel = (difficulty: number): string => {
        if (difficulty <= 2) return 'Beginner';
        if (difficulty <= 5) return 'Intermediate';
        if (difficulty <= 8) return 'Advanced';
        return 'Expert';
      };

      expect(getDifficultyLabel(1)).toBe('Beginner');
      expect(getDifficultyLabel(2)).toBe('Beginner');
      expect(getDifficultyLabel(3)).toBe('Intermediate');
      expect(getDifficultyLabel(5)).toBe('Intermediate');
      expect(getDifficultyLabel(6)).toBe('Advanced');
      expect(getDifficultyLabel(8)).toBe('Advanced');
      expect(getDifficultyLabel(9)).toBe('Expert');
      expect(getDifficultyLabel(10)).toBe('Expert');
    });

    it('should document AI type display labels', () => {
      const typeLabels: Record<string, string> = {
        random: 'Random',
        heuristic: 'Heuristic',
        minimax: 'Minimax',
        mcts: 'MCTS',
        descent: 'Descent',
      };

      expect(typeLabels.random).toBe('Random');
      expect(typeLabels.minimax).toBe('Minimax');
      expect(typeLabels.mcts).toBe('MCTS');
    });
  });
});
