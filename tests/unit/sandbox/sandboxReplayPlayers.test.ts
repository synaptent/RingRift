import { sandboxReplayPlayer } from '../../../src/client/sandbox/sandboxReplayPlayers';
import type { Player } from '../../../src/shared/types/game';

function makePlayer(overrides: Partial<Player>): Player {
  return {
    id: 'p',
    username: 'p',
    type: 'human',
    playerNumber: 1,
    isReady: true,
    timeRemaining: 0,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
    ...overrides,
  };
}

describe('sandboxReplayPlayer', () => {
  it('describes a human seat with only the seat number and type', () => {
    const result = sandboxReplayPlayer(makePlayer({ playerNumber: 2, type: 'human', aiDifficulty: 7 }));
    expect(result).toEqual({ playerNumber: 2, playerType: 'human' });
    expect(Object.keys(result)).toEqual(['playerNumber', 'playerType']);
  });

  describe('AI seat in local heuristic mode', () => {
    const player = makePlayer({
      playerNumber: 3,
      type: 'ai',
      aiDifficulty: 2,
      aiProfile: { difficulty: 6, mode: 'local_heuristic', localAfterMove: 12, aiType: 'minimax' },
    });

    it('sets aiMode, requestedDifficulty and localAfterMove', () => {
      expect(sandboxReplayPlayer(player)).toEqual({
        playerNumber: 3,
        playerType: 'ai',
        aiMode: 'local_heuristic',
        requestedDifficulty: 6,
        localAfterMove: 12,
      });
    });

    it('does not report aiDifficulty or aiType', () => {
      const result = sandboxReplayPlayer(player);
      expect(result).not.toHaveProperty('aiDifficulty');
      expect(result).not.toHaveProperty('aiType');
    });

    it('keeps localAfterMove of zero (pregame choice)', () => {
      const result = sandboxReplayPlayer(
        makePlayer({ type: 'ai', aiProfile: { difficulty: 4, mode: 'local_heuristic', localAfterMove: 0 } })
      );
      expect(result).toMatchObject({ localAfterMove: 0, requestedDifficulty: 4 });
    });

    it('leaves localAfterMove undefined when absent', () => {
      const result = sandboxReplayPlayer(
        makePlayer({ type: 'ai', aiProfile: { difficulty: 4, mode: 'local_heuristic' } })
      );
      expect((result as { localAfterMove?: number }).localAfterMove).toBeUndefined();
    });
  });

  describe('AI seat in service mode', () => {
    it('reports aiMode, aiDifficulty and aiType, and none of the local-only fields', () => {
      const result = sandboxReplayPlayer(
        makePlayer({
          type: 'ai',
          aiProfile: { difficulty: 8, mode: 'service', aiType: 'mcts', localAfterMove: 5 },
        })
      );
      expect(result).toEqual({
        playerNumber: 1,
        playerType: 'ai',
        aiMode: 'service',
        aiDifficulty: 8,
        aiType: 'mcts',
      });
      expect(result).not.toHaveProperty('requestedDifficulty');
      expect(result).not.toHaveProperty('localAfterMove');
    });
  });

  describe('AI seat without a mode', () => {
    it('prefers aiProfile.difficulty over the legacy aiDifficulty', () => {
      const result = sandboxReplayPlayer(
        makePlayer({ type: 'ai', aiDifficulty: 3, aiProfile: { difficulty: 9 } })
      );
      expect(result).toMatchObject({ aiDifficulty: 9, aiMode: undefined, aiType: undefined });
    });

    it('falls back to the legacy aiDifficulty when there is no profile', () => {
      const result = sandboxReplayPlayer(makePlayer({ type: 'ai', playerNumber: 4, aiDifficulty: 3 }));
      expect(result).toEqual({
        playerNumber: 4,
        playerType: 'ai',
        aiMode: undefined,
        aiDifficulty: 3,
        aiType: undefined,
      });
    });

    it('reports undefined difficulty when neither source is set', () => {
      const result = sandboxReplayPlayer(makePlayer({ type: 'ai' }));
      expect((result as { aiDifficulty?: number }).aiDifficulty).toBeUndefined();
    });

    it('also prefers the profile difficulty over legacy aiDifficulty in local mode', () => {
      const result = sandboxReplayPlayer(
        makePlayer({ type: 'ai', aiDifficulty: 2, aiProfile: { difficulty: 5, mode: 'local_heuristic' } })
      );
      expect(result).toMatchObject({ requestedDifficulty: 5 });
    });
  });
});
