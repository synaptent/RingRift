import {
  sandboxReplayOpponents,
  sandboxReplayPlayer,
} from '../../../src/client/sandbox/sandboxReplayPlayers';
import { createTestPlayer } from '../../utils/fixtures';

describe('sandboxReplayPlayer', () => {
  it('describes a human seat with only the seat number and type', () => {
    const result = sandboxReplayPlayer(createTestPlayer(2, { aiDifficulty: 7 }));
    expect(result).toEqual({ playerNumber: 2, playerType: 'human' });
    expect(Object.keys(result)).toEqual(['playerNumber', 'playerType']);
  });

  describe('AI seat in local heuristic mode', () => {
    const player = createTestPlayer(3, {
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

    it('names no requested level for the practice opponent, which has none', () => {
      const result = sandboxReplayPlayer({ ...player, username: 'Best of two' });
      expect(result).toMatchObject({ aiMode: 'local_heuristic', localAfterMove: 12 });
      expect(result).not.toHaveProperty('requestedDifficulty');
    });

    it('does not report aiDifficulty or aiType', () => {
      const result = sandboxReplayPlayer(player);
      expect(result).not.toHaveProperty('aiDifficulty');
      expect(result).not.toHaveProperty('aiType');
    });

    it('keeps localAfterMove of zero (pregame choice)', () => {
      const result = sandboxReplayPlayer(
        createTestPlayer(1, {
          type: 'ai',
          aiProfile: { difficulty: 4, mode: 'local_heuristic', localAfterMove: 0 },
        })
      );
      expect(result).toMatchObject({ localAfterMove: 0, requestedDifficulty: 4 });
    });

    it('leaves localAfterMove undefined when absent', () => {
      const result = sandboxReplayPlayer(
        createTestPlayer(1, { type: 'ai', aiProfile: { difficulty: 4, mode: 'local_heuristic' } })
      );
      expect((result as { localAfterMove?: number }).localAfterMove).toBeUndefined();
    });
  });

  describe('AI seat in service mode', () => {
    it('reports aiMode, aiDifficulty and aiType, and none of the local-only fields', () => {
      const result = sandboxReplayPlayer(
        createTestPlayer(1, {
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
        createTestPlayer(1, { type: 'ai', aiDifficulty: 3, aiProfile: { difficulty: 9 } })
      );
      expect(result).toMatchObject({ aiDifficulty: 9, aiMode: undefined, aiType: undefined });
    });

    it('falls back to the legacy aiDifficulty when there is no profile', () => {
      const result = sandboxReplayPlayer(createTestPlayer(4, { type: 'ai', aiDifficulty: 3 }));
      expect(result).toEqual({
        playerNumber: 4,
        playerType: 'ai',
        aiMode: undefined,
        aiDifficulty: 3,
        aiType: undefined,
      });
    });

    it('reports undefined difficulty when neither source is set', () => {
      const result = sandboxReplayPlayer(createTestPlayer(1, { type: 'ai' }));
      expect((result as { aiDifficulty?: number }).aiDifficulty).toBeUndefined();
    });

    it('also prefers the profile difficulty over legacy aiDifficulty in local mode', () => {
      const result = sandboxReplayPlayer(
        createTestPlayer(1, {
          type: 'ai',
          aiDifficulty: 2,
          aiProfile: { difficulty: 5, mode: 'local_heuristic' },
        })
      );
      expect(result).toMatchObject({ requestedDifficulty: 5 });
    });
  });
});

describe('sandboxReplayOpponents', () => {
  const human = createTestPlayer(1);
  const service = createTestPlayer(2, { type: 'ai', aiDifficulty: 5 });
  const local = createTestPlayer(3, {
    type: 'ai',
    aiProfile: { mode: 'local_heuristic', difficulty: 8, localAfterMove: 12 },
  });
  const game = { id: 'review', boardType: 'square8' as const, players: [human, service] };
  const entry = {
    timestamp: 1,
    gameId: game.id,
    boardType: game.boardType,
    numPlayers: 2,
    playerNumber: 2,
    requestedDifficulty: 5,
    source: 'service' as const,
    aiType: 'minimax',
    nnModelId: 'seat-two',
  };

  it('keeps the matching service decision for a single opponent', () => {
    expect(sandboxReplayOpponents(game, { 2: entry })).toEqual({
      opponent_type: 'minimax',
      engine_mode: 'minimax',
      opponent_model_id: 'seat-two',
      aiDiagnostics: entry,
    });
  });

  it.each([
    { gameId: 'previous' },
    { playerNumber: 3 },
    { numPlayers: 3 },
    { requestedDifficulty: 8 },
    { boardType: 'hex8' as const },
    { source: 'mismatch' as const },
  ])('ignores an unrelated decision %j', (change) => {
    expect(sandboxReplayOpponents(game, { 2: { ...entry, ...change } })).toEqual({
      opponent_type: 'unknown',
      engine_mode: 'human_vs_ai',
      opponent_model_id: null,
    });
  });

  it('does not apply a known model to a seat with no decision', () => {
    const third = createTestPlayer(3, { type: 'ai' });
    const result = sandboxReplayOpponents(
      { ...game, players: [human, service, third] },
      { 2: { ...entry, numPlayers: 3 } }
    );
    expect(result).toEqual({
      opponent_type: 'unknown',
      engine_mode: 'human_vs_ai',
      opponent_model_id: null,
    });
  });

  it('honors a switch in either seat order and discards old model claims', () => {
    const switched = { ...local, id: service.id, playerNumber: 2 };
    const decisions = { 2: { ...entry, numPlayers: 3 } };
    for (const players of [
      [human, service, local],
      [human, local, service],
    ]) {
      expect(sandboxReplayOpponents({ ...game, players }, decisions)).toEqual({
        opponent_type: 'mixed',
        engine_mode: 'mixed',
        opponent_model_id: null,
      });
    }
    expect(
      sandboxReplayOpponents({ ...game, players: [human, switched, local] }, decisions)
    ).toEqual({
      opponent_type: 'local_heuristic',
      engine_mode: 'local_heuristic',
      opponent_model_id: null,
    });
  });
});
