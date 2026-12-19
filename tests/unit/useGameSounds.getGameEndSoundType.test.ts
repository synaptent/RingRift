import { getGameEndSoundType } from '../../src/client/hooks/useGameSounds';
import type { GameResult } from '../../src/shared/types/game';

const finalScore: GameResult['finalScore'] = {
  ringsEliminated: { 1: 0, 2: 0 },
  territorySpaces: { 1: 0, 2: 0 },
  ringsRemaining: { 1: 0, 2: 0 },
};

function result(reason: GameResult['reason'], winner?: GameResult['winner']): GameResult {
  return winner === undefined ? { reason, finalScore } : { reason, winner, finalScore };
}

describe('getGameEndSoundType', () => {
  describe('draw reason', () => {
    it('returns draw when the reason is draw and there is no winner', () => {
      expect(getGameEndSoundType(result('draw'), 1)).toBe('draw');
    });

    it('returns draw when the reason is draw even though a winner is set', () => {
      expect(getGameEndSoundType(result('draw', 1), 1)).toBe('draw');
      expect(getGameEndSoundType(result('draw', 2), 1)).toBe('draw');
    });

    it('returns draw for a viewer with no player number', () => {
      expect(getGameEndSoundType(result('draw'))).toBe('draw');
    });
  });

  describe('no winner', () => {
    it.each([
      'ring_elimination',
      'territory_control',
      'last_player_standing',
      'timeout',
      'resignation',
      'abandonment',
      'game_completed',
    ] as const)('returns null for reason %s with no winner', (reason) => {
      expect(getGameEndSoundType(result(reason), 1)).toBeNull();
    });

    it('returns null with no winner and no player number', () => {
      expect(getGameEndSoundType(result('game_completed'))).toBeNull();
    });

    it('returns null when the winner is 0', () => {
      expect(getGameEndSoundType(result('ring_elimination', 0), 1)).toBeNull();
    });

    it('returns null when the winner is null (type forces a cast)', () => {
      // GameResult.winner is `number | undefined`; null is not allowed by the
      // type, so the cast is needed to pin the runtime behaviour.
      const nullWinner = { reason: 'timeout', winner: null, finalScore } as unknown as GameResult;
      expect(getGameEndSoundType(nullWinner, 1)).toBeNull();
    });
  });

  describe('known player number', () => {
    it('returns victory when the winner is my player number', () => {
      expect(getGameEndSoundType(result('ring_elimination', 1), 1)).toBe('victory');
      expect(getGameEndSoundType(result('territory_control', 2), 2)).toBe('victory');
    });

    it('returns defeat when the winner is a different player', () => {
      expect(getGameEndSoundType(result('ring_elimination', 2), 1)).toBe('defeat');
      expect(getGameEndSoundType(result('last_player_standing', 1), 2)).toBe('defeat');
    });

    it('treats player number 0 as known: a winner of 1 is a defeat, not victory', () => {
      expect(getGameEndSoundType(result('ring_elimination', 1), 0)).toBe('defeat');
    });
  });

  describe('unknown player number', () => {
    it('returns victory for a spectator when there is a winner', () => {
      expect(getGameEndSoundType(result('ring_elimination', 1))).toBe('victory');
      expect(getGameEndSoundType(result('resignation', 2), undefined)).toBe('victory');
    });
  });
});
