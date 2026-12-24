import { computeAchievements } from '../../../src/client/utils/achievements';
import type { User } from '../../../src/shared/types/user';
import type { GameSummary } from '../../../src/client/services/api';

describe('achievements edge cases', () => {
  const baseUser: User = {
    id: 'user-1',
    username: 'Alice',
    email: 'alice@example.com',
    role: 'USER',
    rating: 1200,
    gamesPlayed: 0,
    gamesWon: 0,
    createdAt: new Date('2026-01-01T00:00:00Z'),
  };

  it('does not unlock multiplayer_win when both user.id and winnerId are missing/empty', () => {
    const noIdUser = { ...baseUser, id: '' };
    const unownedGame = {
      id: 'g1',
      boardType: 'square8',
      maxPlayers: 4,
      winnerId: '',
    } as unknown as GameSummary;

    const unlocked = computeAchievements(noIdUser, [unownedGame]).map((a) => a.id);
    expect(unlocked).not.toContain('multiplayer_win');
  });

  it('unlocks multiplayer_win when a 4-player GameSummary uses numPlayers or playerCount instead of maxPlayers', () => {
    const fourPlayerSummary = {
      id: 'g4',
      boardType: 'square8',
      numPlayers: 4,
      playerCount: 4,
      winnerId: 'user-1',
    } as unknown as GameSummary;

    const unlocked = computeAchievements(baseUser, [fourPlayerSummary]).map((a) => a.id);
    expect(unlocked).toContain('multiplayer_win');
  });

  it('guards non-finite rating, gamesPlayed, and gamesWon values against falsely unlocking achievements', () => {
    const corruptedUser = {
      ...baseUser,
      rating: Number.POSITIVE_INFINITY,
      gamesPlayed: Number.POSITIVE_INFINITY,
      gamesWon: Number.POSITIVE_INFINITY,
    };

    const unlocked = computeAchievements(corruptedUser, []).map((a) => a.id);
    expect(unlocked).toEqual([]);
  });
});
