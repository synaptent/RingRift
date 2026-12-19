import {
  ACHIEVEMENT_DEFS,
  RARITY_COLORS,
  RARITY_TEXT,
  computeAchievements,
} from '../../../src/client/utils/achievements';
import type { User } from '../../../src/shared/types/user';
import type { GameSummary } from '../../../src/client/services/api';
import type { BoardType } from '../../../src/shared/types/game';

function makeUser(overrides: Partial<User> = {}): User {
  return { id: 'u1', rating: 1200, gamesPlayed: 0, gamesWon: 0, ...overrides } as User;
}

function makeGame(overrides: Partial<GameSummary> = {}): GameSummary {
  return {
    id: 'g',
    boardType: 'square8',
    status: 'completed',
    playerCount: 2,
    maxPlayers: 2,
    createdAt: '2026-01-01T00:00:00Z',
    moveCount: 10,
    ...overrides,
  } as GameSummary;
}

const ids = (user: User, games: GameSummary[] = []) =>
  computeAchievements(user, games).map((a) => a.id);

describe('computeAchievements', () => {
  it('unlocks nothing for a new user with no history', () => {
    expect(computeAchievements(makeUser(), [])).toEqual([]);
  });

  it('returns only the public fields, in definition order', () => {
    const result = computeAchievements(makeUser({ gamesPlayed: 1, gamesWon: 1 }), []);
    expect(result).toEqual([
      { id: 'first_game', name: 'First Steps', description: 'Play your first game', icon: '🎮', rarity: 'common' },
      { id: 'first_win', name: 'First Victory', description: 'Win your first game', icon: '🏆', rarity: 'common' },
    ]);
  });

  it('has unique ids and a known rarity for every definition', () => {
    const all = ACHIEVEMENT_DEFS.map((d) => d.id);
    expect(new Set(all).size).toBe(all.length);
    for (const d of ACHIEVEMENT_DEFS) {
      expect(RARITY_COLORS[d.rarity]).toBeDefined();
      expect(RARITY_TEXT[d.rarity]).toBeDefined();
    }
  });

  describe.each([
    ['first_game', 'gamesPlayed', 1],
    ['ten_games', 'gamesPlayed', 10],
    ['fifty_games', 'gamesPlayed', 50],
    ['hundred_games', 'gamesPlayed', 100],
    ['five_hundred_games', 'gamesPlayed', 500],
    ['first_win', 'gamesWon', 1],
    ['five_wins', 'gamesWon', 5],
    ['twenty_wins', 'gamesWon', 20],
    ['fifty_wins', 'gamesWon', 50],
    ['rating_1500', 'rating', 1500],
    ['rating_2000', 'rating', 2000],
  ] as const)('%s', (id, field, threshold) => {
    // Keep the win rate low so win_rate_60 never interferes; it is not under test here.
    it(`is locked at ${threshold - 1}, unlocked at ${threshold} and ${threshold + 1}`, () => {
      expect(ids(makeUser({ [field]: threshold - 1 }))).not.toContain(id);
      expect(ids(makeUser({ [field]: threshold }))).toContain(id);
      expect(ids(makeUser({ [field]: threshold + 1 }))).toContain(id);
    });
  });

  describe('win_rate_60', () => {
    it('needs at least 10 games even with a perfect record', () => {
      expect(ids(makeUser({ gamesPlayed: 9, gamesWon: 9 }))).not.toContain('win_rate_60');
    });

    it('unlocks at exactly 10 games and exactly 60%', () => {
      expect(ids(makeUser({ gamesPlayed: 10, gamesWon: 6 }))).toContain('win_rate_60');
    });

    it('stays locked just under 60%', () => {
      expect(ids(makeUser({ gamesPlayed: 10, gamesWon: 5 }))).not.toContain('win_rate_60');
      expect(ids(makeUser({ gamesPlayed: 100, gamesWon: 59 }))).not.toContain('win_rate_60');
      expect(ids(makeUser({ gamesPlayed: 100, gamesWon: 60 }))).toContain('win_rate_60');
    });

    it('does not divide by zero with no games', () => {
      const user = makeUser({ gamesPlayed: 0, gamesWon: 0 });
      expect(() => computeAchievements(user, [])).not.toThrow();
      expect(ids(user)).not.toContain('win_rate_60');
    });

    it('is not affected by the game list, only by the profile counters', () => {
      expect(ids(makeUser({ gamesPlayed: 10, gamesWon: 10 }), [])).toContain('win_rate_60');
    });
  });

  describe('board_explorer', () => {
    const all: BoardType[] = ['square8', 'square19', 'hex8', 'hexagonal'];

    it('needs all four board types in the history', () => {
      const games = all.map((boardType, i) => makeGame({ id: `g${i}`, boardType }));
      expect(ids(makeUser(), games)).toContain('board_explorer');
    });

    it('stays locked when any one type is missing', () => {
      for (const missing of all) {
        const games = all
          .filter((t) => t !== missing)
          .map((boardType, i) => makeGame({ id: `g${i}`, boardType }));
        expect(ids(makeUser(), games)).not.toContain('board_explorer');
      }
    });

    it('is unaffected by repeats and by the profile counters', () => {
      const games = [...all, ...all, 'square8' as BoardType].map((boardType, i) =>
        makeGame({ id: `g${i}`, boardType })
      );
      expect(ids(makeUser({ gamesPlayed: 0 }), games)).toContain('board_explorer');
    });

    it('is locked for an empty history', () => {
      expect(ids(makeUser(), [])).not.toContain('board_explorer');
    });
  });

  describe('multiplayer_win', () => {
    it('unlocks on a win in a game with maxPlayers 4', () => {
      const games = [makeGame({ maxPlayers: 4, winnerId: 'u1' })];
      expect(ids(makeUser(), games)).toContain('multiplayer_win');
    });

    it('treats maxPlayers above 4 as qualifying and 3 as not', () => {
      expect(ids(makeUser(), [makeGame({ maxPlayers: 5, winnerId: 'u1' })])).toContain('multiplayer_win');
      expect(ids(makeUser(), [makeGame({ maxPlayers: 3, winnerId: 'u1' })])).not.toContain('multiplayer_win');
    });

    it('needs the winner to be this user', () => {
      expect(ids(makeUser(), [makeGame({ maxPlayers: 4, winnerId: 'someone-else' })])).not.toContain('multiplayer_win');
      expect(ids(makeUser(), [makeGame({ maxPlayers: 4, winnerId: null })])).not.toContain('multiplayer_win');
      expect(ids(makeUser(), [makeGame({ maxPlayers: 4 })])).not.toContain('multiplayer_win');
    });

    it('goes by maxPlayers, not by the number of seated players', () => {
      const games = [makeGame({ maxPlayers: 4, playerCount: 2, winnerId: 'u1' })];
      expect(ids(makeUser(), games)).toContain('multiplayer_win');
    });
  });

  it('unlocks every achievement for a maxed-out profile with a full history', () => {
    const user = makeUser({ rating: 2500, gamesPlayed: 600, gamesWon: 400 });
    const boards: BoardType[] = ['square8', 'square19', 'hex8', 'hexagonal'];
    const games = boards.map((boardType, i) =>
      makeGame({ id: `g${i}`, boardType, maxPlayers: 4, winnerId: 'u1' })
    );
    expect(ids(user, games)).toEqual(ACHIEVEMENT_DEFS.map((d) => d.id));
  });
});
