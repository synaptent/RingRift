import { ratedParticipants } from '../../src/server/services/ratingEligibility';
import type { GameResult, GameState } from '../../src/shared/types/game';

type Seats = Parameters<typeof ratedParticipants>[0];
type ResultArg = Pick<GameResult, 'reason' | 'winner'>;

const seats = (over: Partial<Seats> = {}): Seats => ({
  isRated: true,
  maxPlayers: 2,
  player1Id: 'a',
  player2Id: 'b',
  player3Id: null,
  player4Id: null,
  ...over,
});

const res = (reason: string, winner?: number | null): ResultArg =>
  ({ reason, winner }) as unknown as ResultArg;

type FakePlayer = { id: string; playerNumber: number; type: string };
const state = (players: FakePlayer[], isRated?: boolean): GameState =>
  ({ players, isRated }) as unknown as GameState;
const human = (id: string, playerNumber: number): FakePlayer => ({
  id,
  playerNumber,
  type: 'human',
});

describe('ratedParticipants', () => {
  describe('rejections', () => {
    it('rejects an unrated game row', () => {
      expect(ratedParticipants(seats({ isRated: false }), 'a', {})).toBeUndefined();
    });

    it('rejects when snapshot isRated is false', () => {
      expect(ratedParticipants(seats(), 'a', { isRated: false })).toBeUndefined();
    });

    it('rejects when final state isRated is false', () => {
      const fs = state([human('a', 1), human('b', 2)], false);
      expect(ratedParticipants(seats(), 'a', {}, undefined, fs)).toBeUndefined();
    });

    it('rejects when AI opponents are present', () => {
      expect(ratedParticipants(seats(), 'a', { aiOpponents: { count: 1 } })).toBeUndefined();
    });

    // NOTE: an aiOpponents object with no count is treated as "AI present" (count !== 0).
    it('rejects aiOpponents without a count', () => {
      expect(ratedParticipants(seats(), 'a', { aiOpponents: {} })).toBeUndefined();
    });

    it('rejects fewer than two players', () => {
      const g = seats({ maxPlayers: 1, player2Id: null });
      expect(ratedParticipants(g, 'a', {})).toBeUndefined();
    });

    it('rejects when roster size differs from maxPlayers', () => {
      expect(ratedParticipants(seats({ maxPlayers: 3 }), 'a', {})).toBeUndefined();
    });

    it('rejects duplicate player ids', () => {
      expect(ratedParticipants(seats({ player2Id: 'a' }), 'a', {})).toBeUndefined();
    });

    it('rejects a final state with a non-human player', () => {
      const fs = state([human('a', 1), { id: 'b', playerNumber: 2, type: 'ai' }]);
      expect(ratedParticipants(seats(), 'a', {}, undefined, fs)).toBeUndefined();
    });

    it('rejects a final state missing a rostered player', () => {
      const fs = state([human('a', 1), human('c', 2)]);
      expect(ratedParticipants(seats(), 'a', {}, undefined, fs)).toBeUndefined();
    });

    it('rejects a final state with the wrong player count', () => {
      const fs = state([human('a', 1), human('b', 2), human('c', 3)]);
      expect(ratedParticipants(seats(), 'a', {}, undefined, fs)).toBeUndefined();
    });

    it('rejects a null winner with reason timeout', () => {
      expect(ratedParticipants(seats(), null, {}, res('timeout', null))).toBeUndefined();
    });

    it('rejects a null winner with reason draw but result.winner set', () => {
      expect(ratedParticipants(seats(), null, {}, res('draw', 1))).toBeUndefined();
    });

    // NOTE: with no result object at all, a null winner is never treated as a draw.
    it('rejects a null winner when no result is supplied', () => {
      expect(ratedParticipants(seats(), null, {})).toBeUndefined();
    });

    it('rejects a winner not in the roster', () => {
      expect(ratedParticipants(seats(), 'zzz', {}, res('ring_elimination', 1))).toBeUndefined();
    });

    it.each([
      ['out of range high', 3],
      ['zero', 0],
      ['negative', -1],
      ['non-integer', 1.5],
      ['undefined', undefined],
      ['null', null],
    ])('rejects result.winner %s', (_label, w) => {
      expect(ratedParticipants(seats(), 'a', {}, res('ring_elimination', w))).toBeUndefined();
    });

    it('rejects when the final-state winner seat belongs to another player', () => {
      const fs = state([human('a', 1), human('b', 2)]);
      expect(ratedParticipants(seats(), 'a', {}, res('ring_elimination', 2), fs)).toBeUndefined();
    });
  });

  describe('accepted games', () => {
    it('accepts a draw with null winner and reason draw', () => {
      expect(ratedParticipants(seats(), null, {}, res('draw', null))).toEqual(['a', 'b']);
      expect(ratedParticipants(seats(), null, {}, res('draw'))).toEqual(['a', 'b']);
    });

    it('accepts explicit aiOpponents count 0', () => {
      expect(ratedParticipants(seats(), 'a', { aiOpponents: { count: 0 } })).toEqual(['a', 'b']);
    });

    it('accepts a winner with no result and no final state', () => {
      expect(ratedParticipants(seats(), 'b', {})).toEqual(['a', 'b']);
    });

    it('accepts when seat order in the final state was swapped but ids match', () => {
      const fs = state([human('b', 1), human('a', 2)]);
      expect(ratedParticipants(seats(), 'b', {}, res('ring_elimination', 1), fs)).toEqual([
        'a',
        'b',
      ]);
    });

    it('accepts snapshot isRated true', () => {
      expect(ratedParticipants(seats(), 'a', { isRated: true })).toEqual(['a', 'b']);
    });

    it('happy path, 2 players', () => {
      const fs = state([human('a', 1), human('b', 2)], true);
      expect(ratedParticipants(seats(), 'a', {}, res('ring_elimination', 1), fs)).toEqual([
        'a',
        'b',
      ]);
    });

    it('happy path, 3 players, ids in seat order', () => {
      const g = seats({ maxPlayers: 3, player1Id: 'x', player2Id: 'y', player3Id: 'z' });
      const fs = state([human('z', 1), human('y', 2), human('x', 3)]);
      expect(ratedParticipants(g, 'z', {}, res('ring_elimination', 1), fs)).toEqual([
        'x',
        'y',
        'z',
      ]);
    });

    it('happy path, 4 players, ids in seat order', () => {
      const g = seats({
        maxPlayers: 4,
        player1Id: 'p1',
        player2Id: 'p2',
        player3Id: 'p3',
        player4Id: 'p4',
      });
      expect(ratedParticipants(g, 'p4', {}, res('territory', 4))).toEqual([
        'p1',
        'p2',
        'p3',
        'p4',
      ]);
    });
  });
});
