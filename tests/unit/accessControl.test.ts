import {
  assertUserCanViewGame,
  assertUserIsGameParticipant,
  isUserParticipantInGame,
  type GameParticipantSnapshot,
} from '../../src/server/routes/game/accessControl';

type ViewableGame = GameParticipantSnapshot & { allowSpectators: boolean };

const seats = (overrides: Partial<GameParticipantSnapshot> = {}): GameParticipantSnapshot => ({
  player1Id: 'u1',
  player2Id: 'u2',
  player3Id: null,
  player4Id: null,
  allowSpectators: false,
  ...overrides,
});

const viewable = (allowSpectators: boolean, overrides: Partial<ViewableGame> = {}): ViewableGame =>
  ({ ...seats(), allowSpectators, ...overrides }) as ViewableGame;

const fullTable = (): GameParticipantSnapshot =>
  seats({ player1Id: 'a', player2Id: 'b', player3Id: 'c', player4Id: 'd' });

const emptyTable = (): GameParticipantSnapshot =>
  seats({ player1Id: null, player2Id: null, player3Id: null, player4Id: null });

const expectAccessDenied = (fn: () => void): void => {
  let caught: unknown;
  try {
    fn();
  } catch (err) {
    caught = err;
  }
  expect(caught).toBeDefined();
  const error = caught as { statusCode?: number; code?: string; message?: string };
  expect(error.statusCode).toBe(403);
  // NOTE: accessControl.ts lines 33 and 46 pass the legacy code 'ACCESS_DENIED';
  // createError normalizes it, so the exposed code is RESOURCE_ACCESS_DENIED.
  expect(error.code).toBe('RESOURCE_ACCESS_DENIED');
  expect(error.message).toBe('Access denied');
};

describe('game access control helpers', () => {
  describe('isUserParticipantInGame', () => {
    it.each([
      ['player1Id', 'a'],
      ['player2Id', 'b'],
      ['player3Id', 'c'],
      ['player4Id', 'd'],
    ])('treats the user in %s as a participant', (_seat, userId) => {
      expect(isUserParticipantInGame(userId, fullTable())).toBe(true);
    });

    it('rejects a user who holds no seat', () => {
      expect(isUserParticipantInGame('stranger', fullTable())).toBe(false);
    });

    it('rejects everyone when all seats are empty', () => {
      expect(isUserParticipantInGame('u1', emptyTable())).toBe(false);
    });

    it('never matches an empty-string user id against null seats', () => {
      expect(isUserParticipantInGame('', emptyTable())).toBe(false);
    });

    it('never matches an empty-string user id against empty-string seats', () => {
      // NOTE: accessControl.ts line 18 filters seats with Boolean, so '' seats are dropped
      // before includes(); an empty user id is therefore never a participant.
      const game = seats({ player1Id: '', player2Id: '', player3Id: null, player4Id: null });
      expect(isUserParticipantInGame('', game)).toBe(false);
    });

    it('matches user ids exactly, with no case or whitespace folding', () => {
      // NOTE: accessControl.ts line 19 uses strict includes(): 'U1' and ' u1' are not 'u1'.
      expect(isUserParticipantInGame('U1', seats())).toBe(false);
      expect(isUserParticipantInGame(' u1', seats())).toBe(false);
      expect(isUserParticipantInGame('u1 ', seats())).toBe(false);
      expect(isUserParticipantInGame('u1', seats())).toBe(true);
    });
  });

  describe('assertUserCanViewGame', () => {
    it('lets a participant view when spectators are off', () => {
      expect(() => assertUserCanViewGame('u1', viewable(false))).not.toThrow();
    });

    it('lets a non-participant view when spectators are on', () => {
      expect(() => assertUserCanViewGame('stranger', viewable(true))).not.toThrow();
    });

    it('refuses a non-participant with 403 when spectators are off', () => {
      expectAccessDenied(() => assertUserCanViewGame('stranger', viewable(false)));
    });

    it.each([
      ['null', null],
      ['undefined', undefined],
    ])('treats allowSpectators %s (via cast) as off', (_label, value) => {
      const game = viewable(false, { allowSpectators: value as unknown as boolean });
      expectAccessDenied(() => assertUserCanViewGame('stranger', game));
      expect(() => assertUserCanViewGame('u2', game)).not.toThrow();
    });

    it('refuses everyone but spectators on an empty table, including an empty user id', () => {
      expectAccessDenied(() => assertUserCanViewGame('u1', viewable(false, emptyTable())));
      expectAccessDenied(() => assertUserCanViewGame('', viewable(false, emptyTable())));
    });
  });

  describe('assertUserIsGameParticipant', () => {
    it('lets a seated participant through', () => {
      expect(() => assertUserIsGameParticipant('u2', seats())).not.toThrow();
    });

    it('refuses a non-participant with 403', () => {
      expectAccessDenied(() => assertUserIsGameParticipant('stranger', seats()));
    });

    it('refuses a non-participant even when spectators are allowed', () => {
      expectAccessDenied(() =>
        assertUserIsGameParticipant('stranger', seats({ allowSpectators: true }))
      );
    });

    it('refuses everyone on a game with all seats empty', () => {
      expectAccessDenied(() => assertUserIsGameParticipant('u1', emptyTable()));
      expectAccessDenied(() => assertUserIsGameParticipant('', emptyTable()));
    });
  });
});
