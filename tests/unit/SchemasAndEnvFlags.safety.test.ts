import {
  createSanitizedStringSchema,
  RefreshTokenSchema,
  VerifyEmailSchema,
  ResetPasswordSchema,
  FileUploadSchema,
  CreateTournamentSchema,
  GameStateSchema,
  PaginationQuerySchema,
  GameListingQuerySchema,
  LeaderboardQuerySchema,
} from '../../src/shared/validation/schemas';
import {
  isRecoveryStackStrikeV1Enabled,
  flagEnabled,
  getRulesMode,
  getFSMValidationMode,
} from '../../src/shared/utils/envFlags';

describe('shared validation schemas & envFlags safety regressions (PR #307)', () => {
  describe('schemas.ts', () => {
    it('evaluates CreateTournamentSchema.startsAt against current Date.now() instead of module load time', () => {
      const nowSpy = jest
        .spyOn(Date, 'now')
        .mockReturnValue(new Date('2099-06-01T00:00:00Z').getTime());
      try {
        // Date is after module import (2026) but in the past relative to mocked Date.now() (2099)
        const result = CreateTournamentSchema.safeParse({
          name: 'Spring Open',
          format: 'swiss',
          boardType: 'square8',
          maxParticipants: 16,
          timeControl: { initialTime: 300, increment: 5 },
          startsAt: new Date('2099-01-01T00:00:00Z'),
        });
        expect(result.success).toBe(false);
      } finally {
        nowSpy.mockRestore();
      }
    });

    it('rejects non-integer maxParticipants and maxPlayers', () => {
      const tourney = CreateTournamentSchema.safeParse({
        name: 'Cup',
        format: 'swiss',
        boardType: 'square8',
        maxParticipants: 8.5,
        timeControl: { initialTime: 300, increment: 5 },
        startsAt: new Date(Date.now() + 3600_000),
      });
      expect(tourney.success).toBe(false);

      const gs = GameStateSchema.safeParse({
        id: '11111111-1111-4111-8111-111111111111',
        boardType: 'square8',
        players: [],
        currentPhase: 'ring_placement',
        currentPlayer: 1,
        gameStatus: 'waiting',
        isRated: false,
        maxPlayers: 2.5,
      });
      expect(gs.success).toBe(false);
    });

    it('enforces min-length AFTER trimming/sanitizing in createSanitizedStringSchema', () => {
      const sanitized = createSanitizedStringSchema(100, 2);
      expect(sanitized.safeParse('   ').success).toBe(false);
      expect(sanitized.safeParse('\0\0\0').success).toBe(false);
      expect(sanitized.safeParse(' x ').success).toBe(false);
      expect(sanitized.safeParse('  ok  ').success).toBe(true);
    });

    it('rejects whitespace-only tokens in RefreshTokenSchema, VerifyEmailSchema, and ResetPasswordSchema', () => {
      expect(RefreshTokenSchema.safeParse({ refreshToken: '   ' }).success).toBe(false);
      expect(VerifyEmailSchema.safeParse({ token: '   ' }).success).toBe(false);
      expect(
        ResetPasswordSchema.safeParse({ token: '   ', newPassword: 'Password123' }).success
      ).toBe(false);
    });

    it('rejects negative file sizes and path-traversal filenames in FileUploadSchema', () => {
      expect(
        FileUploadSchema.safeParse({
          filename: 'avatar.png',
          mimetype: 'image/png',
          size: -1,
        }).success
      ).toBe(false);

      for (const badName of ['../../etc/passwd', 'dir/file.png', 'dir\\file.png', 'bad\0.png']) {
        expect(
          FileUploadSchema.safeParse({
            filename: badName,
            mimetype: 'image/png',
            size: 100,
          }).success
        ).toBe(false);
      }
    });

    it('caps query pagination offset to 32-bit signed int max across query schemas', () => {
      expect(PaginationQuerySchema.safeParse({ offset: 3_000_000_000 }).success).toBe(false);
      expect(GameListingQuerySchema.safeParse({ offset: 3_000_000_000 }).success).toBe(false);
      expect(LeaderboardQuerySchema.safeParse({ offset: 3_000_000_000 }).success).toBe(false);
    });
  });

  describe('envFlags.ts', () => {
    const originalEnv = process.env;

    beforeEach(() => {
      process.env = { ...originalEnv };
    });

    afterEach(() => {
      process.env = originalEnv;
    });

    it('treats whitespace-only RINGRIFT_RECOVERY_STACK_STRIKE_V1 as unset (default true) and trims flag values', () => {
      process.env.RINGRIFT_RECOVERY_STACK_STRIKE_V1 = '   ';
      expect(isRecoveryStackStrikeV1Enabled()).toBe(true);

      process.env.RINGRIFT_TEST_TRIM = ' 1 ';
      expect(flagEnabled('RINGRIFT_TEST_TRIM')).toBe(true);
    });

    it('normalizes case and whitespace in getRulesMode and getFSMValidationMode', () => {
      process.env.RINGRIFT_RULES_MODE = ' PYTHON ';
      expect(getRulesMode()).toBe('python');

      process.env.RINGRIFT_FSM_VALIDATION_MODE = ' OFF ';
      expect(getFSMValidationMode()).toBe('off');
    });
  });
});
