/**
 * Boundary tests for the account and search validation schemas.
 *
 * Every expected value below was obtained by running the real schema (installed
 * Zod 4.6.7) once and writing the result down as a literal. Where the result is
 * surprising the test still pins today's behaviour and carries a NOTE(owner).
 */

import {
  RegisterSchema,
  isReservedUsername,
  ResetPasswordSchema,
  ChangePasswordSchema,
  UserSearchQuerySchema,
  ChatMessageSchema,
  MIN_PASSWORD_LENGTH,
  MAX_PASSWORD_LENGTH,
} from '../../src/shared/validation/schemas';

type Parsed = { success: boolean; error?: { issues: unknown[] } };

function firstIssue(result: Parsed): { path: unknown; code: unknown; message: unknown } {
  expect(result.success).toBe(false);
  const issue = (result.error?.issues[0] ?? {}) as Record<string, unknown>;
  return { path: issue.path, code: issue.code, message: issue.message };
}

const EMOJI = '\u{1F600}';
const COMPLEXITY_MESSAGE =
  'Password must contain at least one lowercase letter, one uppercase letter, and one number';

/** Password with a lowercase, uppercase and digit, exactly `n` UTF-16 characters (ASCII only). */
const asciiPassword = (n: number): string => 'Aa1' + 'b'.repeat(n - 3);
/** Password satisfying the complexity rule with `n` code points in total (3 ASCII + emoji). */
const mixedPassword = (n: number): string => 'Aa1' + EMOJI.repeat(n - 3);

const registerWith = (password: string, confirmPassword: string = password) =>
  RegisterSchema.safeParse({
    username: 'user_1',
    email: 'a@b.co',
    password,
    confirmPassword,
  });
const resetWith = (newPassword: string) =>
  ResetPasswordSchema.safeParse({ token: 't', newPassword });
const changeWith = (newPassword: string, confirmPassword: string = newPassword) =>
  ChangePasswordSchema.safeParse({ currentPassword: 'x', newPassword, confirmPassword });

const TOO_SMALL = (path: string, message: string) => ({ path: [path], code: 'too_small', message });
const TOO_BIG = (path: string, message: string) => ({ path: [path], code: 'too_big', message });

describe('password schemas: length boundaries', () => {
  const schemas = [
    {
      name: 'RegisterSchema',
      parse: (p: string) => registerWith(p),
      field: 'password',
      minMessage: 'Password must be at least 8 characters',
    },
    {
      name: 'ResetPasswordSchema',
      parse: (p: string) => resetWith(p),
      field: 'newPassword',
      // The reset schema words its minimum message differently ("... long").
      minMessage: 'Password must be at least 8 characters long',
    },
    {
      name: 'ChangePasswordSchema',
      parse: (p: string) => changeWith(p),
      field: 'newPassword',
      minMessage: 'Password must be at least 8 characters',
    },
  ];
  const maxMessage = 'Password must be at most 128 characters';

  describe.each(schemas)('$name', ({ parse, field, minMessage }) => {
    it('refuses 7 characters and accepts 8', () => {
      expect(firstIssue(parse(asciiPassword(7)))).toEqual(TOO_SMALL(field, minMessage));
      expect(parse(asciiPassword(8)).success).toBe(true);
    });

    it('accepts 128 characters and refuses 129', () => {
      expect(parse(asciiPassword(128)).success).toBe(true);
      expect(firstIssue(parse(asciiPassword(129)))).toEqual(TOO_BIG(field, maxMessage));
    });

    it('counts an astral character as one: 128 code points pass, 129 fail', () => {
      // 128 code points are 256 UTF-16 units, so this pins code-point counting at the top.
      expect(parse(mixedPassword(128)).success).toBe(true);
      expect(firstIssue(parse(mixedPassword(129)))).toEqual(TOO_BIG(field, maxMessage));
    });

    it('counts an astral character as one: 8 code points pass, 7 fail', () => {
      // 7 code points are 11 UTF-16 units, so code-unit counting would have accepted this.
      expect(parse(mixedPassword(8)).success).toBe(true);
      expect(firstIssue(parse(mixedPassword(7)))).toEqual(TOO_SMALL(field, minMessage));
    });

    it('does not trim: surrounding and trailing spaces count towards the length', () => {
      // NOTE(owner): no password schema trims. 'Aa1' plus five spaces is a valid
      // 8-character password and is stored with its spaces; a user who pastes a
      // trailing space into the register form but not the login form cannot log in.
      expect(parse('Aa1     ').success).toBe(true);
      expect(parse('  Aa1bcd  ').success).toBe(true);
    });
  });

  describe('astral-only passwords (no complexity characters)', () => {
    it('ResetPasswordSchema counts code points: 4 fail, 8 / 64 / 65 / 128 / 129 behave', () => {
      expect(firstIssue(resetWith(EMOJI.repeat(4)))).toEqual(
        TOO_SMALL('newPassword', 'Password must be at least 8 characters long')
      );
      expect(resetWith(EMOJI.repeat(8)).success).toBe(true);
      expect(resetWith(EMOJI.repeat(64)).success).toBe(true);
      expect(resetWith(EMOJI.repeat(65)).success).toBe(true);
      expect(resetWith(EMOJI.repeat(128)).success).toBe(true);
      expect(firstIssue(resetWith(EMOJI.repeat(129)))).toEqual(
        TOO_BIG('newPassword', 'Password must be at most 128 characters')
      );
    });

    it('RegisterSchema reports the length issue first, then complexity', () => {
      expect(firstIssue(registerWith(EMOJI.repeat(4)))).toEqual(
        TOO_SMALL('password', 'Password must be at least 8 characters')
      );
      expect(firstIssue(registerWith(EMOJI.repeat(129)))).toEqual(
        TOO_BIG('password', 'Password must be at most 128 characters')
      );
      for (const n of [8, 64, 65, 128]) {
        expect(firstIssue(registerWith(EMOJI.repeat(n)))).toEqual({
          path: ['password'],
          code: 'invalid_format',
          message: COMPLEXITY_MESSAGE,
        });
      }
    });

    it('ChangePasswordSchema reports the length issue first, then complexity', () => {
      expect(firstIssue(changeWith(EMOJI.repeat(4)))).toEqual(
        TOO_SMALL('newPassword', 'Password must be at least 8 characters')
      );
      expect(firstIssue(changeWith(EMOJI.repeat(129)))).toEqual(
        TOO_BIG('newPassword', 'Password must be at most 128 characters')
      );
      for (const n of [8, 64, 65, 128]) {
        expect(firstIssue(changeWith(EMOJI.repeat(n)))).toEqual({
          path: ['newPassword'],
          code: 'invalid_format',
          message: COMPLEXITY_MESSAGE,
        });
      }
    });
  });

  describe('shared constants versus literals', () => {
    it('exports 8 and 128 and the schemas agree with them', () => {
      expect(MIN_PASSWORD_LENGTH).toBe(8);
      expect(MAX_PASSWORD_LENGTH).toBe(128);
      // NOTE(owner): the three schemas hard-code `8` and `128` (schemas.ts lines 385-386,
      // 422-423, 464-465) and nothing in src/ imports MIN_PASSWORD_LENGTH or
      // MAX_PASSWORD_LENGTH. Changing a constant would change nothing for users; this
      // test only fails if a constant and the literals drift apart.
      for (const parse of [registerWith, resetWith, changeWith]) {
        expect(parse(asciiPassword(MIN_PASSWORD_LENGTH)).success).toBe(true);
        expect(parse(asciiPassword(MIN_PASSWORD_LENGTH - 1)).success).toBe(false);
        expect(parse(asciiPassword(MAX_PASSWORD_LENGTH)).success).toBe(true);
        expect(parse(asciiPassword(MAX_PASSWORD_LENGTH + 1)).success).toBe(false);
      }
    });
  });
});

describe('password schemas: complexity and confirmation', () => {
  const complexityIssue = (field: string) => ({
    path: [field],
    code: 'invalid_format',
    message: COMPLEXITY_MESSAGE,
  });

  it.each([
    ['no lowercase letter', 'AAAAAAA1'],
    ['no uppercase letter', 'aaaaaaa1'],
    ['no digit', 'Aaaaaaaa'],
    ['only lowercase letters', 'aaaaaaaa'],
  ])('RegisterSchema refuses a password with %s', (_label, password) => {
    expect(firstIssue(registerWith(password))).toEqual(complexityIssue('password'));
  });

  it.each([
    ['no lowercase letter', 'AAAAAAA1'],
    ['no uppercase letter', 'aaaaaaa1'],
    ['no digit', 'Aaaaaaaa'],
    ['only lowercase letters', 'aaaaaaaa'],
  ])('ChangePasswordSchema refuses a password with %s', (_label, password) => {
    expect(firstIssue(changeWith(password))).toEqual(complexityIssue('newPassword'));
  });

  it('RegisterSchema accepts a password that has all three classes', () => {
    expect(registerWith('Aaaaaaa1').success).toBe(true);
  });

  it('ResetPasswordSchema accepts passwords that RegisterSchema refuses', () => {
    // NOTE(owner): ResetPasswordSchema only checks length (schemas.ts lines 418-424).
    // A user who resets a forgotten password can choose 'aaaaaaaa', 'AAAAAAA1',
    // 'aaaaaaa1' or 'Aaaaaaaa', all of which the register form would have refused.
    for (const password of ['aaaaaaaa', 'AAAAAAA1', 'aaaaaaa1', 'Aaaaaaaa']) {
      expect(resetWith(password).success).toBe(true);
      expect(registerWith(password).success).toBe(false);
    }
  });

  it('ChangePasswordSchema applies the same complexity rule as RegisterSchema', () => {
    // Pinned as the consistent case: change-password refuses 'aaaaaaaa' like register does.
    expect(changeWith('aaaaaaaa').success).toBe(false);
    expect(registerWith('aaaaaaaa').success).toBe(false);
  });

  it.each(['admin', 'ADMIN', 'ad-min', 'RingRift_AI', 'Moderator'])(
    'RegisterSchema refuses the reserved username %s',
    (username) => {
      const result = RegisterSchema.safeParse({
        username,
        email: 'one@example.com',
        password: 'Password1',
        confirmPassword: 'Password1',
      });
      expect(result.error?.issues.map((i) => i.message)).toEqual([
        'This username is not available',
      ]);
    }
  );

  it.each(['admiral', 'badmin', 'modesto', 'helper'])('%s is not reserved', (username) => {
    expect(isReservedUsername(username)).toBe(false);
  });

  it('RegisterSchema reports a confirm-password mismatch on confirmPassword', () => {
    expect(firstIssue(registerWith('Aaaaaaa1', 'Aaaaaaa2'))).toEqual({
      path: ['confirmPassword'],
      code: 'custom',
      message: "Passwords don't match",
    });
  });

  it('ChangePasswordSchema reports a confirm-password mismatch on confirmPassword', () => {
    expect(firstIssue(changeWith('Aaaaaaa1', 'Aaaaaaa2'))).toEqual({
      path: ['confirmPassword'],
      code: 'custom',
      message: "Passwords don't match",
    });
  });

  it('reports the field error first and the mismatch second when both occur', () => {
    const result = registerWith('Aa1', 'Bb2');
    expect(firstIssue(result)).toEqual(
      TOO_SMALL('password', 'Password must be at least 8 characters')
    );
    expect(result.error?.issues).toHaveLength(2);
    expect((result.error?.issues[1] as { message: string }).message).toBe("Passwords don't match");
  });

  it('ResetPasswordSchema has no confirmation field and ignores one if sent', () => {
    expect(
      ResetPasswordSchema.safeParse({
        token: 't',
        newPassword: 'Aaaaaaa1',
        confirmPassword: 'different',
      }).success
    ).toBe(true);
  });
});

describe('UserSearchQuerySchema', () => {
  const search = (q: unknown, limit?: unknown) =>
    UserSearchQuerySchema.safeParse(limit === undefined ? { q } : { q, limit });
  const tooShort = {
    path: ['q'],
    code: 'too_small',
    message: 'Search query must be at least 2 characters',
  };
  const tooLong = { path: ['q'], code: 'too_big', message: 'Search query too long' };

  describe('query length', () => {
    it('refuses 0 and 1 characters and accepts 2', () => {
      expect(firstIssue(search(''))).toEqual(tooShort);
      expect(firstIssue(search('a'))).toEqual(tooShort);
      expect(search('ab')).toEqual({ success: true, data: { q: 'ab', limit: 10 } });
    });

    it('accepts 50 characters and refuses 51', () => {
      expect(search('a'.repeat(50))).toEqual({
        success: true,
        data: { q: 'a'.repeat(50), limit: 10 },
      });
      expect(firstIssue(search('a'.repeat(51)))).toEqual(tooLong);
    });

    it('counts code points: 50 emoji pass, 51 fail, and 1 emoji is too short', () => {
      expect(search(EMOJI.repeat(50)).success).toBe(true);
      expect(firstIssue(search(EMOJI.repeat(51)))).toEqual(tooLong);
      expect(firstIssue(search(EMOJI))).toEqual(tooShort);
    });
  });

  describe('length is checked before the trim', () => {
    it("confirms the investigator's claim: ' a' passes and parses to 'a'", () => {
      // NOTE(owner): the minimum is measured on the raw string, so a query that is one
      // letter plus a space passes validation. The route (src/server/routes/user.ts
      // lines 700-716) runs a case-insensitive `contains` filter on usernames of active
      // users, ordered by rating, at most `limit` rows, so ' a' is a one-letter
      // SUBSTRING search returning up to `limit` (default 10) active users whose name
      // contains 'a'.
      expect(search(' a')).toEqual({ success: true, data: { q: 'a', limit: 10 } });
      expect(search('a ')).toEqual({ success: true, data: { q: 'a', limit: 10 } });
      expect(search(' a ')).toEqual({ success: true, data: { q: 'a', limit: 10 } });
      expect(search('  a')).toEqual({ success: true, data: { q: 'a', limit: 10 } });
    });

    it('accepts a query of only spaces and parses it to the empty string', () => {
      // NOTE(owner): '  ' passes with q === ''. A user (or script) who submits only
      // spaces gets a successful parse with an empty search term rather than a
      // validation error. The route (src/server/routes/user.ts lines 700-716) applies
      // `contains: ''`, which matches everyone, so the user gets the `limit` highest-rated
      // active users (10 by default, up to 20).
      expect(search('  ')).toEqual({ success: true, data: { q: '', limit: 10 } });
      expect(search('   ')).toEqual({ success: true, data: { q: '', limit: 10 } });
    });

    it('measures the maximum on the raw string too', () => {
      // 50 characters plus surrounding spaces is 52 raw characters: refused, even
      // though the trimmed query would be exactly 50.
      expect(firstIssue(search(' ' + 'a'.repeat(50) + ' '))).toEqual(tooLong);
      expect(firstIssue(search('a'.repeat(50) + '  '))).toEqual(tooLong);
      // 49 characters plus one space is 50 raw characters: accepted and trimmed.
      expect(search(' ' + 'a'.repeat(49))).toEqual({
        success: true,
        data: { q: 'a'.repeat(49), limit: 10 },
      });
    });

    it('trims tabs and newlines', () => {
      expect(search('\t\tab\n')).toEqual({ success: true, data: { q: 'ab', limit: 10 } });
    });
  });

  describe('what sanitizeString changes', () => {
    it('leaves HTML markup untouched', () => {
      // NOTE(owner): sanitizeString does not escape or strip HTML. '<b>' and
      // '<b>x</b>' reach the search code unchanged; output escaping is the
      // renderer's job, not this schema's.
      expect(search('<b>')).toEqual({ success: true, data: { q: '<b>', limit: 10 } });
      expect(search('<b>x</b>')).toEqual({ success: true, data: { q: '<b>x</b>', limit: 10 } });
    });

    it('removes null bytes only, after the length check', () => {
      expect(search('a\u0000b')).toEqual({ success: true, data: { q: 'ab', limit: 10 } });
      expect(search('\u0000a')).toEqual({ success: true, data: { q: 'a', limit: 10 } });
      // NOTE(owner): two null bytes pass the 2-character minimum and parse to ''.
      expect(search('\u0000\u0000')).toEqual({ success: true, data: { q: '', limit: 10 } });
    });

    it('keeps other control characters', () => {
      expect(search('a\u0001b')).toEqual({ success: true, data: { q: 'a\u0001b', limit: 10 } });
    });

    it('normalises to NFC after the length check', () => {
      // 'e' + combining acute accent (2 code points) becomes one precomposed character.
      expect(search('ée')).toEqual({ success: true, data: { q: 'ée', limit: 10 } });
    });
  });

  describe('limit', () => {
    it('defaults to 10 when absent', () => {
      expect(search('ab')).toEqual({ success: true, data: { q: 'ab', limit: 10 } });
    });

    it('accepts 1 and 20 and refuses 0 and 21', () => {
      expect(search('ab', 1)).toEqual({ success: true, data: { q: 'ab', limit: 1 } });
      expect(search('ab', 20)).toEqual({ success: true, data: { q: 'ab', limit: 20 } });
      expect(firstIssue(search('ab', 0))).toEqual({
        path: ['limit'],
        code: 'too_small',
        message: 'Too small: expected number to be >=1',
      });
      expect(firstIssue(search('ab', 21))).toEqual({
        path: ['limit'],
        code: 'too_big',
        message: 'Too big: expected number to be <=20',
      });
    });

    it('coerces numeric strings, as a query string delivers them', () => {
      expect(search('ab', '5')).toEqual({ success: true, data: { q: 'ab', limit: 5 } });
    });

    it('refuses a non-numeric string and a non-integer', () => {
      expect(firstIssue(search('ab', 'abc'))).toEqual({
        path: ['limit'],
        code: 'invalid_type',
        message: 'Invalid input: expected number, received NaN',
      });
      expect(firstIssue(search('ab', 1.5))).toEqual({
        path: ['limit'],
        code: 'invalid_type',
        message: 'Invalid input: expected int, received number',
      });
    });

    it('treats an empty string as 0 and refuses it', () => {
      // NOTE(owner): '?limit=' (present but empty) is a validation error, not the
      // default of 10.
      expect(firstIssue(search('ab', ''))).toEqual({
        path: ['limit'],
        code: 'too_small',
        message: 'Too small: expected number to be >=1',
      });
    });
  });

  it('refuses a missing q', () => {
    expect(firstIssue(UserSearchQuerySchema.safeParse({}))).toEqual({
      path: ['q'],
      code: 'invalid_type',
      message: 'Invalid input: expected string, received undefined',
    });
  });
});

describe('ChatMessageSchema', () => {
  const UUID = '123e4567-e89b-42d3-a456-426614174000';
  // A realistic Prisma CUID: 'c' followed by 24 lowercase alphanumerics (25 characters).
  const CUID = 'clh3am3x20000qwer1234abcd';
  const chat = (gameId: string, content: string) =>
    ChatMessageSchema.safeParse({ gameId, content });

  it('accepts a UUID game id and applies the default type', () => {
    expect(chat(UUID, 'hi')).toEqual({
      success: true,
      data: { gameId: UUID, content: 'hi', type: 'game' },
    });
  });

  it('refuses a CUID game id', () => {
    // NOTE(owner): game ids are Prisma CUIDs (see DatabaseIdSchema, schemas.ts lines
    // 38-51), but this schema uses z.string().uuid() (line 479). A chat message
    // addressed to a real game id would be refused with 'Invalid game ID'. Nothing in
    // src/ imports ChatMessageSchema (the only other mention is a comment in
    // websocketSchemas.ts, whose own payload schema accepts any non-empty gameId),
    // so no user hits this today.
    expect(firstIssue(chat(CUID, 'hi'))).toEqual({
      path: ['gameId'],
      code: 'invalid_format',
      message: 'Invalid game ID',
    });
  });

  it('refuses an empty message and accepts 1 and 500 characters', () => {
    expect(firstIssue(chat(UUID, ''))).toEqual({
      path: ['content'],
      code: 'too_small',
      message: 'Message cannot be empty',
    });
    expect(chat(UUID, 'a').success).toBe(true);
    expect(chat(UUID, 'a'.repeat(500)).success).toBe(true);
  });

  it('refuses 501 characters', () => {
    expect(firstIssue(chat(UUID, 'a'.repeat(501)))).toEqual({
      path: ['content'],
      code: 'too_big',
      message: 'Message must be at most 500 characters',
    });
  });

  it('counts code points: 500 emoji pass, 501 fail', () => {
    expect(chat(UUID, EMOJI.repeat(500)).success).toBe(true);
    expect(firstIssue(chat(UUID, EMOJI.repeat(501)))).toEqual({
      path: ['content'],
      code: 'too_big',
      message: 'Message must be at most 500 characters',
    });
  });

  it('trims after the length checks', () => {
    expect(chat(UUID, '  hi  ')).toEqual({
      success: true,
      data: { gameId: UUID, content: 'hi', type: 'game' },
    });
    // 501 raw characters with a leading space: refused although the trimmed text is 500.
    expect(firstIssue(chat(UUID, ' ' + 'a'.repeat(500))).code).toBe('too_big');
  });

  it('accepts a message of only spaces and parses it to the empty string', () => {
    // NOTE(owner): '   ' passes the 1-character minimum before the trim, so the schema
    // would accept spaces-only content as '' if it were ever used. Nothing imports
    // ChatMessageSchema today, so no user is affected.
    expect(chat(UUID, '   ')).toEqual({
      success: true,
      data: { gameId: UUID, content: '', type: 'game' },
    });
  });
});
