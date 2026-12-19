import { redactInvitePath } from '../../src/server/utils/redactInvite';

describe('redactInvitePath', () => {
  const CODE = 'AbC123xyz';

  const expectRedacted = (input: string, expected: string, secret: string = CODE) => {
    const out = redactInvitePath(input);
    expect(out).toBe(expected);
    expect(out).not.toContain(secret);
  };

  it('redacts an invite code with nothing after it', () => {
    expectRedacted(`/invite/${CODE}`, '/invite/:code');
  });

  it('redacts a join code with nothing after it', () => {
    expectRedacted(`/join/${CODE}`, '/join/:code');
  });

  it('keeps the query string but removes the code', () => {
    expectRedacted(`/invite/${CODE}?ref=email&x=1`, '/invite/:code?ref=email&x=1');
  });

  it('keeps the fragment but removes the code', () => {
    expectRedacted(`/join/${CODE}#top`, '/join/:code#top');
  });

  it('keeps a trailing slash', () => {
    expectRedacted(`/invite/${CODE}/`, '/invite/:code/');
  });

  it('keeps further path segments', () => {
    expectRedacted(`/api/join/${CODE}/accept`, '/api/join/:code/accept');
  });

  it('matches the route prefix case-insensitively and preserves its case', () => {
    expectRedacted(`/INVITE/${CODE}`, '/INVITE/:code');
    expectRedacted(`/Join/${CODE}`, '/Join/:code');
  });

  it('does not alter the case of the code replacement when prefix is mixed case', () => {
    expectRedacted(`/iNvItE/${CODE}`, '/iNvItE/:code');
  });

  it('leaves paths that merely start with similar letters untouched', () => {
    for (const p of [
      `/invites/${CODE}`,
      `/invited/${CODE}`,
      `/joined/${CODE}`,
      `/joiner/${CODE}`,
      `/reinvite/${CODE}`,
      `/rejoin/${CODE}`,
    ]) {
      expect(redactInvitePath(p)).toBe(p);
    }
  });

  it('redacts both segments when two invite segments appear', () => {
    const out = redactInvitePath('/invite/SECRETONE/join/SECRETTWO');
    expect(out).toBe('/invite/:code/join/:code');
    expect(out).not.toContain('SECRETONE');
    expect(out).not.toContain('SECRETTWO');
  });

  it('returns an empty string unchanged', () => {
    expect(redactInvitePath('')).toBe('');
  });

  it('leaves paths without an invite segment unchanged', () => {
    for (const p of ['/', '/api/games/abc', '/health', '/invite', '/join']) {
      expect(redactInvitePath(p)).toBe(p);
    }
  });

  it('redacts a full URL with host', () => {
    expectRedacted(
      `https://example.com/invite/${CODE}?a=1`,
      'https://example.com/invite/:code?a=1'
    );
  });

  it('redacts a code inside a Referer-style URL embedded in longer text', () => {
    expectRedacted(
      `Referer: https://example.com/join/${CODE} ok`,
      'Referer: https://example.com/join/:code ok'
    );
  });

  it('redacts non-ASCII codes', () => {
    expectRedacted('/invite/código-秘密', '/invite/:code', 'código-秘密');
  });

  it('redacts percent-encoded codes', () => {
    expectRedacted('/invite/%E7%A7%98%E5%AF%86%20x', '/invite/:code', '%E7%A7%98');
  });

  it('redacts a code containing an encoded slash, as the whole encoded segment', () => {
    expectRedacted('/invite/abc%2Fdef', '/invite/:code', 'abc');
  });

  // Gaps: cases a reader might expect to be redacted but are not. Pinned as-is.

  it('NOTE: does not redact a code passed only in a query string', () => {
    // NOTE: regex only inspects /invite|join/<segment>; query parameters are untouched.
    expect(redactInvitePath(`/lobby?invite=${CODE}`)).toBe(`/lobby?invite=${CODE}`);
    expect(redactInvitePath(`/game?join=${CODE}`)).toBe(`/game?join=${CODE}`);
  });

  it('NOTE: does not redact when the slash before the code is percent-encoded', () => {
    // NOTE: the pattern needs a literal "/" between prefix and code, so "%2F" slips through.
    expect(redactInvitePath(`/invite%2F${CODE}`)).toBe(`/invite%2F${CODE}`);
  });

  it('NOTE: does not redact when the code is in the query after an empty segment', () => {
    // NOTE: [^/?#\s]+ needs at least one character before "?", so "/invite/?code=x" is unchanged.
    expect(redactInvitePath(`/invite/?code=${CODE}`)).toBe(`/invite/?code=${CODE}`);
  });

  it('NOTE: does not redact when the prefix is percent-encoded', () => {
    // NOTE: "%69nvite" decodes to "invite" but the regex works on the raw string.
    expect(redactInvitePath(`/%69nvite/${CODE}`)).toBe(`/%69nvite/${CODE}`);
  });

  it('NOTE: stops the code at whitespace, so a code with a space leaks its tail', () => {
    // NOTE: [^/?#\s]+ excludes whitespace, so only the part before the space is replaced.
    expect(redactInvitePath('/invite/abc def')).toBe('/invite/:code def');
  });
});
