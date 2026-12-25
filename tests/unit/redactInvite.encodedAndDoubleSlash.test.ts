import { redactInvitePath } from '../../src/server/utils/redactInvite';

describe('redactInvitePath encoded prefix, double-slash, and linear-time slash guard (v2)', () => {
  const CODE = 'AbC123xyz';

  it('redacts invite and join segments with percent-encoded letters', () => {
    expect(redactInvitePath(`/%69nvite/${CODE}`)).toBe('/%69nvite/:code');
    expect(redactInvitePath(`/%49nvite/${CODE}`)).toBe('/%49nvite/:code');
    expect(redactInvitePath(`/inv%69te/${CODE}?ref=1`)).toBe('/inv%69te/:code?ref=1');
    expect(redactInvitePath(`/%6aoin/${CODE}`)).toBe('/%6aoin/:code');
    expect(redactInvitePath(`/%4Ao%69%4E/${CODE}#top`)).toBe('/%4Ao%69%4E/:code#top');
  });

  it('redacts invite and join segments with repeated slashes', () => {
    expect(redactInvitePath(`//invite/${CODE}`)).toBe('//invite/:code');
    expect(redactInvitePath(`/invite//${CODE}`)).toBe('/invite//:code');
    expect(redactInvitePath(`///join///${CODE}?x=1`)).toBe('///join///:code?x=1');
    expect(redactInvitePath(`//%69nvite//${CODE}/accept`)).toBe('//%69nvite//:code/accept');
  });

  it('does not throw on malformed percent sequences elsewhere in the path', () => {
    expect(redactInvitePath(`/invite/${CODE}?bad=%ZZ`)).toBe('/invite/:code?bad=%ZZ');
    expect(redactInvitePath('/%ZZ/other')).toBe('/%ZZ/other');
  });

  it('handles a long run of 15,000 slashes in linear time without backtracking stall', () => {
    const slashes = '/'.repeat(15_000);
    const nonMatching = `${slashes}no-match`;
    const matching = `${slashes}invite/${CODE}?ref=ok`;
    const trailingSlashes = `/invite${slashes}?ref=ok`;

    const start = performance.now();
    expect(redactInvitePath(nonMatching)).toBe(nonMatching);
    expect(redactInvitePath(matching)).toBe(`${slashes}invite/:code?ref=ok`);
    expect(redactInvitePath(trailingSlashes)).toBe(trailingSlashes);
    const elapsedMs = performance.now() - start;

    expect(elapsedMs).toBeLessThan(150);
  });
});
