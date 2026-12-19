import { sanitizeClientErrorReport } from '../../src/server/utils/sanitizeClientErrorReport';

describe('sanitizeClientErrorReport', () => {
  const normal = {
    name: 'TypeError',
    message: 'boom',
    stack: 'TypeError: boom\n    at foo',
    type: 'uncaught',
    url: 'https://example.test/game',
    userAgent: 'jest',
    timestamp: '2026-12-19T00:00:00.000Z',
    context: { route: '/game', n: 1 },
  };

  it('passes a normal report through unchanged', () => {
    expect(sanitizeClientErrorReport(normal)).toEqual(normal);
  });

  it.each([
    ['name', 200],
    ['message', 500],
    ['stack', 2000],
    ['type', 100],
    ['url', 500],
    ['userAgent', 500],
  ])('cuts %s to %i characters', (field, limit) => {
    const out = sanitizeClientErrorReport({ [field]: 'x'.repeat(limit + 1000) }) as Record<
      string,
      unknown
    >;
    expect(out[field]).toBe('x'.repeat(limit));
  });

  it('drops an over-long timestamp', () => {
    expect(sanitizeClientErrorReport({ timestamp: 't'.repeat(5000) }).timestamp).toBeUndefined();
  });

  it('keeps a small context by value', () => {
    expect(sanitizeClientErrorReport({ context: { a: [1, 2] } }).context).toEqual({ a: [1, 2] });
  });

  it('replaces an oversized context with a truncation marker', () => {
    const context = { blob: 'y'.repeat(3000) };
    const length = JSON.stringify(context).length;
    expect(sanitizeClientErrorReport({ context }).context).toEqual({
      truncated: true,
      originalLength: length,
    });
  });

  it('drops array and circular contexts', () => {
    expect(sanitizeClientErrorReport({ context: [1, 2] }).context).toBeUndefined();
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(sanitizeClientErrorReport({ context: circular }).context).toBeUndefined();
  });

  it.each([null, 'text', 42])('does not throw for body %p', (body) => {
    const out = sanitizeClientErrorReport(body);
    expect(Object.values(out).every((v) => v === undefined)).toBe(true);
  });
});
