import { aiMoveTimeoutMs } from '../../../src/shared/utils/aiTimeouts';

describe('aiMoveTimeoutMs', () => {
  it('gives strong levels more time than the flat service timeout', () => {
    expect(aiMoveTimeoutMs(10, 30_000)).toBe(90_000);
    expect(aiMoveTimeoutMs(7, 30_000)).toBe(45_000);
  });

  it('keeps the configured timeout for low levels and as a floor', () => {
    expect(aiMoveTimeoutMs(3, 30_000)).toBe(30_000);
    expect(aiMoveTimeoutMs(10, 120_000)).toBe(120_000);
    expect(aiMoveTimeoutMs(undefined, 30_000)).toBe(30_000);
  });
});
