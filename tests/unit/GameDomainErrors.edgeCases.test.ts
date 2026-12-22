import {
  GameError,
  GameErrorCode,
  getHttpStatus,
  type GameErrorJSON,
} from '../../src/shared/errors/GameDomainErrors';

describe('GameDomainErrors edge cases', () => {
  it('guards prototype keys in httpStatus and returns 500 for non-own error codes', () => {
    const protoErr = GameError.fromJSON({
      error: true,
      code: 'toString',
      message: 'corrupted payload',
      context: {},
      isFatal: false,
      timestamp: '2026-01-01T00:00:00.000Z',
    });

    expect(protoErr.httpStatus).toBe(500);
    expect(getHttpStatus(protoErr)).toBe(500);
  });

  it('preserves valid ISO timestamps on fromJSON and falls back safely on malformed timestamps', () => {
    const validJson: GameErrorJSON = {
      error: true,
      code: GameErrorCode.MOVE_INVALID,
      message: 'Invalid move',
      context: { moveId: 'm1' },
      isFatal: false,
      timestamp: '2026-06-15T12:34:56.789Z',
    };
    const restored = GameError.fromJSON(validJson);
    expect(restored.timestamp.toISOString()).toBe('2026-06-15T12:34:56.789Z');

    const badTs = GameError.fromJSON({
      ...validJson,
      timestamp: 'not-a-timestamp',
    });
    expect(Number.isNaN(badTs.timestamp.getTime())).toBe(false);
  });
});
