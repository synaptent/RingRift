import type { Request, Response } from 'express';
import { audit, auditLogger } from '../../src/server/utils/auditLogger';
import { handleRulesUxTelemetry } from '../../src/server/routes/rulesUxTelemetry';
import { handleDifficultyCalibrationTelemetry } from '../../src/server/routes/difficultyCalibrationTelemetry';

const mockRecordRulesUxEvent = jest.fn();
const mockRecordDifficultyCalibrationEvent = jest.fn();

jest.mock('../../src/server/services/MetricsService', () => ({
  __esModule: true,
  getMetricsService: jest.fn(() => ({
    recordRulesUxEvent: mockRecordRulesUxEvent,
    recordDifficultyCalibrationEvent: mockRecordDifficultyCalibrationEvent,
  })),
}));

describe('auditLogger safety regressions', () => {
  let infoSpy: jest.SpyInstance;
  let warnSpy: jest.SpyInstance;

  beforeEach(() => {
    jest.clearAllMocks();
    infoSpy = jest.spyOn(auditLogger, 'info').mockImplementation(() => auditLogger);
    warnSpy = jest.spyOn(auditLogger, 'warn').mockImplementation(() => auditLogger);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('redacts private invite codes from audited request paths', () => {
    audit('authz.access.denied', 'blocked', {
      req: {
        ip: '10.0.0.1',
        originalUrl: '/api/games/invite/SECRET99/join',
        headers: {},
      },
    });

    expect(warnSpy).toHaveBeenCalledTimes(1);
    const entry = warnSpy.mock.calls[0][0] as { path?: string };
    expect(entry.path).toBeDefined();
    expect(entry.path).not.toContain('SECRET99');
  });

  it('isolates Winston transport errors so audit logging never crashes callers', () => {
    infoSpy.mockImplementationOnce(() => {
      throw new Error('audit.log EACCES');
    });

    expect(() => audit('auth.logout', 'success', { userId: 'u1' })).not.toThrow();
  });
});

describe('rulesUxTelemetry safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  function makeReqRes(body: unknown, contentLength?: string): { req: Request; res: Response } {
    const req = {
      body,
      get: jest.fn((header: string) =>
        header.toLowerCase() === 'content-length' ? contentLength : undefined
      ),
    } as unknown as Request;
    const res = {
      status: jest.fn().mockReturnThis(),
      send: jest.fn(),
    } as unknown as Response;
    return { req, res };
  }

  it('rejects non-integer numPlayers (e.g. 2.5) with 400', () => {
    const { req, res } = makeReqRes({
      type: 'help_open',
      boardType: 'square8',
      numPlayers: 2.5,
    });

    expect(() => handleRulesUxTelemetry(req, res)).toThrow(
      expect.objectContaining({ statusCode: 400 })
    );
    expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
  });

  it('strips non-finite numbers, prototype-pollution keys, and array-as-object coercion in nested payload', () => {
    const nestedPayload = JSON.parse(
      '{"good":1,"badNaN":0,"__proto__":{"polluted":true},"constructor":{"bad":1},"arr":[1,2]}'
    );
    nestedPayload.badNaN = Number.NaN;
    nestedPayload.badInf = Number.POSITIVE_INFINITY;

    const { req, res } = makeReqRes({
      type: 'help_open',
      boardType: '  square8  ',
      numPlayers: 2,
      payload: nestedPayload,
    });

    handleRulesUxTelemetry(req, res);

    expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
    const recorded = mockRecordRulesUxEvent.mock.calls[0][0] as {
      boardType: string;
      payload?: Record<string, unknown>;
    };
    expect(recorded.boardType).toBe('square8');
    expect(recorded.payload?.good).toBe(1);
    expect('badNaN' in (recorded.payload ?? {})).toBe(false);
    expect('badInf' in (recorded.payload ?? {})).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(recorded.payload ?? {}, '__proto__')).toBe(false);
    expect(Object.prototype.hasOwnProperty.call(recorded.payload ?? {}, 'constructor')).toBe(false);
    expect(recorded.payload?.arr).toBeUndefined();
  });

  it('enforces UTF-8 byte length limit on nested payload rather than UTF-16 code unit count', () => {
    // 2000 3-byte UTF-8 chars = 6000 bytes > 4096 bytes, while UTF-16 length is ~2010 < 4096
    const multiByte = '€'.repeat(2000);
    const { req, res } = makeReqRes({
      type: 'help_open',
      boardType: 'square8',
      numPlayers: 2,
      payload: { note: multiByte },
    });

    handleRulesUxTelemetry(req, res);

    expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
    const recorded = mockRecordRulesUxEvent.mock.calls[0][0] as {
      payload?: Record<string, unknown>;
    };
    expect(recorded.payload).toBeUndefined();
  });
});

describe('difficultyCalibrationTelemetry safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('rejects oversized bodies (> 8KB) with 413 PAYLOAD_TOO_LARGE', () => {
    const req = {
      body: {
        type: 'difficulty_calibration_game_started',
        boardType: 'square8',
        numPlayers: 2,
        difficulty: 4,
        isCalibrationOptIn: true,
        padding: 'x'.repeat(9000),
      },
      get: jest.fn(() => undefined),
    } as unknown as Request;
    const res = {
      status: jest.fn().mockReturnThis(),
      send: jest.fn(),
    } as unknown as Response;

    expect(() => handleDifficultyCalibrationTelemetry(req, res)).toThrow(
      expect.objectContaining({ statusCode: 413 })
    );
    expect(mockRecordDifficultyCalibrationEvent).not.toHaveBeenCalled();
  });
});
