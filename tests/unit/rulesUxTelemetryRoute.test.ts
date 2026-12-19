import type { Request, Response } from 'express';
import { handleRulesUxTelemetry } from '../../src/server/routes/rulesUxTelemetry';
import { getMetricsService } from '../../src/server/services/MetricsService';

// Jest hoists jest.mock calls, so we can define the mock function in outer scope
// and have it injected into the mocked MetricsService module. The `mock*` prefix
// keeps Jest's ESM transform happy for out-of-scope variables.
const mockRecordRulesUxEvent = jest.fn();

jest.mock('../../src/server/services/MetricsService', () => ({
  __esModule: true,
  getMetricsService: jest.fn(() => ({
    recordRulesUxEvent: mockRecordRulesUxEvent,
  })),
}));

describe('rulesUxTelemetry route handler', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockRecordRulesUxEvent.mockReset();
  });

  it('forwards a valid RulesUxEventPayload to MetricsService and returns 204', () => {
    const req = {
      get: jest.fn().mockReturnValue('0'),
      body: {
        type: 'rules_help_open',
        boardType: 'square8',
        numPlayers: 2,
        topic: 'active_no_moves',
      },
    } as Partial<Request> as Request;

    const status = jest.fn().mockReturnThis();
    const send = jest.fn();
    const res = { status, send } as Partial<Response> as Response;

    handleRulesUxTelemetry(req, res);

    expect(getMetricsService).toHaveBeenCalledTimes(1);
    expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
    expect(mockRecordRulesUxEvent).toHaveBeenCalledWith(
      expect.objectContaining({
        type: 'rules_help_open',
        boardType: 'square8',
        numPlayers: 2,
        topic: 'active_no_moves',
      })
    );

    expect(status).toHaveBeenCalledWith(204);
    expect(send).toHaveBeenCalledWith();
  });

  it('throws a 400-level error and does not record metrics when payload is invalid', () => {
    const req = {
      get: jest.fn().mockReturnValue('0'),
      body: {
        // Missing "type" and invalid numPlayers to exercise validation path.
        boardType: 'square8',
        numPlayers: 0,
      },
    } as Partial<Request> as Request;

    const res = {} as Partial<Response> as Response;

    let thrown: unknown;
    try {
      handleRulesUxTelemetry(req, res);
    } catch (err) {
      thrown = err;
    }

    expect(thrown).toBeDefined();
    const anyError = thrown as { statusCode?: number };
    // The route uses createError with an explicit 400 status code.
    expect(anyError.statusCode).toBe(400);
    expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
  });

  describe('request body size limit', () => {
    const MAX = 8192;

    const validBody = (extra: Record<string, unknown> = {}) => ({
      type: 'rules_help_open',
      boardType: 'square8',
      numPlayers: 2,
      topic: 'active_no_moves',
      ...extra,
    });

    // Serialised size well over the limit; the handler would otherwise just ignore the extra key.
    const oversizedBody = () => validBody({ filler: 'x'.repeat(MAX + 100) });

    const makeReq = (contentLength: string | undefined, body: unknown): Request =>
      ({
        get: jest.fn((name: string) =>
          name.toLowerCase() === 'content-length' ? contentLength : undefined
        ),
        body,
      }) as Partial<Request> as Request;

    const makeRes = () => {
      const status = jest.fn().mockReturnThis();
      const send = jest.fn();
      return { res: { status, send } as Partial<Response> as Response, status, send };
    };

    const run = (req: Request, res: Response): unknown => {
      try {
        handleRulesUxTelemetry(req, res);
      } catch (err) {
        return err;
      }
      return undefined;
    };

    const expectPayloadTooLarge = (thrown: unknown) => {
      expect(thrown).toBeDefined();
      // createError normalises the unregistered 'PAYLOAD_TOO_LARGE' code, so assert on
      // the status and message rather than on the code string.
      expect(thrown).toMatchObject({ statusCode: 413, message: 'Request body too large' });
    };

    it('rejects an oversized body with a truthful Content-Length', () => {
      const body = oversizedBody();
      const size = Buffer.byteLength(JSON.stringify(body));
      const { res, status } = makeRes();

      expectPayloadTooLarge(run(makeReq(String(size), body), res));
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
      expect(status).not.toHaveBeenCalled();
    });

    it('rejects an oversized body when no Content-Length header is sent', () => {
      const { res, status } = makeRes();

      expectPayloadTooLarge(run(makeReq(undefined, oversizedBody()), res));
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
      expect(status).not.toHaveBeenCalled();
    });

    it('rejects an oversized body when Content-Length understates the size', () => {
      const { res } = makeRes();

      expectPayloadTooLarge(run(makeReq('100', oversizedBody()), res));
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
    });

    it('rejects an oversized body when Content-Length is non-numeric', () => {
      const { res } = makeRes();

      expectPayloadTooLarge(run(makeReq('abc', oversizedBody()), res));
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
    });

    it('rejects a body that cannot be serialised', () => {
      const circular: Record<string, unknown> = validBody();
      circular.self = circular;
      const { res } = makeRes();

      expectPayloadTooLarge(run(makeReq(undefined, circular), res));
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
    });

    it('accepts a small body when Content-Length is non-numeric', () => {
      const { res, status, send } = makeRes();

      expect(run(makeReq('abc', validBody()), res)).toBeUndefined();
      expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
      expect(status).toHaveBeenCalledWith(204);
      expect(send).toHaveBeenCalledWith();
    });

    it('accepts and records once a valid body just under the limit', () => {
      // Pad the serialised body to just under MAX; filler is ignored by coercion.
      const base = Buffer.byteLength(JSON.stringify(validBody({ filler: '' })));
      const body = validBody({ filler: 'x'.repeat(MAX - base - 10) });
      const size = Buffer.byteLength(JSON.stringify(body));
      expect(size).toBeLessThanOrEqual(MAX);
      expect(size).toBeGreaterThan(MAX - 50);
      const { res, status } = makeRes();

      expect(run(makeReq(String(size), body), res)).toBeUndefined();
      expect(mockRecordRulesUxEvent).toHaveBeenCalledTimes(1);
      expect(mockRecordRulesUxEvent).toHaveBeenCalledWith(
        expect.objectContaining({ type: 'rules_help_open', boardType: 'square8', numPlayers: 2 })
      );
      expect(status).toHaveBeenCalledWith(204);
    });
  });
});
