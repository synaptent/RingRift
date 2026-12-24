import type { Request, Response } from 'express';
import { handleRulesUxTelemetry } from '../../src/server/routes/rulesUxTelemetry';

const mockRecordRulesUxEvent = jest.fn();

jest.mock('../../src/server/services/MetricsService', () => ({
  __esModule: true,
  getMetricsService: jest.fn(() => ({
    recordRulesUxEvent: mockRecordRulesUxEvent,
  })),
}));

describe('rulesUxTelemetry boardType cardinality guard', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  function makeReqRes(body: unknown): { req: Request; res: Response } {
    const req = {
      body,
      get: jest.fn().mockReturnValue(undefined),
    } as unknown as Request;
    const res = {
      status: jest.fn().mockReturnThis(),
      send: jest.fn(),
    } as unknown as Response;
    return { req, res };
  }

  it.each(['attacker-card-1', 'unknown', '__proto__', 'constructor', 'square99'])(
    'rejects unknown boardType %p with 400 to bound Prometheus label cardinality',
    (badBoard) => {
      const { req, res } = makeReqRes({
        type: 'rules_help_open',
        boardType: badBoard,
        numPlayers: 2,
      });

      expect(() => handleRulesUxTelemetry(req, res)).toThrow(
        expect.objectContaining({
          statusCode: 400,
          message: 'Invalid board type for rules UX telemetry',
        })
      );
      expect(mockRecordRulesUxEvent).not.toHaveBeenCalled();
    }
  );

  it.each(['square8', 'square19', 'hex8', 'hexagonal', '  square8  '])(
    'accepts valid BOARD_CONFIGS boardType %p and forwards trimmed canonical value',
    (validBoard) => {
      const { req, res } = makeReqRes({
        type: 'rules_help_open',
        boardType: validBoard,
        numPlayers: 2,
      });

      handleRulesUxTelemetry(req, res);
      expect(mockRecordRulesUxEvent).toHaveBeenCalledWith(
        expect.objectContaining({ boardType: validBoard.trim() })
      );
      expect(res.status).toHaveBeenCalledWith(204);
    }
  );
});
