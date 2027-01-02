/**
 * The five requests by which the AI service picks an option (line reward, ring
 * elimination, region order, line order, capture direction) follow one pattern:
 * same request, logs, metrics, cancellation and errors. Only names differ.
 */

const mockPost = jest.fn();
jest.mock('axios', () => {
  const create = () => ({
    post: mockPost,
    get: jest.fn(),
    delete: jest.fn(),
    interceptors: { request: { use: jest.fn() }, response: { use: jest.fn() } },
  });
  return { __esModule: true, default: { create }, create };
});

const mockMetrics = {
  recordAIRequest: jest.fn(),
  recordAIRequestDuration: jest.fn(),
  recordAIRequestLatencyMs: jest.fn(),
  recordAIRequestTimeout: jest.fn(),
  recordAIChoiceRequest: jest.fn(),
  recordAIChoiceLatencyMs: jest.fn(),
};
jest.mock('../../../src/server/services/MetricsService', () => ({
  __esModule: true,
  getMetricsService: () => mockMetrics,
}));

const mockWireState = { wire: 'state' };
jest.mock('../../../src/server/services/pythonWire', () => ({
  ...jest.requireActual('../../../src/server/services/pythonWire'),
  toPythonWireGameState: () => mockWireState,
}));

import {
  AIServiceClient,
  AIType,
  type AIServiceRequestOptions,
} from '../../../src/server/services/AIServiceClient';
import { logger } from '../../../src/server/utils/logger';
import type { GameState } from '../../../src/shared/types/game';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';

type ChoiceMethod = (
  gameState: GameState | null,
  playerNumber: number,
  difficulty: number | undefined,
  aiType: AIType | undefined,
  options: unknown[],
  requestOptions?: AIServiceRequestOptions
) => Promise<unknown>;

const CHOICES = [
  ['getLineRewardChoice', 'line_reward_option'],
  ['getRingEliminationChoice', 'ring_elimination'],
  ['getRegionOrderChoice', 'region_order'],
  ['getLineOrderChoice', 'line_order'],
  ['getCaptureDirectionChoice', 'capture_direction'],
] as const;

const OPTIONS = [{ id: 'first' }, { id: 'second' }];
const ANSWER = { selectedOption: OPTIONS[1], aiType: 'heuristic', difficulty: 6 };
const STATE = { id: 'game' } as GameState;

describe.each(CHOICES)('AIServiceClient.%s', (method, name) => {
  let info: jest.SpyInstance;
  let error: jest.SpyInstance;
  let ask: ChoiceMethod;

  const expectNoMetrics = (): void => {
    for (const record of Object.values(mockMetrics)) {
      expect(record).not.toHaveBeenCalled();
    }
  };

  const expectFailureMetrics = (outcome: 'timeout' | 'error'): void => {
    const time = expect.any(Number);
    expect(mockMetrics.recordAIRequest.mock.calls).toEqual([['error']]);
    expect(mockMetrics.recordAIRequestDuration.mock.calls).toEqual([['python', '4', time]]);
    expect(mockMetrics.recordAIRequestLatencyMs.mock.calls).toEqual([[time, outcome]]);
    expect(mockMetrics.recordAIChoiceRequest.mock.calls).toEqual([[name, outcome]]);
    expect(mockMetrics.recordAIChoiceLatencyMs.mock.calls).toEqual([[name, time, outcome]]);
    expect(mockMetrics.recordAIRequestTimeout).toHaveBeenCalledTimes(outcome === 'timeout' ? 1 : 0);
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockPost.mockReset();
    mockPost.mockResolvedValue({ data: ANSWER });
    info = jest.spyOn(logger, 'info').mockImplementation(() => logger);
    error = jest.spyOn(logger, 'error').mockImplementation(() => logger);
    const client = new AIServiceClient('http://ai.test');
    ask = (client[method] as unknown as ChoiceMethod).bind(client);
  });

  afterEach(() => {
    info.mockRestore();
    error.mockRestore();
  });

  it('sends the position and the options, and returns the answer', async () => {
    await expect(ask(STATE, 2, 4, AIType.HEURISTIC, OPTIONS)).resolves.toBe(ANSWER);
    expect(mockPost.mock.calls).toEqual([
      [
        `/ai/choice/${name}`,
        {
          game_state: mockWireState,
          player_number: 2,
          difficulty: 4,
          ai_type: AIType.HEURISTIC,
          options: OPTIONS,
        },
      ],
    ]);
  });

  it('leaves out what it does not know and asks at difficulty 5 by default', async () => {
    await ask(null, 1, undefined, undefined, OPTIONS);
    expect(mockPost.mock.calls).toEqual([
      [`/ai/choice/${name}`, { player_number: 1, difficulty: 5, options: OPTIONS }],
    ]);
    expect(Object.keys(mockPost.mock.calls[0][1])).toEqual([
      'player_number',
      'difficulty',
      'options',
    ]);
  });

  it('logs and counts a success', async () => {
    await ask(STATE, 2, 4, AIType.HEURISTIC, OPTIONS);
    expect(info.mock.calls).toEqual([
      [
        `Requesting AI ${name} choice`,
        { playerNumber: 2, difficulty: 4, aiType: AIType.HEURISTIC, options: OPTIONS },
      ],
      [
        `AI ${name} choice received`,
        { playerNumber: 2, difficulty: 6, aiType: 'heuristic', selectedOption: OPTIONS[1] },
      ],
    ]);
    const time = expect.any(Number);
    expect(mockMetrics.recordAIRequest.mock.calls).toEqual([['success']]);
    expect(mockMetrics.recordAIRequestDuration.mock.calls).toEqual([['python', '4', time]]);
    expect(mockMetrics.recordAIRequestLatencyMs.mock.calls).toEqual([[time, 'success']]);
    expect(mockMetrics.recordAIChoiceRequest.mock.calls).toEqual([[name, 'success']]);
    expect(mockMetrics.recordAIChoiceLatencyMs.mock.calls).toEqual([[name, time, 'success']]);
    expect(mockMetrics.recordAIRequestTimeout).not.toHaveBeenCalled();
    expect(error).not.toHaveBeenCalled();
  });

  it.each([
    ['a timeout', { aiErrorType: 'timeout' }, 'timeout'],
    ['another failure', { aiErrorType: 'server_error' }, 'error'],
    ['a failure without a type', {}, 'error'],
  ] as const)('reports %s', async (_case, extra, outcome) => {
    const failure = Object.assign(new Error('no answer'), extra);
    mockPost.mockRejectedValue(failure);
    await expect(ask(STATE, 2, 4, undefined, OPTIONS)).rejects.toThrow(
      new Error(`AI Service failed to choose ${name}: no answer`)
    );
    expect(error.mock.calls).toEqual([
      [`Failed to get ${name} choice from AI service`, { playerNumber: 2, error: failure }],
    ]);
    expectFailureMetrics(outcome);
  });

  it('names a failure that is not an Error', async () => {
    mockPost.mockRejectedValue({});
    await expect(ask(STATE, 2, 4, undefined, OPTIONS)).rejects.toThrow(
      new Error(`AI Service failed to choose ${name}: Unknown error`)
    );
  });

  it('hands the abort signal to the request', async () => {
    const { signal } = new AbortController();
    await ask(STATE, 2, 4, undefined, OPTIONS, { signal });
    expect(mockPost.mock.calls[0]).toHaveLength(3);
    expect(mockPost.mock.calls[0][2].signal).toBe(signal);
  });

  it('sends nothing when it was canceled or aborted before', async () => {
    const source = createCancellationSource();
    source.cancel('left');
    await expect(
      ask(STATE, 2, 4, undefined, OPTIONS, { token: source.token })
    ).rejects.toMatchObject({
      message: expect.stringContaining(`before dispatching AIServiceClient.${method}`),
    });

    const controller = new AbortController();
    controller.abort();
    await expect(
      ask(STATE, 2, 4, undefined, OPTIONS, { signal: controller.signal })
    ).rejects.toMatchObject({ name: 'AbortError' });

    expect(mockPost).not.toHaveBeenCalled();
    expectNoMetrics();
  });

  it('counts nothing when it is canceled while it waits', async () => {
    const source = createCancellationSource();
    mockPost.mockImplementation(async () => {
      source.cancel('left');
      return { data: ANSWER };
    });
    await expect(
      ask(STATE, 2, 4, undefined, OPTIONS, { token: source.token })
    ).rejects.toMatchObject({
      message: expect.stringContaining(`during AIServiceClient.${method}`),
    });
    expect(error).not.toHaveBeenCalled();
    expectNoMetrics();
  });

  it('counts nothing when it is aborted while it waits', async () => {
    const controller = new AbortController();
    mockPost.mockImplementation(async () => {
      controller.abort();
      throw new Error('socket closed');
    });
    await expect(
      ask(STATE, 2, 4, undefined, OPTIONS, { signal: controller.signal })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(error).not.toHaveBeenCalled();
    expectNoMetrics();
  });
});
