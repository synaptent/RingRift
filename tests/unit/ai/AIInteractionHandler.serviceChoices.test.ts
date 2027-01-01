/**
 * The five choices of a computer player on their way from AIInteractionHandler
 * through AIEngine to the AI service client. They follow one pattern; only the
 * client method, the options and the local heuristic differ.
 */

const mockClient = {
  getLineRewardChoice: jest.fn(),
  getRingEliminationChoice: jest.fn(),
  getRegionOrderChoice: jest.fn(),
  getLineOrderChoice: jest.fn(),
  getCaptureDirectionChoice: jest.fn(),
};
jest.mock('../../../src/server/services/AIServiceClient', () => ({
  ...jest.requireActual('../../../src/server/services/AIServiceClient'),
  getAIServiceClient: () => mockClient,
}));

const mockMetrics = { recordAIChoiceRequest: jest.fn(), recordAIChoiceLatencyMs: jest.fn() };
jest.mock('../../../src/server/services/MetricsService', () => ({
  getMetricsService: () => mockMetrics,
}));

import { AIInteractionHandler } from '../../../src/server/game/ai/AIInteractionHandler';
import { globalAIEngine } from '../../../src/server/game/ai/AIEngine';
import { AIType } from '../../../src/server/services/AIServiceClient';
import { logger } from '../../../src/server/utils/logger';
import type { PlayerChoice } from '../../../src/shared/types/game';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';

const at = (x: number) => ({ x, y: 0 });
const stack = (moveId: string, capHeight: number) => ({
  moveId,
  stackPosition: at(capHeight),
  capHeight,
  totalHeight: capHeight,
  ringsToEliminate: capHeight,
});
const region = (moveId: string, size: number) => ({
  moveId,
  regionId: moveId,
  size,
  representativePosition: at(size),
});
const line = (moveId: string, length: number) => ({
  moveId,
  lineId: moveId,
  markerPositions: Array.from({ length }, (_, i) => at(i)),
});
const capture = (moveId: string, capturedCapHeight: number) => ({
  moveId,
  targetPosition: at(1),
  landingPosition: at(2),
  capturedCapHeight,
});

/** Type, client method, options (the local heuristic takes the second one, the service the first). */
const CASES: [PlayerChoice['type'], keyof typeof mockClient, unknown[]][] = [
  [
    'line_reward_option',
    'getLineRewardChoice',
    ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
  ],
  ['ring_elimination', 'getRingEliminationChoice', [stack('a', 3), stack('b', 1)]],
  ['region_order', 'getRegionOrderChoice', [region('a', 2), region('b', 5)]],
  ['line_order', 'getLineOrderChoice', [line('a', 3), line('b', 4)]],
  ['capture_direction', 'getCaptureDirectionChoice', [capture('a', 1), capture('b', 2)]],
];

describe.each(CASES)('computer player choice %s', (type, method, options) => {
  const choice = {
    id: 'choice-1',
    gameId: 'service-choices',
    playerNumber: 2,
    prompt: 'Choose',
    type,
    options,
  } as unknown as PlayerChoice;
  const ask = jest.mocked(mockClient[method]);
  const logged = { gameId: choice.gameId, playerNumber: 2, choiceId: choice.id, choiceType: type };
  let warn: jest.SpyInstance;

  const choose = async (handler = new AIInteractionHandler()): Promise<unknown> =>
    (await handler.requestChoice(choice)).selectedOption;

  const expectMetrics = (outcome: string): void => {
    expect(mockMetrics.recordAIChoiceRequest.mock.calls).toEqual([[type, outcome]]);
    expect(mockMetrics.recordAIChoiceLatencyMs.mock.calls).toEqual([
      [type, expect.any(Number), outcome],
    ]);
  };

  const useMode = (mode: 'service' | 'local_heuristic'): void =>
    globalAIEngine.createAIFromProfile(
      2,
      { difficulty: 4, mode, aiType: 'heuristic' },
      choice.gameId
    );

  beforeEach(() => {
    jest.clearAllMocks();
    ask.mockReset();
    ask.mockImplementation(async () => ({
      // A reply over HTTP is a copy, not the same object.
      selectedOption: JSON.parse(JSON.stringify(options[0])),
      aiType: 'heuristic',
      difficulty: 4,
    }));
    useMode('service');
    warn = jest.spyOn(logger, 'warn').mockImplementation(() => logger);
    jest.spyOn(logger, 'info').mockImplementation(() => logger);
    jest.spyOn(logger, 'error').mockImplementation(() => logger);
  });

  afterEach(() => {
    jest.restoreAllMocks();
    globalAIEngine.clearGame(choice.gameId);
  });

  it("takes the service's option", async () => {
    expect(await choose()).toBe(options[0]);
    expect(ask).toHaveBeenCalledTimes(1);
    expect(ask.mock.calls[0].slice(0, 5)).toEqual([null, 2, 4, AIType.HEURISTIC, options]);
    expect(ask.mock.calls[0][5]).toBeUndefined();
    expect(warn).not.toHaveBeenCalled();
    expect(logger.info).toHaveBeenCalledWith(`AI ${type} choice generated`, {
      playerNumber: 2,
      difficulty: 4,
      aiType: 'heuristic',
      selectedOption: options[0],
    });
    expectMetrics('success');
  });

  it('decides itself when the service names an unknown option', async () => {
    ask.mockResolvedValue({ selectedOption: 'unknown', aiType: 'heuristic', difficulty: 4 });
    expect(await choose()).toBe(options[1]);
    expect(warn.mock.calls).toEqual([
      [
        `AI service returned invalid option for ${type}; falling back to local heuristic`,
        { ...logged, optionsCount: 2, invalidOption: 'unknown' },
      ],
    ]);
    expectMetrics('fallback');
  });

  it.each([
    ['timeout', 'timeout'],
    ['server_error', 'fallback'],
    [undefined, 'fallback'],
  ])('decides itself when the service fails (%s)', async (aiErrorType, outcome) => {
    const failure = Object.assign(new Error('no answer'), aiErrorType && { aiErrorType });
    ask.mockRejectedValue(failure);
    expect(await choose()).toBe(options[1]);
    expect(logger.error).toHaveBeenCalledWith(`Failed to get ${type} choice from service`, {
      playerNumber: 2,
      error: 'no answer',
    });
    expect(warn.mock.calls).toEqual([
      [
        `AI service unavailable for ${type}; falling back to local heuristic`,
        { ...logged, error: 'no answer', aiErrorType },
      ],
    ]);
    expectMetrics(outcome);
  });

  it('does not ask the service in local mode', async () => {
    useMode('local_heuristic');
    expect(await choose()).toBe(options[1]);
    expect(ask).not.toHaveBeenCalled();
    expectMetrics('success');
  });

  it('decides itself for a player without a configuration', async () => {
    globalAIEngine.clearGame(choice.gameId);
    expect(await choose()).toBe(options[1]);
    expect(ask).not.toHaveBeenCalled();
    expect(warn.mock.calls[0][1]).toMatchObject({
      error: 'No AI configuration found for player number 2',
    });
    expectMetrics('fallback');
  });

  it('refuses a choice without options', async () => {
    const empty = { ...choice, options: [] } as unknown as PlayerChoice;
    await expect(new AIInteractionHandler().requestChoice(empty)).rejects.toThrow(
      `PlayerChoice[${type}] must have at least one option`
    );
    expect(logger.error).toHaveBeenCalledWith(
      `AIInteractionHandler received ${type} choice with no options`,
      { choiceId: choice.id, choiceType: type, playerNumber: 2 }
    );
    expect(ask).not.toHaveBeenCalled();
    expectMetrics('error');
  });

  it('hands the end of the game to the request', async () => {
    const session = createCancellationSource();
    session.cancel('game over');
    await choose(new AIInteractionHandler(session.token));
    expect(ask.mock.calls[0][5]).toMatchObject({
      token: { isCanceled: true, reason: 'game over' },
    });
  });

  it('decides nothing when the game ends while the service fails', async () => {
    const session = createCancellationSource();
    ask.mockImplementation(async () => {
      session.cancel('game over');
      throw new Error('stopped');
    });
    await expect(choose(new AIInteractionHandler(session.token))).rejects.toThrow('stopped');
    expect(warn).not.toHaveBeenCalled();
    expect(mockMetrics.recordAIChoiceRequest).not.toHaveBeenCalled();
  });
});
