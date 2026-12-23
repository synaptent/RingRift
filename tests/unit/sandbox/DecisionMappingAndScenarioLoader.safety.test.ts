/**
 * Safety & correctness regression tests for sandboxDecisionMapping and scenarioLoader.
 */

import {
  mapPendingDecisionToPlayerChoice,
  mapPlayerChoiceResponseToMove,
  buildRegionOrderChoice,
} from '../../../src/client/sandbox/sandboxDecisionMapping';
import { filterScenarios, loadCuratedScenarios } from '../../../src/client/sandbox/scenarioLoader';
import type { Move, PendingDecision } from '../../../src/shared/engine';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';

describe('sandboxDecisionMapping correctness invariants', () => {
  it('maps line_reward_option response option_2_min_collapse_no_elimination to the option 2 move (not options[0])', () => {
    const linePositions = [
      { x: 0, y: 0 },
      { x: 1, y: 0 },
      { x: 2, y: 0 },
      { x: 3, y: 0 },
      { x: 4, y: 0 },
    ];
    const opt1Move = {
      id: 'line-opt-1',
      type: 'choose_line_option',
      player: 1,
      formedLines: [{ player: 1, positions: linePositions, length: 5, direction: { x: 1, y: 0 } }],
      collapsedMarkers: linePositions,
    } as unknown as Move;
    const opt2Move = {
      id: 'line-opt-2',
      type: 'choose_line_option',
      player: 1,
      formedLines: [{ player: 1, positions: linePositions, length: 5, direction: { x: 1, y: 0 } }],
      collapsedMarkers: linePositions.slice(0, 4),
    } as unknown as Move;

    const decision: PendingDecision = {
      type: 'line_reward',
      player: 1,
      options: [opt1Move, opt2Move],
    } as unknown as PendingDecision;

    const chosen = mapPlayerChoiceResponseToMove(decision, {
      choiceId: 'c1',
      playerNumber: 1,
      choiceType: 'line_reward_option',
      selectedOption: 'option_2_min_collapse_no_elimination',
    });

    expect(chosen).toBe(opt2Move);
  });

  it('maps line_order selectedOption by moveId when selectedLineIndex is omitted', () => {
    const lineA = {
      id: 'line-a',
      type: 'process_line',
      player: 1,
      formedLines: [
        { player: 1, positions: [{ x: 0, y: 0 }], length: 1, direction: { x: 1, y: 0 } },
      ],
    } as unknown as Move;
    const lineB = {
      id: 'line-b',
      type: 'process_line',
      player: 1,
      formedLines: [
        { player: 1, positions: [{ x: 2, y: 2 }], length: 1, direction: { x: 1, y: 0 } },
      ],
    } as unknown as Move;

    const decision: PendingDecision = {
      type: 'line_order',
      player: 1,
      options: [lineA, lineB],
    } as unknown as PendingDecision;

    const chosen = mapPlayerChoiceResponseToMove(decision, {
      choiceId: 'c2',
      playerNumber: 1,
      choiceType: 'line_order',
      selectedOption: { lineId: 'line-1', markerPositions: [{ x: 2, y: 2 }], moveId: 'line-b' },
    });

    expect(chosen).toBe(lineB);
  });

  it('maps ring_elimination selectedOption by stackPosition even when moveId is omitted', () => {
    const elimA = {
      id: 'elim-a',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 1, y: 1 },
    } as unknown as Move;
    const elimB = {
      id: 'elim-b',
      type: 'eliminate_rings_from_stack',
      player: 1,
      to: { x: 4, y: 5 },
    } as unknown as Move;

    const decision: PendingDecision = {
      type: 'elimination_target',
      player: 1,
      options: [elimA, elimB],
    } as unknown as PendingDecision;

    const chosen = mapPlayerChoiceResponseToMove(decision, {
      choiceId: 'c3',
      playerNumber: 1,
      choiceType: 'ring_elimination',
      selectedOption: { stackPosition: { x: 4, y: 5 } },
    });

    expect(chosen).toBe(elimB);
  });

  it('does not treat missing collapsedMarkers and formedLines as collapse-all and maps skip_territory_processing cleanly in buildRegionOrderChoice', () => {
    const missingLineMove = {
      id: 'missing-line',
      type: 'choose_line_option',
      player: 1,
    } as unknown as Move;

    const choice = mapPendingDecisionToPlayerChoice(
      {
        type: 'line_reward',
        player: 1,
        options: [missingLineMove],
      } as unknown as PendingDecision,
      { gameId: 'g1', board: { stacks: new Map() } as never }
    );
    expect(choice.type).toBe('line_reward_option');
    if (choice.type === 'line_reward_option') {
      expect(choice.options[0]).toBe('option_2_min_collapse_no_elimination');
    }

    const skipMove = {
      id: 'skip-terr',
      type: 'skip_territory_processing',
      player: 1,
    } as unknown as Move;
    const regionChoice = buildRegionOrderChoice('g1', 1, [skipMove]);
    expect(regionChoice.options[0].regionId).toBe('skip');
  });
});

describe('scenarioLoader safety invariants', () => {
  it('handles malformed non-string tags or missing description in filterScenarios without throwing', () => {
    const scenarios = [
      {
        id: 's1',
        name: 'Valid Scenario',
        description: undefined as unknown as string,
        category: 'custom',
        tags: [123 as unknown as string, null as unknown as string, 'endgame'],
        boardType: 'square8',
        playerCount: 2,
        state: {} as never,
      },
    ] as LoadableScenario[];

    expect(() => filterScenarios(scenarios, { searchQuery: 'endgame' })).not.toThrow();
    expect(filterScenarios(scenarios, { searchQuery: 'endgame' })).toHaveLength(1);
    expect(filterScenarios(scenarios, { searchQuery: 'nonexistent' })).toHaveLength(0);
  });

  it('does not emit an unhandled rejection when readCatalog times out and aborts fetch', async () => {
    jest.useFakeTimers();
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason);
    };
    process.on('unhandledRejection', onUnhandled);

    const origFetch = global.fetch;
    global.fetch = jest.fn(
      (_url: unknown, init?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(new Error('AbortError'));
          });
        })
    ) as unknown as typeof fetch;

    try {
      const pending = loadCuratedScenarios();
      jest.advanceTimersByTime(8_500);
      const result = await pending;
      expect(result).toEqual([]);
      // Flush microtasks so any unhandled rejection from the aborted fetch fires
      await Promise.resolve();
      await Promise.resolve();
      expect(unhandled).toEqual([]);
    } finally {
      process.off('unhandledRejection', onUnhandled);
      global.fetch = origFetch;
      warnSpy.mockRestore();
      jest.useRealTimers();
    }
  });
});
