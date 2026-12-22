import { act, renderHook } from '@testing-library/react';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import {
  useSandboxDecisionHandlers,
  type UseSandboxDecisionHandlersOptions,
} from '../../../src/client/hooks/useSandboxDecisionHandlers';
import type { Move, PlayerChoice, PlayerChoiceResponseFor } from '../../../src/shared/types/game';

const cell = { x: 3, y: 2 };
const stack = { x: 5, y: 4 };
const common = { id: 'same-tick', gameId: 'board', playerNumber: 1, prompt: 'Choose' };
const payment = {
  ...common,
  type: 'ring_elimination',
  options: [
    { stackPosition: stack, capHeight: 1, totalHeight: 1, ringsToEliminate: 1, moveId: 'pay' },
  ],
} satisfies PlayerChoice;

function setup() {
  const wake = jest.fn();
  const bump = jest.fn();
  const resolver: UseSandboxDecisionHandlersOptions['choiceResolverRef'] = { current: null };
  const { result, unmount } = renderHook(
    () => ({
      sandbox: useSandbox(),
      handlers: useSandboxDecisionHandlers({
        choiceResolverRef: resolver,
        maybeRunSandboxAiIfNeeded: wake,
        bumpSandboxTurn: bump,
      }),
    }),
    { wrapper: SandboxProvider }
  );

  // As in the human sandbox host, each request publishes its own choice and
  // resolves a promise. The engine can ask again before the next timer tick.
  function requestChoice<C extends PlayerChoice>(choice: C): Promise<PlayerChoiceResponseFor<C>> {
    if (choice.type === 'capture_direction') result.current.sandbox.setSandboxCaptureChoice(choice);
    else result.current.sandbox.setSandboxPendingChoice(choice);
    return new Promise((resolve) => {
      resolver.current = jest.fn((response: PlayerChoiceResponseFor<PlayerChoice>) =>
        resolve(response as PlayerChoiceResponseFor<C>)
      );
    });
  }
  function start() {
    act(() => {
      result.current.sandbox.setSandboxPendingChoice(null);
      result.current.sandbox.initLocalSandboxEngine({
        boardType: 'square8',
        numPlayers: 2,
        playerTypes: ['human', 'human'],
        interactionHandler: { requestChoice },
      });
    });
  }
  start();
  return { result, requestChoice, start, wake, bump, resolver, unmount };
}

describe('sandbox decision handoff', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it.each([false, true])(
    'keeps the next territory payment visible (overlap=%s)',
    async (overlap) => {
      const { result, wake, resolver } = setup();
      const engine = result.current.sandbox.sandboxEngine;
      if (!engine) throw new Error('Expected a configured sandbox');
      const delegate = engine['getOrchestratorAdapter']()['createProcessingDelegates']();
      const base = { player: 1, moveNumber: 1, timestamp: new Date(), thinkTime: 0 };
      const regions: Move[] = [cell, { x: 6, y: 6 }].map((to, index) => ({
        ...base,
        id: 'region-' + index,
        type: 'choose_territory_option',
        to,
        disconnectedRegions: [
          {
            spaces: overlap && index ? [to, cell] : [to],
            controllingPlayer: 1,
            isDisconnected: true,
          },
        ],
      }));
      const pay: Move = { ...base, id: 'pay', type: 'eliminate_rings_from_stack', to: stack };
      const selected = jest.fn();
      const completed = jest.fn();
      act(() => {
        // Feed synthetic decisions through the real human mapping and response path.
        void delegate
          .resolveDecision({
            player: 1,
            type: 'region_order',
            options: regions,
            context: { description: 'Region' },
          })
          .then((chosen) => {
            selected(chosen);
            return delegate.resolveDecision({
              player: 1,
              type: 'elimination_target',
              options: [pay],
              context: { description: 'Payment' },
            });
          })
          .then(completed);
      });
      act(() => {
        expect(result.current.handlers.handleDecisionClick(cell)).toBe(true);
      });
      if (overlap) {
        const prompt = result.current.handlers.territoryRegionPrompt;
        if (!prompt) throw new Error('Expected a region choice dialog');
        expect(prompt.options).toHaveLength(2);
        act(() => result.current.handlers.confirmTerritoryRegionPrompt(prompt.options[0]));
      }
      await act(async () => {});
      const next = result.current.sandbox.sandboxPendingChoice;
      const answer = resolver.current;
      expect(selected).toHaveBeenCalledWith(regions[0]);
      expect(next?.type).toBe('ring_elimination');
      expect(typeof answer).toBe('function');
      act(() => {
        jest.advanceTimersByTime(0);
      });
      expect(result.current.sandbox.sandboxPendingChoice).toBe(next);
      expect(resolver.current).toBe(answer);
      expect(wake).not.toHaveBeenCalled();
      await act(async () => {
        expect(result.current.handlers.handleDecisionClick(stack)).toBe(true);
      });
      act(() => {
        jest.advanceTimersByTime(0);
      });
      expect(completed).toHaveBeenCalledWith(pay);
      expect(answer).toHaveBeenCalledTimes(1);
      expect(result.current.sandbox.sandboxPendingChoice).toBeNull();
      expect(result.current.sandbox.sandboxStateVersion).toBeGreaterThan(0);
      expect(wake).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['line', 'elimination'])('keeps a follow-up with a reused id after %s', async (kind) => {
    const { result, requestChoice, wake } = setup();
    const first: PlayerChoice =
      kind === 'line'
        ? {
            ...common,
            type: 'line_reward_option',
            options: [
              'option_1_collapse_all_and_eliminate',
              'option_2_min_collapse_no_elimination',
            ],
            segments: [{ positions: [stack], isCollapseAll: true, optionId: 'all' }],
          }
        : payment;
    const next = { ...payment };
    act(() => {
      void requestChoice(first).then(() => requestChoice(next));
    });
    await act(async () => {
      expect(result.current.handlers.handleDecisionClick(stack)).toBe(true);
    });
    expect(result.current.sandbox.sandboxPendingChoice).toBe(next);
    act(() => {
      jest.advanceTimersByTime(0);
    });
    expect(result.current.sandbox.sandboxPendingChoice).toBe(next);
    expect(wake).not.toHaveBeenCalled();
  });

  it('clears the answered choice even if the next capture is answered before a timer tick', async () => {
    const { requestChoice, result, wake, bump } = setup();
    act(() => {
      void requestChoice(payment).then(() =>
        requestChoice({
          ...common,
          type: 'capture_direction',
          options: [{ targetPosition: stack, landingPosition: cell, capturedCapHeight: 1 }],
        })
      );
    });
    await act(async () => {
      expect(result.current.handlers.handleDecisionClick(stack)).toBe(true);
    });
    expect(result.current.sandbox.sandboxCaptureChoice?.type).toBe('capture_direction');
    expect(result.current.sandbox.sandboxPendingChoice).toBeNull();
    act(() => {
      expect(result.current.handlers.handleDecisionClick(cell)).toBe(true);
    });
    act(() => {
      jest.advanceTimersByTime(0);
    });
    expect(result.current.sandbox.sandboxCaptureChoice).toBeNull();
    expect(wake).toHaveBeenCalledTimes(1);
    expect(bump).toHaveBeenCalledTimes(1);
  });

  it.each(['replace', 'unmount'])('discards a deferred capture wake on %s', (action) => {
    const { requestChoice, result, start, unmount, wake, bump } = setup();
    act(() => {
      void requestChoice({
        ...common,
        type: 'capture_direction',
        options: [{ landingPosition: cell, targetPosition: stack, capturedCapHeight: 1 }],
      });
    });
    act(() => {
      expect(result.current.handlers.handleDecisionClick(cell)).toBe(true);
    });
    expect(result.current.sandbox.sandboxCaptureChoice).toBeNull();
    if (action === 'replace') start();
    else unmount();
    act(() => {
      jest.advanceTimersByTime(0);
    });
    expect(bump).not.toHaveBeenCalled();
    expect(wake).not.toHaveBeenCalled();
  });
});
