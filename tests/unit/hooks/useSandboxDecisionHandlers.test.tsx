import { act, renderHook } from '@testing-library/react';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import {
  useSandboxDecisionHandlers,
  type UseSandboxDecisionHandlersOptions,
} from '../../../src/client/hooks/useSandboxDecisionHandlers';
import { useSandboxInteractions } from '../../../src/client/hooks/useSandboxInteractions';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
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

function overlappingRegions(id = common.id) {
  return {
    ...common,
    type: 'region_order',
    id,
    options: [cell, stack, { x: 6, y: 6 }].map((position, i) => ({
      regionId: 'region-' + i,
      size: i === 1 ? 2 : 1,
      representativePosition: position,
      moveId: 'choose-' + i,
      spaces: i === 1 ? [cell, stack] : [position],
    })),
  } satisfies PlayerChoice;
}

function openRegions() {
  const game = setup();
  const { result, requestChoice } = game;
  function open(choice = overlappingRegions()) {
    act(() => {
      void requestChoice(choice);
    });
    act(() => {
      expect(result.current.handlers.handleDecisionClick(cell)).toBe(true);
    });
    const { territoryRegionPrompt: prompt, ...handlers } = result.current.handlers;
    if (!prompt) throw new Error('Expected a territory dialog');
    return { choice, prompt, ...handlers };
  }
  return { ...game, open, first: open() };
}

describe('sandbox decision handoff', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('ignores a skip placeholder in an old map and accepts exactly the marked region', () => {
    const { requestChoice, resolver, result } = setup();
    const engine = result.current.sandbox.sandboxEngine;
    if (!engine) throw new Error('Expected a configured sandbox');
    const state = engine.getGameState();
    const origin = { x: 0, y: 0 };
    const old = { x: 0, y: 1 };
    state.board.territories.set('former', {
      spaces: [origin, old],
      controllingPlayer: 1,
      isDisconnected: true,
    });
    const read = jest.spyOn(engine, 'getGameState').mockReturnValue(state);
    const skip = { regionId: 'skip', size: 0, moveId: 'decline', representativePosition: origin };
    const claim = {
      regionId: 'area',
      size: 1,
      moveId: 'take',
      representativePosition: cell,
      spaces: [cell],
    };
    act(() => {
      void requestChoice({ ...common, type: 'region_order', options: [skip, claim] });
    });
    const reply = resolver.current;
    act(() => {
      expect(result.current.handlers.handleDecisionClick(old)).toBe(true);
    });
    expect(reply).not.toHaveBeenCalled();
    act(() => {
      result.current.handlers.handleDecisionClick(cell);
    });
    expect(reply).toHaveBeenCalledWith(expect.objectContaining({ selectedOption: claim }));
    read.mockRestore();
  });

  it('also accepts a valid choice from the territory map fallback', () => {
    const { requestChoice, resolver, result } = setup();
    const engine = result.current.sandbox.sandboxEngine;
    if (!engine) throw new Error('Expected a configured sandbox');
    const choice = overlappingRegions();
    const state = engine.getGameState();
    state.board.territories = new Map(
      choice.options.map((opt) => [
        opt.regionId,
        {
          spaces: opt.spaces,
          controllingPlayer: 1,
          isDisconnected: true,
        },
      ])
    );
    const spy = jest.spyOn(engine, 'getGameState').mockReturnValue(state);
    act(() => {
      void requestChoice({
        ...choice,
        options: choice.options.map((opt) => ({ ...opt, spaces: [] })),
      });
    });
    const reply = resolver.current;
    act(() => {
      result.current.handlers.handleDecisionClick(cell);
    });
    const prompt = result.current.handlers.territoryRegionPrompt;
    if (!prompt) throw new Error('Expected a region choice dialog');
    expect(prompt.options).toHaveLength(2);
    act(() => result.current.handlers.confirmTerritoryRegionPrompt(prompt.options[1]));
    expect(reply).toHaveBeenCalledWith(
      expect.objectContaining({ selectedOption: prompt.options[1] })
    );
    spy.mockRestore();
  });

  it.each(['other', common.id])('retires a prompt when the choice changes to %s', (id) => {
    const { result, requestChoice, resolver, first } = openRegions();
    const next = overlappingRegions(id);
    act(() => {
      void requestChoice(next);
    });
    expect(result.current.handlers.territoryRegionPrompt).toBeNull();
    const reply = resolver.current;
    act(() => first.confirmTerritoryRegionPrompt(first.prompt.options[0]));
    expect(reply).not.toHaveBeenCalled();
    expect(resolver.current).toBe(reply);
    expect(result.current.sandbox.sandboxPendingChoice).toBe(next);
  });

  it.each(['clear', 'reset', 'capture'])('releases board clicks after %s', (kind) => {
    const { result, requestChoice } = openRegions();
    act(() => {
      if (kind === 'clear') result.current.sandbox.setSandboxPendingChoice(null);
      if (kind === 'reset') result.current.sandbox.resetSandboxEngine();
      if (kind === 'capture') {
        void requestChoice({
          ...common,
          type: 'capture_direction',
          options: [{ targetPosition: stack, landingPosition: cell, capturedCapHeight: 1 }],
        });
      }
    });
    expect(result.current.handlers.territoryRegionPrompt).toBeNull();
  });

  it('ignores callbacks and options from an earlier game even if all IDs match', () => {
    const { result, resolver, first, start, open, wake } = openRegions();
    start();
    const next = open();
    const reply = resolver.current;
    act(() => {
      first.closeTerritoryRegionPrompt();
      first.confirmTerritoryRegionPrompt(first.prompt.options[0]);
      next.confirmTerritoryRegionPrompt(first.prompt.options[1]);
      next.confirmTerritoryRegionPrompt(next.choice.options[2]);
    });
    expect(reply).not.toHaveBeenCalled();
    expect(result.current.handlers.territoryRegionPrompt).toBe(next.prompt);
    expect(resolver.current).toBe(reply);
    act(() => next.confirmTerritoryRegionPrompt(next.prompt.options[1]));
    expect(reply).toHaveBeenCalledWith(
      expect.objectContaining({ selectedOption: next.choice.options[1] })
    );
    expect(result.current.handlers.territoryRegionPrompt).toBeNull();
    act(() => {
      jest.advanceTimersByTime(0);
    });
    expect(wake).toHaveBeenCalledTimes(1);
  });

  it('rejects confirmation after dismissal, then permits reopening on the same choice', () => {
    const { result, resolver, first } = openRegions();
    const reply = resolver.current;
    act(() => {
      first.closeTerritoryRegionPrompt();
      first.confirmTerritoryRegionPrompt(first.prompt.options[0]);
    });
    expect(reply).not.toHaveBeenCalled();
    expect(result.current.handlers.territoryRegionPrompt).toBeNull();
    act(() => {
      result.current.handlers.handleDecisionClick(cell);
    });
    const current = result.current.handlers;
    act(() => {
      first.closeTerritoryRegionPrompt();
      current.confirmTerritoryRegionPrompt(first.prompt.options[0]);
      current.confirmTerritoryRegionPrompt(first.prompt.options[1]);
    });
    expect(reply).toHaveBeenCalledTimes(1);
    expect(reply).toHaveBeenCalledWith(
      expect.objectContaining({ selectedOption: first.choice.options[0] })
    );
  });

  it('leaves a replacement resolver intact before React renders the next choice', () => {
    const { result, resolver, first, requestChoice } = openRegions();
    act(() => {
      void requestChoice(payment);
      first.confirmTerritoryRegionPrompt(first.prompt.options[0]);
    });
    expect(resolver.current).not.toHaveBeenCalled();
    expect(result.current.sandbox.sandboxPendingChoice).toBe(payment);
  });

  it('does not answer from an unmounted dialog', () => {
    const { resolver, first, unmount } = openRegions();
    const reply = resolver.current;
    unmount();
    act(() => first.confirmTerritoryRegionPrompt(first.prompt.options[0]));
    expect(reply).not.toHaveBeenCalled();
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

  it('keeps a shared line marker pending without waking the next player', async () => {
    const { result, requestChoice, resolver, wake, bump } = setup();
    const line = Array.from({ length: 5 }, (_, x) => ({ x, y: 2 }));
    const choice = {
      ...common,
      type: 'line_reward_option',
      options: ['option_2_min_collapse_no_elimination', 'option_2_min_collapse_no_elimination'],
      segments: [
        { optionId: 'left', positions: line.slice(0, 4), isCollapseAll: false },
        { optionId: 'right', positions: line.slice(1), isCollapseAll: false },
      ],
    } satisfies PlayerChoice;
    act(() => {
      void requestChoice(choice);
    });
    const answer = resolver.current;
    const click = (pos: typeof cell) =>
      act(() => {
        expect(result.current.handlers.handleDecisionClick(pos)).toBe(true);
      });
    click(line[2]);
    click(stack);
    await act(async () => {
      jest.advanceTimersByTime(0);
    });
    expect(answer).not.toHaveBeenCalled();
    expect(resolver.current).toBe(answer);
    expect(result.current.sandbox.sandboxPendingChoice).toBe(choice);
    expect(wake).not.toHaveBeenCalled();
    expect(bump).not.toHaveBeenCalled();
    click(line[4]);
    expect(answer).toHaveBeenCalledTimes(1);
    expect(answer).toHaveBeenCalledWith(expect.objectContaining({ selectedOption: 'right' }));
  });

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

function setupPayment() {
  const resolver: UseSandboxDecisionHandlersOptions['choiceResolverRef'] = { current: null };
  const { result } = renderHook(
    () => ({
      sandbox: useSandbox(),
      interactions: useSandboxInteractions({
        selected: undefined,
        setSelected: jest.fn(),
        validTargets: [stack],
        setValidTargets: jest.fn(),
        choiceResolverRef: resolver,
      }),
    }),
    { wrapper: SandboxProvider }
  );
  const interactionHandler = { requestChoice: jest.fn() };
  act(() => {
    const engine = result.current.sandbox.initLocalSandboxEngine({
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'human'],
      interactionHandler,
    });
    const state = engine.getGameState();
    state.currentPhase = 'territory_processing';
    state.currentPlayer = 1;
    state.gameStatus = 'active';
    state.board.collapsedSpaces.set('3,2', 1);
    state.players[0].territorySpaces = 1;
    state.players[0].ringsInHand -= 2;
    state.board.stacks.set('5,4', {
      position: stack,
      controllingPlayer: 1,
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
    });
    state.moveHistory = [
      {
        id: 'claim',
        moveNumber: 1,
        player: 1,
        timestamp: new Date(),
        thinkTime: 0,
        type: 'choose_territory_option',
        to: cell,
        disconnectedRegions: [{ controllingPlayer: 1, spaces: [cell], isDisconnected: true }],
      },
    ];
    engine.initFromSerializedState(
      serializeGameState(state),
      ['human', 'human'],
      interactionHandler
    );
  });
  const engine = result.current.sandbox.sandboxEngine;
  if (!engine) throw new Error('Expected the restored sandbox');
  const legal = engine.getValidMoves(1);
  expect(legal).toEqual([
    expect.objectContaining({ type: 'eliminate_rings_from_stack', to: stack }),
  ]);
  const highlight = {
    ...payment,
    gameId: engine.getGameState().id,
    id: 'derived-territory-elim-1',
    eliminationContext: 'territory',
    options: [
      {
        stackPosition: stack,
        moveId: legal[0].id,
        totalHeight: 2,
        capHeight: 2,
        ringsToEliminate: 2,
      },
    ],
  } satisfies PlayerChoice;
  act(() => result.current.sandbox.setSandboxPendingChoice(highlight));
  return { result, engine, resolver, highlight };
}

describe('sandbox territory payment after loading a position', () => {
  it.each([1, 2])(
    'records one canonical payment for %i click(s) on a derived target',
    async (count) => {
      const { engine, result } = setupPayment();
      await act(async () => {
        for (let i = 0; i < count; i++) result.current.interactions.handleCellClick(stack);
      });
      const state = engine.getGameState();
      expect(state.moveHistory.map((move) => move.type)).toEqual([
        'choose_territory_option',
        'eliminate_rings_from_stack',
      ]);
      expect(state.board.stacks.has('5,4')).toBe(false);
      expect(state.totalRingsEliminated).toBe(2);
      expect(result.current.sandbox.sandboxPendingChoice).toBeNull();
    }
  );

  it('leaves an unselected stack and the highlighted choice intact', async () => {
    const { engine, result, highlight } = setupPayment();
    await act(async () => {
      result.current.interactions.handleCellClick(cell);
    });
    expect(engine.getGameState().moveHistory).toHaveLength(1);
    expect(result.current.sandbox.sandboxPendingChoice).toBe(highlight);
  });

  it('uses a waiting resolver instead of applying a second move', async () => {
    const { engine, result, resolver, highlight } = setupPayment();
    const resolve = jest.fn();
    resolver.current = resolve;
    await act(async () => {
      result.current.interactions.handleCellClick(stack);
      result.current.interactions.handleCellClick(stack);
    });
    expect(resolve).toHaveBeenCalledTimes(1);
    expect(resolve).toHaveBeenCalledWith(
      expect.objectContaining({ selectedOption: highlight.options[0] })
    );
    expect(engine.getGameState().moveHistory).toHaveLength(1);
    expect(result.current.sandbox.sandboxPendingChoice).toBeNull();
  });

  it('keeps the next request published while applying the payment', async () => {
    const { engine, result, highlight } = setupPayment();
    const next = { ...highlight };
    await act(async () => {
      result.current.interactions.handleCellClick(stack);
      result.current.sandbox.setSandboxPendingChoice(next);
    });
    expect(result.current.sandbox.sandboxPendingChoice).toBe(next);
    expect(engine.getGameState().totalRingsEliminated).toBe(2);
  });
});
