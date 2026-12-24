import { StrictMode } from 'react';
import { act, renderHook } from '@testing-library/react';
import { useSandboxMoveHandlers } from '../../../src/client/hooks/useSandboxMoveHandlers';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';

const from = { x: 3, y: 4 };
const to = { x: 3, y: 2 };
const next = { x: 3, y: 0 };

function pending<T = void>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

function board() {
  const click = pending();
  const state = {
    board: { stacks: new Map([['3,4', { controllingPlayer: 1 }]]) },
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    gameStatus: 'active',
    moveHistory: [] as { type: string; player: number }[],
    history: [],
    players: [{ playerNumber: 1, ringsInHand: 1 }],
  };
  const engine = {
    getGameState: () => state,
    getValidLandingPositionsForCurrentPlayer: jest.fn(() => [to]),
    getLegalPlacementCounts: () => [1],
    getChainCaptureContextForCurrentPlayer: () => ({ from: to, landings: [next] }),
    getValidMoves: jest.fn(() => [{ type: 'move_stack', from, to }]),
    handleHumanCellClick: jest.fn(() => click.promise),
    applyCanonicalMove: jest.fn(() => click.promise),
  };
  return { click, state, engine, instance: engine as unknown as ClientSandboxEngine };
}

function setup(selected?: typeof from, initialEngine?: ClientSandboxEngine) {
  const first = board();
  const ui = {
    setSelected: jest.fn(),
    setValidTargets: jest.fn(),
    bumpSandboxTurn: jest.fn(),
    setSandboxStateVersion: jest.fn(),
    maybeRunSandboxAiIfNeeded: jest.fn(),
    triggerInvalidMove: jest.fn(),
  };
  const choice = pending<unknown>();
  const requestRecoveryChoice = jest.fn().mockReturnValue(choice.promise);
  const hook = renderHook(
    (sandboxEngine: ClientSandboxEngine | null) =>
      useSandboxMoveHandlers({
        sandboxEngine,
        selected,
        validTargets: [to],
        ...ui,
        requestRecoveryChoice,
        analyzeInvalidMove: jest.fn(),
      }),
    { initialProps: initialEngine ?? first.instance, wrapper: StrictMode }
  );
  function replace() {
    hook.rerender(board().instance);
    // Some actions clear selection immediately, before waiting for the engine.
    for (const update of Object.values(ui)) update.mockClear();
  }
  function expectNoUpdates() {
    for (const update of Object.values(ui)) expect(update).not.toHaveBeenCalled();
  }
  return { ...first, hook, ui, replace, expectNoUpdates, choice, requestRecoveryChoice };
}

describe('sandbox click ownership', () => {
  it('publishes the first real ring placement in StrictMode', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    const { hook, ui } = setup(undefined, engine);
    await act(async () => hook.result.current.handleRingPlacementClick(from));
    expect(engine.getGameState().moveHistory.map((move) => move.type)).toEqual(['place_ring']);
    expect(ui.setSelected).toHaveBeenCalledWith(from);
    expect(ui.setValidTargets).toHaveBeenCalledWith(expect.arrayContaining([to]));
    expect(ui.bumpSandboxTurn).toHaveBeenCalledTimes(1);
  });

  it('preserves an in-flight placement across ordinary renders in StrictMode', async () => {
    const { hook, instance, click, ui } = setup();
    act(() => hook.result.current.handleRingPlacementClick(from));
    hook.rerender(instance);
    await act(async () => click.resolve());
    expect(ui.setSelected).toHaveBeenCalledWith(from);
    expect(ui.setValidTargets).toHaveBeenCalledWith([to]);
    expect(ui.bumpSandboxTurn).toHaveBeenCalledTimes(1);
    expect(ui.maybeRunSandboxAiIfNeeded).toHaveBeenCalledTimes(1);
  });

  it.each(['replace', 'unmount', 'restore'])('retires a placement on %s', async (action) => {
    const { hook, instance, click, engine, replace, expectNoUpdates } = setup();
    act(() => hook.result.current.handleRingPlacementClick(from));
    expect(engine.handleHumanCellClick).toHaveBeenCalledWith(from);
    if (action === 'unmount') hook.unmount();
    else {
      replace();
      if (action === 'restore') hook.rerender(instance);
    }
    await act(async () => click.resolve());
    expectNoUpdates();
  });

  it.each(['after placement', 'target', 'capture', 'chain'] as const)(
    'drops late %s follow-up',
    async (path) => {
      const { hook, state, engine, click, replace, expectNoUpdates } = setup(from);
      const actions = hook.result.current;
      if (path === 'after placement') state.moveHistory.push({ type: 'place_ring', player: 1 });
      if (path === 'capture') {
        state.currentPhase = 'capture';
        engine.getValidMoves.mockReturnValue([{ type: 'overtaking_capture', from, to }]);
      }
      const handler = {
        'after placement': actions.handleRingPlacementClick,
        target: actions.handleTargetClick,
        capture: actions.handleFirstClick,
        chain: actions.handleChainCaptureClick,
      }[path];
      act(() => handler(to));
      expect(engine.handleHumanCellClick).toHaveBeenCalledWith(to);
      replace();
      state.currentPhase = 'chain_capture';
      await act(async () => click.resolve());
      expectNoUpdates();
    }
  );

  it('never submits a second action after the skipped placement loses its board', async () => {
    const { hook, engine, click, replace, expectNoUpdates } = setup(from);
    act(() => hook.result.current.handleRingPlacementClick(to));
    expect(engine.applyCanonicalMove).toHaveBeenCalledWith(
      expect.objectContaining({ type: 'skip_placement' })
    );
    replace();
    await act(async () => click.resolve());
    expect(engine.applyCanonicalMove).toHaveBeenCalledTimes(1);
    expectNoUpdates();
  });

  it.each(['movement', 'recovery'])('drops a late canonical %s result', async (path) => {
    const { hook, engine, click, replace, expectNoUpdates } = setup(from);
    if (path === 'movement') {
      engine.applyCanonicalMove.mockResolvedValueOnce(undefined);
      await act(async () => hook.result.current.handleRingPlacementClick(to));
      expect(engine.applyCanonicalMove).toHaveBeenCalledTimes(2);
    } else {
      engine.getValidMoves.mockReturnValue([{ type: 'recovery_slide', from, to }]);
      act(() => hook.result.current.handleTargetClick(to));
      expect(engine.applyCanonicalMove).toHaveBeenCalledTimes(1);
    }
    replace();
    await act(async () => click.resolve());
    expectNoUpdates();
  });

  it('ignores a recovery answer delivered to a previous board', async () => {
    const { hook, engine, choice, requestRecoveryChoice, replace, expectNoUpdates } = setup(from);
    const slide = { type: 'recovery_slide', from, to };
    engine.getValidMoves.mockReturnValue([slide, { ...slide }]);
    act(() => hook.result.current.handleTargetClick(to));
    expect(requestRecoveryChoice).toHaveBeenCalledTimes(1);
    replace();
    await act(async () => choice.resolve(slide));
    expect(engine.applyCanonicalMove).not.toHaveBeenCalled();
    expectNoUpdates();
  });

  it('ignores an old listener after a board is replaced', () => {
    const { hook, engine, replace, expectNoUpdates } = setup();
    const staleClick = hook.result.current.handleRingPlacementClick;
    replace();
    act(() => staleClick(from));
    expect(engine.handleHumanCellClick).not.toHaveBeenCalled();
    expectNoUpdates();
  });
});
