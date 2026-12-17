/**
 * Sandbox: placing a ring and then clicking a landing cell records the turn as
 * the rules do — place_ring, then the move of that stack — without a
 * skip_placement in between. The click handler's "skip placement and move"
 * shortcut is only for a player who has not placed this turn; after a
 * placement it recorded place_ring, skip_placement, move_stack, which showed a
 * "Pass" the player never made and which neither the shared TS rules nor Python
 * accept on replay (skip_placement is not legal once the placement is made).
 *
 * Clicking the placed cell again adds a ring. That used to record a second
 * place_ring of one ring; the rules have one placement of 1-3 rings per turn,
 * so the turn is now recorded as one place_ring with the total.
 *
 * @jest-environment jsdom
 */

import { renderHook, act } from '@testing-library/react';
import { useSandboxMoveHandlers } from '../../../src/client/hooks/useSandboxMoveHandlers';
import type { UseSandboxMoveHandlersOptions } from '../../../src/client/hooks/useSandboxMoveHandlers';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../../src/client/sandbox/ClientSandboxEngine';
import type { Position } from '../../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  async requestChoice(choice) {
    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type,
      selectedOption: choice.options[0],
    } as unknown as Awaited<ReturnType<SandboxInteractionHandler['requestChoice']>>;
  },
};

async function flush() {
  for (let i = 0; i < 20; i++) {
    await Promise.resolve();
  }
}

function setup() {
  const engine = new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: handler,
  });
  let selected: Position | undefined;
  const options = (): UseSandboxMoveHandlersOptions => ({
    sandboxEngine: engine,
    selected,
    setSelected: ((p: Position | undefined) => {
      selected = p;
    }) as UseSandboxMoveHandlersOptions['setSelected'],
    validTargets: [],
    setValidTargets: jest.fn(),
    bumpSandboxTurn: jest.fn(),
    setSandboxStateVersion: jest.fn(),
    maybeRunSandboxAiIfNeeded: jest.fn(),
    requestRecoveryChoice: jest.fn(() => Promise.resolve('option1' as const)),
    analyzeInvalidMove: jest.fn(() => 'no_valid_move_here' as never),
    triggerInvalidMove: jest.fn(),
  });
  const hook = renderHook(() => useSandboxMoveHandlers(options()));
  return { engine, hook };
}

describe('sandbox place-then-move click flow', () => {
  let logSpy: jest.SpyInstance;
  beforeEach(() => {
    logSpy = jest.spyOn(console, 'log').mockImplementation(() => {});
  });
  afterEach(() => {
    logSpy.mockRestore();
  });

  it('records place_ring then move_stack, with no skip_placement', async () => {
    const { engine, hook } = setup();
    const d4 = { x: 3, y: 4 };
    const d6 = { x: 3, y: 2 };

    await act(async () => {
      hook.result.current.handleRingPlacementClick(d4);
      await flush();
    });
    hook.rerender();
    expect(engine.getGameState().moveHistory.map((m) => m.type)).toEqual(['place_ring']);

    await act(async () => {
      hook.result.current.handleRingPlacementClick(d6);
      await flush();
    });

    const state = engine.getGameState();
    const types = state.moveHistory.map((m) => m.type);
    expect(types).not.toContain('skip_placement');
    expect(types.slice(0, 2)).toEqual(['place_ring', 'move_stack']);
    const moved = state.moveHistory[1];
    expect(moved.from).toEqual(expect.objectContaining({ x: 3, y: 4 }));
    expect(moved.to).toEqual(expect.objectContaining({ x: 3, y: 2 }));
    expect(state.board.stacks.get('3,2')?.controllingPlayer).toBe(1);
    expect(state.board.stacks.has('3,4')).toBe(false);
  });

  it('records extra clicks on the placed cell as one place_ring with the total', async () => {
    const { engine, hook } = setup();
    const d4 = { x: 3, y: 4 };

    for (let i = 0; i < 3; i++) {
      await act(async () => {
        hook.result.current.handleRingPlacementClick(d4);
        await flush();
      });
      hook.rerender();
    }
    let state = engine.getGameState();
    expect(state.moveHistory.map((m) => [m.type, m.placementCount])).toEqual([['place_ring', 3]]);
    expect(state.board.stacks.get('3,4')?.rings).toEqual([1, 1, 1]);
    expect(state.players[0].ringsInHand).toBe(15);

    const d1 = { x: 3, y: 7 };
    await act(async () => {
      hook.result.current.handleRingPlacementClick(d1);
      await flush();
    });
    state = engine.getGameState();
    expect(state.moveHistory.slice(0, 2).map((m) => m.type)).toEqual(['place_ring', 'move_stack']);
    expect(state.board.stacks.get('3,7')?.rings).toEqual([1, 1, 1]);
  });
});
