/** @jest-environment jsdom */

import { useRef, useState } from 'react';
import { act, renderHook } from '@testing-library/react';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { useSandboxInteractions } from '../../../src/client/hooks/useSandboxInteractions';
import type { SandboxInteractionHandler } from '../../../src/client/sandbox/ClientSandboxEngine';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import type { Position } from '../../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  requestChoice: async () => {
    throw new Error('No choice expected');
  },
};

const source = { x: 2, y: 0 };
const opponent = { x: 5, y: 5 };
const landing = { x: 3, y: 0 };

function useBoard() {
  const sandbox = useSandbox();
  const [selected, setSelected] = useState<Position>();
  const [validTargets, setValidTargets] = useState<Position[]>([]);
  const { handleCellClick } = useSandboxInteractions({
    selected,
    setSelected,
    validTargets,
    setValidTargets,
    choiceResolverRef: useRef(null),
  });
  return { sandbox, selected, validTargets, handleCellClick };
}

function loadPosition() {
  const { result } = renderHook(useBoard, { wrapper: SandboxProvider });
  act(() => {
    const engine = result.current.sandbox.initLocalSandboxEngine({
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'human'],
      interactionHandler: handler,
    });
    const state = engine.getGameState();
    state.players[0].ringsInHand = 0;
    state.players[1].ringsInHand = 17;
    state.players[1].eliminatedRings = 17;
    state.board.eliminatedRings[2] = 17;
    state.totalRingsEliminated = 17;
    for (const [i, position] of [source, opponent].entries()) {
      state.board.stacks.set(`${position.x},${position.y}`, {
        position,
        rings: [i + 1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: i + 1,
      });
    }
    engine.initFromSerializedState(serializeGameState(state), ['human', 'human'], handler);
  });
  const engine = result.current.sandbox.sandboxEngine;
  if (!engine) throw new Error('Expected a loaded game');
  expect(engine.getGameState().currentPhase).toBe('ring_placement');
  expect(engine.getValidMoves(1).map((move) => move.type)).toEqual(['no_placement_action']);
  const press = (pos: Position) => act(async () => result.current.handleCellClick(pos));
  return { result, engine, press };
}

describe('first press in a saved practice position with an empty hand', () => {
  it('selects once and lets the next press move the stack, recording both phases', async () => {
    const { result, engine, press } = loadPosition();
    await press(source);
    expect(engine.getGameState().moveHistory.map((m) => m.type)).toEqual(['no_placement_action']);
    expect(result.current.selected).toEqual(source);
    expect(result.current.validTargets).toContainEqual(landing);
    await press(landing);
    expect(engine.getGameState().moveHistory.slice(0, 2)).toMatchObject([
      { type: 'no_placement_action', player: 1 },
      { type: 'move_stack', player: 1, from: source, to: landing },
    ]);
    expect(engine.getGameState().board.stacks.get('3,0')?.controllingPlayer).toBe(1);
  });

  it('does not carry a delayed selection into a new practice game', async () => {
    const { result, engine } = loadPosition();
    const apply = engine.applyCanonicalMove.bind(engine);
    let resume!: () => void;
    const ready = new Promise<void>((resolve) => {
      resume = resolve;
    });
    jest.spyOn(engine, 'applyCanonicalMove').mockImplementationOnce(async (move) => {
      await ready;
      await apply(move);
    });
    act(() => result.current.handleCellClick(source));
    act(() => {
      result.current.sandbox.initLocalSandboxEngine({
        boardType: 'square8',
        numPlayers: 2,
        playerTypes: ['human', 'human'],
        interactionHandler: handler,
      });
    });
    await act(async () => resume());
    expect(engine.getGameState().currentPhase).toBe('movement');
    expect(result.current.sandbox.sandboxEngine).not.toBe(engine);
    expect(result.current.selected).toBeUndefined();
    expect(result.current.validTargets).toEqual([]);
  });

  it.each([opponent, landing])('never picks up an illegal origin at %p', async (pos) => {
    const { result, engine, press } = loadPosition();
    await press(pos);
    expect(engine.getGameState().currentPhase).toBe('movement');
    expect(result.current.selected).toBeUndefined();
    expect(result.current.validTargets).toEqual([]);
    await press(source);
    expect(result.current.selected).toEqual(source);
  });
});
