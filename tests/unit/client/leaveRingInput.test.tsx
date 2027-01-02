/** @jest-environment jsdom */

import { useRef, useState } from 'react';
import '@testing-library/jest-dom';
import { act, fireEvent, render, renderHook } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { describeLeaving, describePicked } from '../../../src/client/components/game/turnGuide';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { useLastStackWarning } from '../../../src/client/hooks/useLastStackWarning';
import { useSandboxInteractions } from '../../../src/client/hooks/useSandboxInteractions';
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../../src/client/sandbox/ClientSandboxEngine';
import { resetSandboxAIStallCounters } from '../../../src/client/sandbox/sandboxAI';
import { moveCostsLastStack } from '../../../src/client/utils/lastStack';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { Position } from '../../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  requestChoice: async () => {
    throw new Error('No choice expected');
  },
};

function useBoard() {
  const sandbox = useSandbox();
  const [selected, setSelected] = useState<Position>();
  const [validTargets, setValidTargets] = useState<Position[]>([]);
  const input = useSandboxInteractions({
    selected,
    setSelected,
    validTargets,
    setValidTargets,
    choiceResolverRef: useRef(null),
  });
  return { sandbox, selected, validTargets, ...input };
}

type Stack = [x: number, y: number, ...rings: number[]];

function load(stacks: Stack[], { hand = 0, leaveRing = true, phase = 'movement' as const } = {}) {
  const { result } = renderHook(useBoard, { wrapper: SandboxProvider });
  act(() => {
    const engine = result.current.sandbox.initLocalSandboxEngine({
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'human'],
      interactionHandler: handler,
      rules: { level: leaveRing ? 'expert' : 'simple' },
    });
    const state = engine.getGameState();
    state.players[0].ringsInHand = hand;
    state.currentPhase = hand ? 'ring_placement' : phase;
    for (const [x, y, ...rings] of stacks) {
      const other = rings.findIndex((ring) => ring !== rings[0]);
      state.board.stacks.set(`${x},${y}`, {
        position: { x, y },
        rings,
        stackHeight: rings.length,
        capHeight: other < 0 ? rings.length : other,
        controllingPlayer: rings[0],
      });
    }
    engine.initFromSerializedState(serializeGameState(state), ['human', 'human'], handler);
  });
  const engine = result.current.sandbox.sandboxEngine;
  if (!engine) throw new Error('Expected a loaded game');
  const press = (x: number, y: number) =>
    act(async () => {
      result.current.handleCellClick({ x, y });
      for (let i = 0; i < 40; i++) await Promise.resolve();
    });
  const hold = (x: number, y: number) =>
    act(async () => result.current.handleCellContextMenu({ x, y }));
  const leaves = () => result.current.ringToLeave.shown?.leaves;
  const steps = () => engine.getGameState().moveHistory.filter((m) => m.from);
  const rings = (key: string) => engine.getGameState().board.stacks.get(key)?.rings;
  return { result, engine, press, hold, leaves, steps, rings };
}

const far = { x: 0, y: 3 };
const MIXED: Stack[] = [
  [0, 0, 1, 2],
  [4, 4, 1, 1],
  [7, 7, 2],
];

describe('choosing the ring that stays', () => {
  it('goes from marker to top to bottom and back by pressing the stack', async () => {
    const { result, press, leaves, steps, rings } = load(MIXED);
    await press(0, 0);
    expect(result.current.ringToLeave.shown).toMatchObject({ goes: { rings: [1, 2] } });
    const seen = [leaves()];
    for (let i = 0; i < 3; i++) {
      await press(0, 0);
      seen.push(leaves());
    }
    expect(seen).toEqual([undefined, 'top', 'bottom', undefined]);
    await press(0, 0);
    expect(result.current.ringToLeave.shown).toMatchObject({
      stays: { rings: [1] },
      goes: { rings: [2] },
    });
    await press(0, 3);
    expect(steps()).toMatchObject([{ type: 'move_stack', leaves: 'top' }]);
    expect(rings('0,0')).toEqual([1]);
    expect(rings('0,3')).toEqual([2]);
  });

  it('leaves a marker without a choice', async () => {
    const { engine, press, steps } = load(MIXED);
    await press(0, 0);
    await press(0, 3);
    expect(steps()).toHaveLength(1);
    expect(steps()[0]).not.toHaveProperty('leaves');
    expect(engine.getGameState().board.markers.has('0,0')).toBe(true);
  });

  it('forgets the choice when another stack is picked', async () => {
    const { result, press, leaves } = load(MIXED);
    await press(0, 0);
    await press(0, 0);
    expect(leaves()).toBe('top');
    await press(4, 4);
    expect(result.current.selected).toEqual({ x: 4, y: 4 });
    expect(leaves()).toBeUndefined();
    // One colour: a single choice.
    await press(4, 4);
    expect(leaves()).toBe('top');
    await press(4, 4);
    expect(leaves()).toBeUndefined();
  });

  it.each([
    [{ shiftKey: true }, 'top'],
    [{ altKey: true }, 'bottom'],
  ])('takes %j while it is held', async (keys, ring) => {
    const { press, leaves, steps } = load(MIXED);
    await press(0, 0);
    act(() => void fireEvent.keyDown(window, { key: 'x', ...keys }));
    expect(leaves()).toBe(ring);
    act(() => void fireEvent.keyUp(window, { key: 'x' }));
    expect(leaves()).toBeUndefined();
    act(() => void fireEvent.click(window, keys));
    await press(0, 3);
    expect(steps()).toMatchObject([{ leaves: ring }]);
  });

  it('adds rings first, then changes what the new stack leaves', async () => {
    const { engine, press, leaves, steps, rings } = load([[7, 7, 2]], { hand: 5 });
    await press(2, 2);
    await press(2, 2);
    await press(2, 2);
    expect(engine.getPlacementChoice()).toMatchObject({ current: 3 });
    expect(leaves()).toBeUndefined();
    await press(2, 2);
    expect(engine.getPlacementChoice()).toMatchObject({ current: 3 });
    expect(leaves()).toBe('top');
    await press(2, 5);
    expect(steps()).toMatchObject([{ leaves: 'top' }]);
    expect(rings('2,2')).toEqual([1]);
    expect(rings('2,5')).toEqual([1, 1]);
  });

  it('changes by holding down while a press would add a ring', async () => {
    const { engine, press, hold, leaves, steps, rings } = load(MIXED, { hand: 5 });
    await press(0, 0);
    await hold(0, 0);
    await hold(0, 0);
    expect(leaves()).toBe('bottom');
    expect(engine.getGameState().players[0].ringsInHand).toBe(5);
    await press(0, 3);
    expect(steps()).toMatchObject([{ type: 'move_stack', leaves: 'bottom' }]);
    expect(rings('0,3')).toEqual([1]);
  });

  it('starts each jump of a chain with a marker', async () => {
    const { result, engine, press, leaves, steps, rings } = load([
      [0, 0, 1, 1],
      [0, 2, 2],
      [3, 4, 2],
      [7, 7, 2],
    ]);
    await press(0, 0);
    await press(0, 0);
    await press(0, 4);
    expect(steps()).toMatchObject([{ type: 'overtaking_capture', leaves: 'top' }]);
    expect(engine.getGameState().currentPhase).toBe('chain_capture');
    // The stack is picked for the next jump, and leaves a marker again.
    expect(result.current.selected).toEqual({ x: 0, y: 4 });
    expect(leaves()).toBeUndefined();
    await press(0, 4);
    await press(0, 4);
    expect(leaves()).toBe('bottom');
    await press(5, 4);
    expect(steps()[1]).toMatchObject({ type: 'continue_capture_segment', leaves: 'bottom' });
    expect(rings('0,4')).toEqual([2]);
  });

  it('offers nothing in a game without the option', async () => {
    const { result, press, steps } = load(MIXED, { leaveRing: false });
    await press(0, 0);
    act(() => void fireEvent.click(window, { shiftKey: true }));
    expect(result.current.ringToLeave).toMatchObject({ shown: undefined, canChoose: false });
    await press(0, 3);
    expect(steps()[0]).not.toHaveProperty('leaves');
  });
});

describe('showing the ring that stays', () => {
  it('draws it beside the stack and says it', async () => {
    const { result, engine, press } = load(MIXED);
    await press(0, 0);
    await press(0, 0);
    const { container, getByLabelText } = render(
      <AccessibilityProvider>
        <BoardView
          boardType="square8"
          board={engine.getGameState().board}
          selectedPosition={{ x: 0, y: 0 }}
          ringToLeave={result.current.ringToLeave.shown}
        />
      </AccessibilityProvider>
    );
    expect(container.querySelectorAll('[data-piece="leaving"]')).toHaveLength(1);
    expect(container.querySelector('[data-leaves]')).toHaveAttribute('data-leaves', 'top');
    expect(getByLabelText(/Leaves its top ring/)).toBeInTheDocument();
  });

  it('warns when the stack turns to the other player', () => {
    const stack = (...rings: number[]) => ({
      position: { x: 0, y: 0 },
      rings,
      stackHeight: rings.length,
      capHeight: 1,
      controllingPlayer: rings[0],
    });
    const name = (player: number) => `Player ${player}`;
    const top = { leaves: 'top' as const, stays: stack(1), goes: stack(2) };
    expect(describeLeaving(top, 1, name, false)).toBe(
      'It leaves its top ring behind, as a stack of yours. Careful: the rest becomes a stack for Player 2. To change that, press the stack again.'
    );
    const marker = { leaves: undefined, stays: undefined, goes: stack(1, 2) };
    expect(describeLeaving(marker, 1, name, true)).toMatch(/hold down on the stack, or hold Shift/);
  });

  it('tells which press changes it', async () => {
    const { result, engine, press } = load(MIXED, { hand: 5 });
    await press(0, 0);
    const picked = (placementTargets: Position[]) =>
      describePicked(engine.getGameState(), String, {
        selected: { x: 0, y: 0 },
        validTargets: [{ x: 0, y: 3 }],
        placementTargets,
        placement: null,
        ringToLeave: result.current.ringToLeave.shown,
      });
    expect(picked([{ x: 0, y: 0 }])).toMatchObject({
      picked: { height: 2, canLand: true, canJump: false },
      canAddRing: true,
      leaving: expect.stringContaining('hold down on the stack'),
    });
    expect(picked([])).toMatchObject({
      canAddRing: false,
      leaving: expect.stringContaining('press the stack again'),
    });
  });

  it('keeps the chosen ring while asking about the last stack', () => {
    const { engine } = load([
      [0, 0, 1, 2],
      [7, 7, 2],
    ]);
    const state = engine.getGameState();
    state.board.markers.set('0,3', { player: 2, position: far, type: 'regular' });
    const play = jest.fn();
    let ring: 'top' | undefined;
    const { result: warning } = renderHook(() =>
      useLastStackWarning({
        state,
        canAct: true,
        pendingChoice: null,
        from: { x: 0, y: 0 },
        landings: [far],
        validMoves: [],
        ringToLeave: { canChoose: true, now: () => (ring ? { leaves: ring } : {}) },
        play,
      })
    );
    act(() => warning.current.press(far));
    expect(warning.current.loss).toMatchObject({ by: 'marker' });
    act(() => warning.current.cancel());
    expect(play).not.toHaveBeenCalled();
    ring = 'top';
    act(() => warning.current.press(far));
    // The ring that stays is still a stack, so there is nothing to ask.
    expect(warning.current.loss).toBeNull();
    expect(play).toHaveBeenLastCalledWith(far, { leaves: 'top' });
  });

  it('counts the ring that stays as a stack', () => {
    const { engine } = load([
      [0, 0, 1, 2],
      [7, 7, 2],
    ]);
    const state = engine.getGameState();
    const [from, to] = [
      { x: 0, y: 0 },
      { x: 0, y: 3 },
    ];
    state.board.markers.set('0,3', { player: 2, position: to, type: 'regular' });
    expect(moveCostsLastStack(state, from, to)).toMatchObject({ by: 'marker' });
    expect(moveCostsLastStack(state, from, to, 0, { leaves: 'top' })).toBeNull();
  });
});

describe('the local computer player', () => {
  it.each([1, 2, 3])(
    'finishes a game in which it leaves rings (seed %i)',
    async (seed) => {
      resetSandboxAIStallCounters();
      const errors = jest.spyOn(console, 'error').mockImplementation(() => undefined);
      const warnings = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      let z = seed * 7919 + 1;
      const rng = () => ((z = (z * 48271) % 2147483647), z / 2147483647);
      try {
        const engine = new ClientSandboxEngine({
          config: {
            boardType: 'square8',
            numPlayers: 2,
            playerKinds: ['ai', 'ai'],
            aiDifficulties: [4, 4],
            rulesOptions: rulesForNewGame('square8', 2, { level: 'expert' }),
          },
          interactionHandler: handler,
          rngSeed: seed,
        });
        engine.configureOpponents(true);
        for (let i = 0; i < 1500 && engine.getGameState().gameStatus === 'active'; i++) {
          await engine.maybeRunAITurn(rng);
        }
        const { gameStatus, moveHistory } = engine.getGameState();
        expect(gameStatus).toBe('completed');
        expect(moveHistory.some((m) => m.leaves)).toBe(true);
        expect(errors).not.toHaveBeenCalled();
        expect(warnings).not.toHaveBeenCalled();
      } finally {
        errors.mockRestore();
        warnings.mockRestore();
      }
    },
    60000
  );
});
