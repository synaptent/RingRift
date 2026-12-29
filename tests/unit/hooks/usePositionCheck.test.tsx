import { renderHook } from '@testing-library/react';
import { usePositionCheck } from '../../../src/client/hooks/usePositionCheck';
import type { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import type { GameState, Move } from '../../../src/shared/types/game';
import { createTestGameState, createTestMove, createTestPlayer } from '../../utils/fixtures';

jest.mock('react-hot-toast', () => ({ toast: jest.fn() }));
jest.mock('../../../src/client/utils/aiOpponent', () => ({ checkOpponents: jest.fn() }));

function move(player: number, type: Move['type']): Move {
  return { ...createTestMove(player), type };
}

function start(human = 1) {
  const initial = createTestGameState({
    gameStatus: 'active',
    players: [1, 2].map((seat) =>
      createTestPlayer(seat, { type: seat === human ? 'human' : 'ai' })
    ),
    moveHistory: [],
  });
  let current = initial;
  // A loaded position does not need to support Undo.
  const engine = { getGameState: () => current } as ClientSandboxEngine;
  const controller = new AbortController();
  const cancel = jest.fn(() => controller.abort());
  const { result, rerender } = renderHook((state) => usePositionCheck(engine, state, cancel), {
    initialProps: initial,
  });
  let resolve!: () => void;
  let reject!: (error: Error) => void;
  jest.mocked(checkOpponents).mockReturnValueOnce(
    new Promise((yes, no) => {
      resolve = () => yes('service');
      reject = no;
    })
  );
  const checked = result.current('square8', 2, [4], controller.signal);
  return {
    initial,
    cancel,
    resolve,
    reject,
    checked,
    change(update: Partial<GameState>, render = true) {
      current = { ...current, ...update };
      if (render) rerender(current);
    },
  };
}

it('allows a computer reply, automatic passes and a clock update', async () => {
  const check = start();
  check.change({
    moveHistory: [
      move(2, 'move_stack'),
      move(1, 'no_placement_action'),
      move(1, 'no_movement_action'),
    ],
  });
  check.change({
    players: check.initial.players.map((p) => ({ ...p, timeRemaining: p.timeRemaining - 1 })),
  });
  check.resolve();
  await expect(check.checked).resolves.toBe('service');
  expect(check.cancel).not.toHaveBeenCalled();
});

it('allows a computer to take the first seat and continue there', async () => {
  const check = start();
  check.change({ moveHistory: [move(2, 'swap_sides'), move(1, 'place_ring')] });
  check.resolve();
  await expect(check.checked).resolves.toBe('service');
});

it('protects the person in their new seat after the computer swaps', async () => {
  const check = start();
  check.change({
    moveHistory: [move(2, 'swap_sides'), move(1, 'place_ring'), move(2, 'skip_placement')],
  });
  expect(check.cancel).toHaveBeenCalledTimes(1);
  check.reject(new Error('stale'));
  await expect(check.checked).resolves.toBeNull();
});

it('keeps a human swap even if the answer arrives before the board renders', async () => {
  const check = start(2);
  check.change({ moveHistory: [move(2, 'swap_sides')] }, false);
  check.resolve();
  await expect(check.checked).resolves.toBeNull();
  expect(check.cancel).toHaveBeenCalledTimes(1);
});

it('protects a timeout with no new recorded move', async () => {
  const check = start();
  check.change({ gameStatus: 'completed', currentPhase: 'game_over', winner: 2 });
  check.resolve();
  await expect(check.checked).resolves.toBeNull();
  expect(check.cancel).toHaveBeenCalledTimes(1);
});

it('reports a real failure if the game has not changed', async () => {
  const check = start();
  check.reject(new Error('unavailable'));
  await expect(check.checked).rejects.toThrow('unavailable');
});
