import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation, useNavigate } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { CUSTOM_SCENARIOS_STORAGE_KEY as key } from '../../../src/client/sandbox/scenarioTypes';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getSquareCell } from './SandboxGameHost.testUtils';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn().mockResolvedValue('service'),
}));

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

async function saveDuringMovement(preset = 'sq8-2h') {
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  let sandbox!: ReturnType<typeof useSandbox>;
  let navigate!: ReturnType<typeof useNavigate>;
  function Board() {
    sandbox = useSandbox();
    navigate = useNavigate();
    return useLocation().pathname === '/sandbox' ? <SandboxGameHost /> : null;
  }
  render(
    <MemoryRouter initialEntries={[`/sandbox?preset=${preset}`]}>
      <SandboxProvider>
        <Board />
      </SandboxProvider>
    </MemoryRouter>
  );
  await screen.findByTestId('board-view');
  const homeAndBack = async () => {
    fireEvent.click(screen.getByRole('link', { name: 'RingRift home' }));
    expect(screen.queryByTestId('board-view')).toBeNull();
    await act(async () => navigate(-1));
    await screen.findByTestId('board-view');
  };
  const engine = () => {
    if (!sandbox.sandboxEngine) throw new Error('No sandbox');
    return sandbox.sandboxEngine;
  };
  const place = getSquareCell(3, 4);
  await act(async () => {
    fireEvent.click(place);
  });
  expect(engine().getGameState().currentPhase).toBe('movement');
  const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
  if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
  fireEvent.click(await within(panel).findByRole('button', { name: 'Save this position' }));
  fireEvent.change(screen.getByPlaceholderText('My saved game'), { target: { value: 'My move' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  const bytes = localStorage.getItem(key);
  if (!bytes) throw new Error('Missing position');
  jest.mocked(checkOpponents).mockClear();
  const open = async () => {
    await act(async () => {
      fireEvent.click(within(panel).getByRole('button', { name: 'Load a position' }));
    });
    fireEvent.click(screen.getByText(/My Scenarios/));
  };
  const choose = async () => {
    expect(screen.getByText('My move')).toBeVisible();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Load' }));
    });
  };
  const finishOnTime = async () => {
    await act(async () => {
      expect(engine().forfeitOnTime(1)).toBe(true);
      sandbox.setSandboxStateVersion((v) => v + 1);
    });
    // Skip the final move and score animations.
    for (let i = 0; i < 2; i++) {
      fireEvent.keyDown(document.body, { key: ' ' });
      fireEvent.keyUp(document.body, { key: ' ' });
    }
    return within(await screen.findByTestId('victory-modal'));
  };
  return { engine, bytes, open, choose, finishOnTime, homeAndBack, setup: () => sandbox };
}

it('distinguishes a loaded position from a recorded game and records a fresh rematch', async () => {
  const store = jest
    .spyOn(local, 'storeGameLocally')
    .mockResolvedValue({ success: true, id: 'game' });
  const { engine, open, choose, finishOnTime, setup } = await saveDuringMovement('learn-basics');
  const panel = () => within(screen.getByTestId('sandbox-advanced-sidebar-panels'));
  expect(panel().getByText('Automatic saving is on.')).toBeInTheDocument();
  // A guest can browse saved positions after choosing Classic in setup.
  act(() => setup().setConfig((prev) => ({ ...prev, rules: { classic: true } })));
  await open();
  await choose();
  expect(engine().getStateAtMoveIndex(0)).not.toBeNull();
  // The saved guided game comes back with its own opponent, not with a numbered level.
  expect(engine().bestOfTwoActive).toBe(true);
  expect(checkOpponents).not.toHaveBeenCalled();
  expect(panel().queryByText('Automatic saving is on.')).not.toBeInTheDocument();
  expect(panel().getByText('This game won’t be saved as a replay.')).toBeInTheDocument();
  expect(panel().getByRole('checkbox', { name: 'Save future games' })).toBeChecked();
  const restored = engine();
  expect(restored.getGameState().rulesOptions?.pointsTarget).toBe(48);
  const result = await finishOnTime();
  expect(result.getByText(/You ran out of time/)).toBeVisible();
  expect(engine()).toBe(restored);
  expect(store).not.toHaveBeenCalled();
  await act(async () => {
    fireEvent.click(result.getByRole('button', { name: 'Play again' }));
  });
  expect(engine()).not.toBe(restored);
  expect(engine().getGameState().moveHistory).toHaveLength(0);
  expect(engine().getGameState().rulesOptions).toEqual(restored.getGameState().rulesOptions);
  expect(
    engine()
      .getGameState()
      .players.map((p) => p.ringsInHand)
  ).toEqual([24, 24]);
  expect(setup().config.rules).toEqual({ classic: true });
  expect(engine().bestOfTwoActive).toBe(true);
  expect(panel().getByText('Automatic saving is on.')).toBeInTheDocument();
  await act(async () => {
    fireEvent.click(getSquareCell(2, 2));
  });
  await finishOnTime();
  expect(store).toHaveBeenCalledTimes(1);
});

it('recovers a mid-turn position in place when browser storage becomes available again', async () => {
  const { engine, bytes, open, choose } = await saveDuringMovement();
  const original = engine();
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const read = Storage.prototype.getItem;
  const deny = jest.spyOn(Storage.prototype, 'getItem').mockImplementation(function (
    this: Storage,
    name
  ) {
    if (name === key) throw new Error('Denied');
    return read.call(this, name);
  });
  await open();
  deny.mockRestore();
  warn.mockRestore();
  expect(screen.queryByText(/no saved scenarios yet/i)).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Retry device saves' }));
  expect(screen.getByText('Move 1 · Player 1 · Movement')).toBeVisible();
  await choose();
  expect(engine()).not.toBe(original);
  expect(engine().getGameState().currentPhase).toBe('movement');
  expect(
    engine()
      .getGameState()
      .moveHistory.map((move) => move.type)
  ).toEqual(['place_ring']);
  expect(engine().getGameState().board.stacks.get('3,4')?.rings).toEqual([1]);
  expect(localStorage.getItem(key)).toBe(bytes);
});

it('can still move the placed ring after a damaged save was refused', async () => {
  const { engine, bytes, open, choose } = await saveDuringMovement();
  const original = engine();
  const [saved] = JSON.parse(bytes);
  const damaged = JSON.stringify([{ ...saved, playerCount: 3 }]);
  localStorage.setItem(key, damaged);
  await open();
  await choose();
  expect(engine() === original).toBe(true);
  expect(checkOpponents).not.toHaveBeenCalled();
  expect(screen.getByText(/player numbers do not match/i)).toBeVisible();
  await userEvent.setup().keyboard('{Escape}');
  expect(screen.queryByText('My move')).toBeNull();
  await act(async () => {
    fireEvent.click(getSquareCell(3, 2));
  });
  expect(engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  expect(engine().getGameState().currentPlayer).toBe(2);
  expect(localStorage.getItem(key)).toBe(damaged);
});

async function loadWithOpponentCheck(game?: Awaited<ReturnType<typeof saveDuringMovement>>) {
  const { engine, bytes, open, choose } = game ?? (await saveDuringMovement());
  const original = engine();
  const [saved] = JSON.parse(bytes);
  // The first position requires a computer. The second keeps both human seats.
  const other = { ...saved, id: 'other', name: 'With computer', keepSeats: false };
  localStorage.setItem(key, JSON.stringify([other, saved]));
  const filter = (name: string) => {
    fireEvent.change(screen.getByLabelText('Search scenarios'), { target: { value: name } });
  };
  await open();
  filter(other.name);
  let finish!: () => void;
  const check = jest.mocked(checkOpponents).mockClear();
  check.mockReturnValueOnce(
    new Promise((resolve) => {
      finish = () => resolve('local_heuristic');
    })
  );
  fireEvent.click(screen.getByRole('button', { name: 'Load' }));
  expect(screen.getByRole('button', { name: 'Cancel check' })).toBeVisible();
  expect(check.mock.calls[0][2].length).toBeGreaterThan(0);
  return { engine, original, open, choose, filter, finish, signal: check.mock.calls[0][4] };
}

it('keeps the position and name when saving during an earlier load', async () => {
  const { engine, original, finish, signal } = await loadWithOpponentCheck();
  fireEvent.click(screen.getByRole('button', { name: 'Save this position' }));
  const name = screen.getByPlaceholderText('My saved game');
  fireEvent.change(name, { target: { value: 'My new draft' } });
  await act(async () => finish());
  expect(name).toHaveValue('My new draft');
  expect(engine() === original).toBe(true);
  expect(signal?.aborted).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  const saved = JSON.parse(localStorage.getItem(key) ?? '[]').find(
    (entry: { name: string }) => entry.name === 'My new draft'
  );
  expect(saved.keepSeats).toBe(true);
  expect(saved.state.board.stacks['3,4'].rings).toEqual([1]);
});

it.each(['choose again', 'close', 'keep browsing'])(
  'reopening the picker supersedes the earlier load (%s)',
  async (action) => {
    const { engine, original, open, choose, filter, finish, signal } =
      await loadWithOpponentCheck();
    await open();
    const picker = screen.getByRole('dialog', { name: 'Load Scenario' });
    if (action === 'choose again') {
      filter('My move');
      await choose();
    } else if (action === 'close') {
      fireEvent.click(within(picker).getByRole('button', { name: 'Close' }));
    }
    await act(async () => finish());
    if (action === 'choose again') expect(engine()).not.toBe(original);
    else expect(engine() === original).toBe(true);
    expect(
      engine()
        .getGameState()
        .players.map((p) => p.type)
    ).toEqual(['human', 'human']);
    expect(signal?.aborted).toBe(true);
    if (action === 'keep browsing') expect(picker).toBeVisible();
    else expect(picker).not.toBeInTheDocument();
  }
);

it('does not land a stack with the second press on Load', async () => {
  const { engine, open } = await saveDuringMovement();
  await open();
  const user = userEvent.setup({ delay: null });
  const clock = jest.spyOn(Event.prototype, 'timeStamp', 'get').mockReturnValue(1000);
  await user.click(screen.getByRole('button', { name: 'Load' }));
  await screen.findByRole('button', { name: 'Reset' });
  // On a landscape phone the newly loaded board can be under the button.
  clock.mockReturnValue(1050);
  await user.click(getSquareCell(3, 2));
  expect(engine().getGameState().board.stacks.has('3,4')).toBe(true);
  clock.mockReturnValue(1450);
  await user.click(getSquareCell(3, 2));
  expect(engine().getGameState().board.stacks.has('3,2')).toBe(true);
});

it('only starts a saved position once on a double press of Reset', async () => {
  const { engine, open, choose } = await saveDuringMovement();
  await open();
  await choose();
  const loaded = engine();
  const user = userEvent.setup({ delay: null });
  const clock = jest.spyOn(Event.prototype, 'timeStamp', 'get').mockReturnValue(1000);
  const reset = () => screen.getByRole('button', { name: 'Reset' });
  await user.click(reset());
  const first = engine();
  expect(first).not.toBe(loaded);
  clock.mockReturnValue(1050);
  await user.click(reset());
  expect(engine() === first).toBe(true);
  clock.mockReturnValue(1450);
  await user.click(reset());
  expect(engine()).not.toBe(first);
});

it('restores an older save without an opening and drops Reset on a fresh rematch', async () => {
  const { engine, bytes, open, choose, homeAndBack, finishOnTime } =
    await saveDuringMovement('learn-basics');
  const [{ opening: _, ...saved }] = JSON.parse(bytes);
  const original = JSON.stringify([saved]);
  localStorage.setItem(key, original);
  await open();
  await choose();
  const loaded = engine();
  await homeAndBack();
  expect(engine()).toBe(loaded);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
  });
  expect(engine()).not.toBe(loaded);
  expect(engine().bestOfTwoActive).toBe(true);
  expect(engine().getGameState().currentPhase).toBe('movement');
  expect(getSquareCell(3, 4)).toHaveAttribute('aria-pressed', 'true');
  const result = await finishOnTime();
  await act(async () => {
    fireEvent.click(result.getByRole('button', { name: 'Play again' }));
  });
  await homeAndBack();
  expect(screen.queryByRole('button', { name: 'Reset' })).toBeNull();
  expect(engine().getGameState().moveHistory).toHaveLength(0);
  expect(checkOpponents).not.toHaveBeenCalled();
  expect(localStorage.getItem(key)).toBe(original);
});

it.each(['cancel', 'finish', 'home and back'])(
  'keeps Reset unavailable during a different position check (%s)',
  async (action) => {
    const game = await saveDuringMovement();
    await game.open();
    await game.choose();
    await act(async () => {
      fireEvent.click(getSquareCell(3, 2));
    });
    expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);

    const { engine, original, finish, signal } = await loadWithOpponentCheck(game);
    const reset = () => screen.getByRole('button', { name: 'Reset' });
    expect(reset()).toBeDisabled();
    fireEvent.click(reset());
    expect(checkOpponents).toHaveBeenCalledTimes(1);
    if (action !== 'finish') {
      if (action === 'home and back') {
        await game.homeAndBack();
        expect(engine()).toBe(original);
        expect(engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
      } else {
        fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
      }
      expect(reset()).toBeEnabled();
      // Reset to the original two-person position before the old check answers.
      await act(async () => {
        fireEvent.click(reset());
      });
    }
    await act(async () => finish());
    expect(reset()).toBeEnabled();
    expect(signal?.aborted).toBe(action !== 'finish');
    expect(engine()).not.toBe(original);
    expect(engine().getGameState().board.stacks.get('3,4')?.rings).toEqual([1]);
    expect(engine().getGameState().players[1].type).toBe(action === 'finish' ? 'ai' : 'human');
  }
);

it.each(['cancel', 'decline', 'move away'])(
  'returns keyboard focus after checking Reset (%s)',
  async (action) => {
    const user = userEvent.setup();
    const { finish } = await loadWithOpponentCheck();
    await act(async () => finish());
    const reset = screen.getByRole('button', { name: 'Reset' });
    const check = jest.mocked(checkOpponents).mockClear();
    let reply!: () => void;
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        reply = () => resolve(null);
      })
    );
    reset.focus();
    expect(fireEvent.keyDown(reset, { key: 'Enter', repeat: true })).toBe(false);
    await user.keyboard('{Enter}');
    const cancel = screen.getByRole('button', { name: 'Cancel check' });
    expect(cancel).toHaveFocus();
    expect(fireEvent.keyDown(cancel, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyUp(cancel, { key: ' ' })).toBe(false);
    expect(reset).toBeDisabled();
    const change = screen.getByRole('button', { name: /^Change setup$/i });
    if (action === 'move away') change.focus();
    if (action === 'cancel') {
      await user.keyboard('[Space]');
      expect(reset).toHaveFocus();
      expect(fireEvent.keyDown(reset, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyUp(reset, { key: ' ' })).toBe(false);
    }
    if (action === 'decline') await user.keyboard('[Space>]');
    await act(async () => reply());
    if (action === 'decline') await user.keyboard('[/Space]');
    expect(reset).toBeEnabled();
    expect(action === 'move away' ? change : reset).toHaveFocus();
    expect(check).toHaveBeenCalledTimes(1);
    expect(check.mock.calls[0][4]?.aborted).toBe(action === 'cancel');
    if (action === 'decline') {
      await user.keyboard('{Enter}');
      expect(check).toHaveBeenCalledTimes(2);
    }
  }
);
