import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import * as picker from '../../../src/client/components/ScenarioPickerModal';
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

async function pendingLoad() {
  const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  let sandbox!: ReturnType<typeof useSandbox>;
  function Board() {
    sandbox = useSandbox();
    return <SandboxGameHost />;
  }
  render(
    <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
      <SandboxProvider>
        <Board />
      </SandboxProvider>
    </MemoryRouter>
  );
  await screen.findByTestId('board-view');
  const engine = () => {
    if (!sandbox.sandboxEngine) throw new Error('No sandbox');
    return sandbox.sandboxEngine;
  };
  const place = getSquareCell(3, 4);
  await act(async () => {
    fireEvent.click(place);
  });
  expect(engine().getGameState().currentPhase).toBe('movement');
  const original = engine();
  const card = {
    id: 'ordinary',
    name: 'Ordinary position',
    description: '',
    category: 'custom',
    boardType: 'square8',
    playerCount: 2,
    createdAt: '2026-01-01T00:00:00Z',
    source: 'custom',
    state: original.getSerializedState(),
  } as const;
  const check = jest.mocked(checkOpponents).mockClear();
  const load = async () => {
    let finish!: () => void;
    check.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve('local_heuristic');
      })
    );
    await act(async () => {
      modal.mock.calls.at(-1)?.[0].onSelectScenario({ ...card, tags: [] });
    });
    const call = check.mock.calls.at(-1);
    if (!call?.[4]) throw new Error('Expected an opponent check with cancellation');
    expect(call[2].length).toBeGreaterThan(0);
    return { signal: call[4], finish: () => act(async () => finish()) };
  };
  return { original, engine, load, ...(await load()) };
}

it('keeps a move played while a position is checking opponents', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(getSquareCell(3, 2));
  });
  expect(game.original.getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  await game.finish();
  expect(game.engine().getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
  expect(game.engine()).toBe(game.original);
  expect(game.signal.aborted).toBe(true);
});

it('cancels on a changed placement even though the move number stays the same', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: '3', pressed: false }));
  });
  const moves = game.engine().getGameState().moveHistory;
  expect(moves).toHaveLength(1);
  expect(moves[0].placementCount).toBe(3);
  expect(game.signal.aborted).toBe(true);
  const newer = await game.load();
  await game.finish();
  expect(game.engine()).toBe(game.original);
  expect(newer.signal.aborted).toBe(false);
  await newer.finish();
  expect(game.engine()).not.toBe(game.original);
  expect(game.engine().getGameState().board.stacks.get('3,4')?.rings).toEqual([1]);
});

it('keeps checking when a click made no move', async () => {
  const game = await pendingLoad();
  await act(async () => {
    fireEvent.click(getSquareCell(1, 1));
  });
  expect(game.signal.aborted).toBe(false);
  await game.finish();
  expect(game.engine()).not.toBe(game.original);
  expect(game.engine().getGameState().players[1].type).toBe('ai');
});
