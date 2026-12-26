import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import * as persistence from '../../../src/client/sandbox/statePersistence';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getSquareCell } from './SandboxGameHost.testUtils';

let mockLoading = false;
let mockUser: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ isLoading: mockLoading, user: mockUser ? { id: mockUser } : null }),
}));

const savedFetch = global.fetch;
afterEach(() => {
  mockLoading = false;
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

async function openDraft() {
  mockUser = mockLoading ? null : 'first';
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  let context!: ReturnType<typeof useSandbox>;
  function Board() {
    context = useSandbox();
    return <SandboxGameHost />;
  }
  const page = () => (
    <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
      <SandboxProvider>
        <Board />
      </SandboxProvider>
    </MemoryRouter>
  );
  const view = render(page());
  await screen.findByTestId('board-view');
  await act(async () => {
    fireEvent.click(getSquareCell(3, 4));
  });
  const engine = context.sandboxEngine;
  expect(engine?.getGameState().currentPhase).toBe('movement');
  const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
  if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
  fireEvent.click(await within(panel).findByRole('button', { name: 'Save this position' }));
  fireEvent.change(screen.getByPlaceholderText('My saved game'), {
    target: { value: 'First draft' },
  });
  fireEvent.change(screen.getByRole('textbox', { name: /Description/ }), {
    target: { value: 'Plan for next turn' },
  });
  fireEvent.click(screen.getByLabelText('Also export as JSON file'));

  return (user: string | null) => {
    mockUser = user;
    view.rerender(page());
    expect(context.sandboxEngine).toBe(engine);
  };
}

function expectBlankDraft() {
  expect(screen.getByPlaceholderText('My saved game')).toHaveValue('');
  expect(screen.getByRole('textbox', { name: /Description/ })).toHaveValue('');
  expect(screen.getByLabelText('Also export as JSON file')).not.toBeChecked();
  expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
}

it.each(['second', null])(
  'clears unsaved notes and file preferences on account change to %s',
  async (user) => {
    const switchTo = await openDraft();
    switchTo('first');
    expect(screen.getByDisplayValue('Plan for next turn')).toBeVisible();
    expect(screen.getByLabelText('Also export as JSON file')).toBeChecked();
    switchTo(user);
    expectBlankDraft();
    expect(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY)).toBeNull();
  }
);

it('retires the last player’s pending download without deleting or repeating the device save', async () => {
  const download = jest.spyOn(persistence, 'exportScenarioToFile').mockImplementation(() => {
    throw new Error('Blocked');
  });
  const switchTo = await openDraft();
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  const saved = localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY);
  expect(saved).toContain('First draft');
  switchTo('first');
  expect(screen.getByRole('button', { name: 'Retry export' })).toBeVisible();
  switchTo('second');
  expect(screen.queryByRole('button', { name: 'Retry export' })).not.toBeInTheDocument();
  expectBlankDraft();
  expect(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY)).toBe(saved);
  expect(download).toHaveBeenCalledTimes(1);
});

it('keeps exactly one position picker as the player and save form change', async () => {
  const switchTo = await openDraft();
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
  fireEvent.click(within(panel).getByRole('button', { name: 'Load a position' }));
  for (const account of ['first', 'second', null, 'first']) {
    await act(async () => switchTo(account));
    expect(screen.getAllByText(/My Scenarios/)).toHaveLength(1);
  }
});

it('keeps notes on the first profile arrival and clears them on a later sign-out', async () => {
  mockLoading = true;
  const switchTo = await openDraft();
  mockLoading = false;
  switchTo('first');
  expect(screen.getByDisplayValue('Plan for next turn')).toBeVisible();
  switchTo(null);
  expectBlankDraft();
});
