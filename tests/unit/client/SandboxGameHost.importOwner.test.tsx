import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { SAMPLE_HEX8_RGN } from '../../../src/client/components/NotationImportDialog';
import * as local from '../../../src/client/services/LocalGameStorage';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

let mockLoading = false;
let mockPlayer: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ isLoading: mockLoading, user: mockPlayer ? { id: mockPlayer } : null }),
}));
jest.mock('../../../src/client/components/ReplayPanel', () => ({ ReplayPanel: () => null }));

const savedFetch = global.fetch;
function host(board = false) {
  return (
    <MemoryRouter initialEntries={[board ? '/sandbox?preset=hex8-2h' : '/sandbox']}>
      <SandboxProvider>
        <SandboxGameHost />
      </SandboxProvider>
    </MemoryRouter>
  );
}

beforeEach(() => {
  mockPlayer = 'original';
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
});
afterEach(() => {
  mockLoading = false;
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
});

const open = () => fireEvent.click(screen.getByTestId('open-notation-import'));

it.each(['original', 'replacement', null])(
  'notation drafts belong to the importing player (now %s)',
  (player) => {
    const page = render(host());
    open();
    const input = screen.getByTestId('notation-import-input');
    fireEvent.change(input, { target: { value: 'Local study in progress' } });
    mockPlayer = player;
    page.rerender(host());
    if (player === 'original') {
      expect(input).toBeVisible();
      expect(input).toHaveValue('Local study in progress');
      return;
    }
    expect(input).not.toBeInTheDocument();
    open();
    expect(screen.getByTestId('notation-import-input')).toHaveValue('');
  }
);

it('ignores a queued notation read after the player changes', () => {
  let complete!: () => void;
  jest.spyOn(FileReader.prototype, 'readAsText').mockImplementation(function (this: FileReader) {
    complete = () => {
      Object.defineProperty(this, 'result', { value: SAMPLE_HEX8_RGN });
      this.dispatchEvent(new ProgressEvent('load'));
    };
  });
  const page = render(host());
  open();
  fireEvent.change(screen.getByLabelText(/Upload .rgn file/i), {
    target: { files: [new File([''], 'study.rgn')] },
  });
  mockPlayer = 'replacement';
  page.rerender(host());
  open();
  act(complete);
  expect(screen.queryByTestId('notation-import-preview')).not.toBeInTheDocument();
  expect(screen.getByTestId('notation-import-input')).toHaveValue('');
  fireEvent.click(screen.getByRole('button', { name: 'Load sample Hex8 game' }));
  expect(screen.getByTestId('notation-import-preview')).toBeVisible();
});

it.each([false, true])(
  'retires an unsaved JSON position on a player switch (active game %s)',
  async (board) => {
    const page = render(host(board));
    if (board) {
      await screen.findByTestId('board-view');
      const panel = screen.getByTestId('sandbox-advanced-sidebar-panels');
      if (!panel.hasAttribute('open')) fireEvent.click(within(panel).getByText('More'));
      fireEvent.click(await within(panel).findByRole('button', { name: 'Load a position' }));
    } else {
      fireEvent.click(screen.getByRole('button', { name: 'More options' }));
      fireEvent.click(screen.getByRole('button', { name: 'Browse saved positions' }));
    }
    fireEvent.click(screen.getByText(/My Scenarios/));
    const input = document.querySelector<HTMLInputElement>('input[accept=".json"]');
    if (!input) throw new Error('No file input');
    const file = new File([''], 'position.json');
    Object.defineProperty(file, 'text', {
      value: async () =>
        JSON.stringify({
          id: 'device',
          name: 'Temporary study',
          boardType: 'square8',
          playerCount: 2,
          state: serializeGameState(createTestGameState({ currentPlayer: 1 })),
        }),
    });
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByText('Temporary study')).toBeVisible();
    mockPlayer = 'replacement';
    await act(async () => page.rerender(host(board)));
    fireEvent.click(screen.getByText(/My Scenarios/));
    expect(screen.queryByText('Temporary study')).not.toBeInTheDocument();
    if (board) expect(screen.getByTestId('board-view')).toBeInTheDocument();
  }
);

it('preserves the open notation draft while the initial profile loads', () => {
  mockLoading = true;
  mockPlayer = null;
  const page = render(host());
  open();
  const input = screen.getByTestId('notation-import-input');
  fireEvent.change(input, { target: { value: 'Current game' } });
  mockPlayer = 'first';
  page.rerender(host());
  mockLoading = false;
  page.rerender(host());
  expect(input).toBeVisible();
  expect(input).toHaveValue('Current game');
  mockPlayer = 'second';
  page.rerender(host());
  expect(input).not.toBeInTheDocument();
});

it('retires an established guest draft on a later sign-in', () => {
  mockPlayer = null;
  const page = render(host());
  open();
  const input = screen.getByTestId('notation-import-input');
  fireEvent.change(input, { target: { value: 'Guest notes' } });
  mockPlayer = 'other';
  page.rerender(host());
  expect(input).not.toBeInTheDocument();
});
