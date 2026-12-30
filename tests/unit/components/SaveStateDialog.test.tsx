import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { SaveStateDialog } from '../../../src/client/components/SaveStateDialog';
import type { GameState } from '../../../src/shared/types/game';
import type { SerializedGameState } from '../../../src/shared/engine/contracts/serialization';
import { getSerializedState } from '../../../src/client/sandbox/sandboxStateManager';
import * as statePersistence from '../../../src/client/sandbox/statePersistence';

import { addStack, createTestGameState, createTestMove } from '../../utils/fixtures';
import {
  deleteCustomScenario,
  loadCustomScenarios,
} from '../../../src/client/sandbox/scenarioLoader';
import {
  CUSTOM_SCENARIOS_STORAGE_KEY,
  MAX_CUSTOM_SCENARIOS,
} from '../../../src/client/sandbox/scenarioTypes';

// Mock statePersistence module
jest.mock('../../../src/client/sandbox/statePersistence', () => ({
  buildScenario: (...args: Parameters<typeof statePersistence.buildScenario>) =>
    jest
      .requireActual<typeof statePersistence>('../../../src/client/sandbox/statePersistence')
      .buildScenario(...args),
  saveCurrentGameState: jest.fn(),
  exportScenarioToFile: jest.fn(),
}));

const mockSaveCurrentGameState = statePersistence.saveCurrentGameState as jest.Mock;
const mockExportScenarioToFile = statePersistence.exportScenarioToFile as jest.Mock;

describe('SaveStateDialog', () => {
  const mockOnClose = jest.fn();
  const mockOnSaved = jest.fn();
  const mockGameState = createTestGameState({ id: 'test-game', currentPlayer: 1 });

  beforeEach(() => {
    jest.clearAllMocks();
    mockSaveCurrentGameState.mockReturnValue({
      id: 'saved-1',
      name: 'Test Save',
      description: '',
      category: 'custom',
      boardType: 'square8',
      playerCount: 2,
      tags: [],
      gameState: mockGameState,
    });
  });

  it('keeps a full-list save editable until the player frees a slot', () => {
    const real = jest.requireActual<typeof statePersistence>(
      '../../../src/client/sandbox/statePersistence'
    );
    const game = createTestGameState({ currentPlayer: 1, rngSeed: 123 });
    const key = CUSTOM_SCENARIOS_STORAGE_KEY;
    localStorage.removeItem(key);
    try {
      for (let i = 0; i < MAX_CUSTOM_SCENARIOS; i++) {
        real.saveCurrentGameState(game, { name: `Saved ${i}` });
      }
      const before = localStorage.getItem(key);
      const original = loadCustomScenarios();
      mockSaveCurrentGameState.mockImplementation(real.saveCurrentGameState);
      render(
        <SaveStateDialog isOpen onClose={mockOnClose} onSaved={mockOnSaved} gameState={game} />
      );
      const name = screen.getByLabelText(/Name/);
      const description = screen.getByLabelText(/Description/);
      fireEvent.change(name, { target: { value: 'Endgame' } });
      fireEvent.change(description, { target: { value: 'Try another reply' } });
      fireEvent.click(screen.getByRole('checkbox'));
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
      expect(screen.getByRole('alert')).toHaveTextContent(/20.*Nothing was removed.*My Scenarios/i);
      const help = screen.getByRole('alert');
      expect(help).toHaveTextContent(/Download JSON only/i);
      expect(help).toHaveTextContent(
        /More options.*Show analysis tools during the game.*Browse saved positions.*My Scenarios/i
      );
      expect(help).toHaveTextContent(/return here.*Save/i);
      const setup = screen.getByRole('link', { name: 'Open setup in a new tab' });
      expect(setup).toHaveAttribute('href', '/sandbox');
      expect(setup).toHaveAttribute('target', '_blank');
      expect(setup).toHaveAttribute('rel', expect.stringContaining('noopener'));
      expect(fireEvent.keyDown(setup, { key: 'Enter', repeat: true })).toBe(false);
      expect(screen.getByRole('button', { name: 'Download JSON only' })).toBeEnabled();
      expect(localStorage.getItem(key)).toBe(before);
      expect(name).toHaveValue('Endgame');
      expect(description).toHaveValue('Try another reply');
      expect(mockOnClose).not.toHaveBeenCalled();
      expect(mockOnSaved).not.toHaveBeenCalled();
      expect(mockExportScenarioToFile).not.toHaveBeenCalled();

      expect(deleteCustomScenario(original[0].id)).toBe(true);
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
      expect(mockOnClose).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      const [added, ...retained] = loadCustomScenarios();
      expect(added).toMatchObject({ name: 'Endgame', description: 'Try another reply' });
      expect(retained).toEqual(original.slice(1));
    } finally {
      localStorage.removeItem(key);
    }
  });

  it('keeps the route to free space across file retries only for the full list', () => {
    const real = jest.requireActual<typeof statePersistence>(
      '../../../src/client/sandbox/statePersistence'
    );
    const key = CUSTOM_SCENARIOS_STORAGE_KEY;
    const row = real.buildScenario(mockGameState, { name: 'Existing' });
    const full = JSON.stringify(
      Array.from({ length: MAX_CUSTOM_SCENARIOS }, (_, i) => ({ ...row, id: String(i) }))
    );
    localStorage.setItem(key, full);
    try {
      mockSaveCurrentGameState.mockImplementationOnce(real.saveCurrentGameState);
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('Download blocked');
      });
      render(<SaveStateDialog isOpen onClose={mockOnClose} gameState={mockGameState} />);
      fireEvent.change(screen.getByLabelText(/Name/), { target: { value: 'Before promotion' } });
      const save = screen.getByRole('button', { name: 'Save' });
      fireEvent.click(save);
      const download = screen.getByRole('button', { name: 'Download JSON only' });
      fireEvent.click(download);
      expect(screen.getByRole('alert')).toHaveTextContent(/download failed/i);
      expect(screen.getByRole('link', { name: 'Open setup in a new tab' })).toBeVisible();
      fireEvent.click(download);
      expect(screen.getByRole('status')).toHaveTextContent(/still unsaved/i);
      expect(screen.queryByText(/download failed/i)).toBeNull();
      expect(screen.getByRole('link', { name: 'Open setup in a new tab' })).toBeVisible();
      expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(
        expect.objectContaining({ name: 'Before promotion' })
      );
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('Storage unavailable');
      });
      fireEvent.click(save);
      expect(screen.getByRole('alert')).toHaveTextContent('Storage unavailable');
      expect(screen.queryByRole('link')).toBeNull();
      expect(localStorage.getItem(key)).toBe(full);
      expect(mockOnClose).not.toHaveBeenCalled();
    } finally {
      localStorage.removeItem(key);
    }
  });

  describe('saving while the live game advances', () => {
    const start = createTestGameState({ currentPlayer: 1, rngSeed: 123 });
    const later = createTestGameState({
      currentPlayer: 2,
      moveHistory: [{ ...createTestMove(1), type: 'place_ring' }],
    });
    addStack(later.board, { x: 3, y: 3 }, 1);
    const another = createTestGameState({ id: 'different-game', currentPlayer: 2 });
    const dialog = (gameState: GameState | null, isOpen = true) => (
      <SaveStateDialog
        isOpen={isOpen}
        onClose={mockOnClose}
        onSaved={mockOnSaved}
        gameState={gameState}
      />
    );
    function nameSave(name = 'Before reply') {
      fireEvent.change(screen.getByLabelText(/Name/), { target: { value: name } });
    }
    function save() {
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    }

    it('can download the chosen position after a save failure without retrying storage', async () => {
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('Storage full');
      });
      const real = jest.requireActual<typeof statePersistence>(
        '../../../src/client/sandbox/statePersistence'
      );
      const opening = getSerializedState(start);
      const { rerender } = render(React.cloneElement(dialog(start), { getOpening: () => opening }));
      nameSave('  First move  ');
      fireEvent.change(screen.getByLabelText(/Description/), {
        target: { value: '  Keep this reply  ' },
      });
      fireEvent.click(screen.getByRole('checkbox'));
      save();
      expect(mockExportScenarioToFile).not.toHaveBeenCalled();
      rerender(dialog(later));
      fireEvent.click(screen.getByRole('button', { name: 'Download JSON only' }));
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      const json = JSON.stringify(mockExportScenarioToFile.mock.calls[0][0]);
      const restored = await real.importScenarioFromFile({ text: async () => json } as File);
      expect(restored.opening).toEqual(JSON.parse(JSON.stringify(opening)));
      expect(restored).toMatchObject({
        name: 'First move',
        description: 'Keep this reply',
        keepSeats: true,
        state: { currentPlayer: 1, rngSeed: 123, moveHistory: [] },
      });
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).not.toHaveBeenCalled();
      expect(mockOnClose).not.toHaveBeenCalled();
      expect(screen.getByRole('status')).toHaveTextContent(/check your downloads/i);
      expect(screen.getByRole('checkbox')).not.toBeChecked();
      nameSave('Different notes');
      expect(screen.queryByRole('status')).toBeNull();
      rerender(dialog(another));
      expect(screen.queryByRole('button', { name: 'Download JSON only' })).toBeNull();
    });

    it('can retry a blocked download or save locally after freeing space', () => {
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('Storage unavailable');
      });
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('Blocked');
      });
      render(dialog(start));
      nameSave();
      save();
      const download = screen.getByRole('button', { name: 'Download JSON only' });
      fireEvent.click(download);
      expect(screen.getByRole('alert')).toHaveTextContent(/download failed/i);
      expect(mockOnSaved).not.toHaveBeenCalled();
      expect(mockOnClose).not.toHaveBeenCalled();
      nameSave('Updated');
      fireEvent.click(download);
      expect(mockExportScenarioToFile).toHaveBeenLastCalledWith(
        expect.objectContaining({ name: 'Updated' })
      );
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      save();
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(2);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
      expect(mockOnClose).toHaveBeenCalledTimes(1);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(2);
    });

    it('stores and exports the live position selected before naming it', () => {
      const real = jest.requireActual<typeof statePersistence>(
        '../../../src/client/sandbox/statePersistence'
      );
      localStorage.removeItem(CUSTOM_SCENARIOS_STORAGE_KEY);
      try {
        mockSaveCurrentGameState.mockImplementationOnce(real.saveCurrentGameState);
        const { rerender } = render(dialog(start));
        nameSave();
        fireEvent.click(screen.getByRole('checkbox'));
        rerender(dialog(later));
        expect(screen.getByText('Move 0 · Player 1 · Ring placement')).toBeVisible();
        save();
        const [saved] = loadCustomScenarios();
        expect(saved.description).toBe('Move 0 · Player 1 · Ring placement');
        expect(saved.name).toBe('Before reply');
        expect(saved.state.currentPlayer).toBe(1);
        expect(saved.state.moveHistory).toEqual([]);
        expect(saved.state.board.stacks).toEqual({});
        expect(saved.state.rngSeed).toBe(123);
        expect(mockExportScenarioToFile).toHaveBeenCalledWith(
          expect.objectContaining({
            id: saved.id,
            state: expect.objectContaining({ currentPlayer: 1 }),
          })
        );
      } finally {
        localStorage.removeItem(CUSTOM_SCENARIOS_STORAGE_KEY);
      }
    });

    it('retains the position and notes through a failed local save', () => {
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('No room');
      });
      const { rerender } = render(dialog(start));
      nameSave();
      fireEvent.change(screen.getByLabelText(/Description/), {
        target: { value: 'Find a defense' },
      });
      save();
      rerender(dialog(later));
      expect(screen.getByRole('alert')).toHaveTextContent('No room');
      save();
      expect(mockSaveCurrentGameState).toHaveBeenLastCalledWith(start, {
        name: 'Before reply',
        description: 'Find a defense',
      });
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
    });

    it('does not carry an unfinished draft over to another game', () => {
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('No room');
      });
      const { rerender } = render(dialog(start));
      nameSave();
      fireEvent.change(screen.getByLabelText(/Description/), { target: { value: 'First game' } });
      fireEvent.click(screen.getByRole('checkbox'));
      save();
      rerender(dialog(another));
      expect(screen.getByLabelText(/Name/)).toHaveValue('');
      expect(screen.getByLabelText(/Description/)).toHaveValue('');
      expect(screen.getByRole('checkbox')).not.toBeChecked();
      expect(screen.queryByRole('alert')).toBeNull();
      nameSave('Next puzzle');
      save();
      expect(mockSaveCurrentGameState).toHaveBeenLastCalledWith(another, { name: 'Next puzzle' });
      expect(mockExportScenarioToFile).not.toHaveBeenCalled();
    });

    it('captures a new position when reopened in the same game', () => {
      const { rerender } = render(dialog(start));
      nameSave();
      rerender(dialog(start, false));
      rerender(dialog(later));
      nameSave('After reply');
      save();
      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(later, { name: 'After reply' });
    });

    it('keeps the original export retry even after another game starts', () => {
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('Blocked');
      });
      const { rerender } = render(dialog(start));
      nameSave();
      fireEvent.click(screen.getByRole('checkbox'));
      save();
      rerender(dialog(another));
      fireEvent.click(screen.getByRole('button', { name: 'Retry export' }));
      expect(mockExportScenarioToFile.mock.calls[1][0]).toBe(
        mockExportScenarioToFile.mock.calls[0][0]
      );
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
    });

    it('accepts the first available board and keeps it through another update', () => {
      const { rerender } = render(dialog(null));
      nameSave();
      save();
      expect(screen.getByRole('alert')).toHaveTextContent('No game state available');
      rerender(dialog(start));
      expect(screen.queryByRole('alert')).toBeNull();
      rerender(dialog(later));
      expect(screen.getByText(/as it was when you opened this window/)).toBeInTheDocument();
      save();
      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(start, { name: 'Before reply' });
    });

    it('keeps the opening of the chosen game when the board changes or goes away', () => {
      const openingOf = (gameId: string) => () => ({ gameId }) as SerializedGameState;
      const saveDialog = (gameState: GameState | null, gameId: string) =>
        React.cloneElement(dialog(gameState), { getOpening: openingOf(gameId) });
      const { rerender } = render(saveDialog(start, 'first'));
      rerender(saveDialog(another, 'second'));
      nameSave();
      rerender(saveDialog(null, 'none'));
      save();
      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(another, {
        name: 'Before reply',
        opening: { gameId: 'second' },
      });
    });

    it('keeps the chosen position when the live board goes away', () => {
      const { rerender } = render(dialog(start));
      nameSave();
      rerender(dialog(null));
      save();
      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(start, { name: 'Before reply' });
    });
  });

  describe('visibility', () => {
    it('should not render when isOpen is false', () => {
      render(<SaveStateDialog isOpen={false} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    });

    it('should render when isOpen is true', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByRole('dialog')).toBeInTheDocument();
    });
  });

  describe('content', () => {
    it('should display the title', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByText('Save Game State')).toBeInTheDocument();
    });

    it('should display name input field', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByLabelText(/Name/)).toBeInTheDocument();
      expect(screen.getByPlaceholderText('My saved game')).toBeInTheDocument();
    });

    it('should display description textarea', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByLabelText(/Description/)).toBeInTheDocument();
      expect(screen.getByPlaceholderText('Describe this game state...')).toBeInTheDocument();
    });

    it('should display export checkbox', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByText('Also export as JSON file')).toBeInTheDocument();
      expect(screen.getByRole('checkbox')).toBeInTheDocument();
    });

    it('should display Cancel and Save buttons', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Save' })).toBeInTheDocument();
    });
  });

  describe('form interaction', () => {
    it('should allow typing in name field', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'My Test Save');

      expect(nameInput).toHaveValue('My Test Save');
    });

    it('should allow typing in description field', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const descInput = screen.getByLabelText(/Description/);
      await user.type(descInput, 'Test description');

      expect(descInput).toHaveValue('Test description');
    });

    it('should allow toggling export checkbox', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const checkbox = screen.getByRole('checkbox');
      expect(checkbox).not.toBeChecked();

      await user.click(checkbox);
      expect(checkbox).toBeChecked();
    });

    it('should disable Save button when name is empty', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const saveButton = screen.getByRole('button', { name: 'Save' });
      expect(saveButton).toBeDisabled();
    });

    it('should enable Save button when name is entered', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Valid Name');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      expect(saveButton).not.toBeDisabled();
    });
  });

  describe('saving', () => {
    it('should call saveCurrentGameState on save', async () => {
      const user = userEvent.setup();
      render(
        <SaveStateDialog
          isOpen={true}
          onClose={mockOnClose}
          gameState={mockGameState}
          onSaved={mockOnSaved}
        />
      );

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(mockGameState, {
        name: 'Test Save',
        description: undefined,
      });
    });

    it('saves the opening position with the game', async () => {
      const user = userEvent.setup();
      const opening = { gameId: 'opening' } as SerializedGameState; // only passed on
      render(
        <SaveStateDialog
          isOpen={true}
          onClose={mockOnClose}
          gameState={mockGameState}
          getOpening={() => opening}
        />
      );
      await user.type(screen.getByLabelText(/Name/), 'Test Save');
      await user.click(screen.getByRole('button', { name: 'Save' }));
      expect(mockSaveCurrentGameState).toHaveBeenCalledWith(
        mockGameState,
        expect.objectContaining({ opening })
      );
    });

    it('should call onSaved callback after saving', async () => {
      const user = userEvent.setup();
      render(
        <SaveStateDialog
          isOpen={true}
          onClose={mockOnClose}
          gameState={mockGameState}
          onSaved={mockOnSaved}
        />
      );

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      expect(mockOnSaved).toHaveBeenCalled();
    });

    it('should call onClose after saving', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      expect(mockOnClose).toHaveBeenCalled();
    });

    it('should export to file when checkbox is checked', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const checkbox = screen.getByRole('checkbox');
      await user.click(checkbox);

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      expect(mockExportScenarioToFile).toHaveBeenCalled();
    });

    it('should not export to file when checkbox is unchecked', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      expect(mockExportScenarioToFile).not.toHaveBeenCalled();
    });
  });

  describe('error handling', () => {
    it('should show error when no game state available', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={null} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      // Form submit
      fireEvent.submit(nameInput.closest('form')!);

      await waitFor(() => {
        expect(screen.getByText('No game state available to save')).toBeInTheDocument();
      });
    });

    it('should show error when name is empty on submit', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, '   '); // whitespace only

      // Form submit via Enter key
      fireEvent.submit(nameInput.closest('form')!);

      await waitFor(() => {
        expect(screen.getByText('Please enter a name for the saved state')).toBeInTheDocument();
      });
    });

    it('should show error when saveCurrentGameState throws', async () => {
      mockSaveCurrentGameState.mockImplementation(() => {
        throw new Error('Storage quota exceeded');
      });

      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Test Save');

      const saveButton = screen.getByRole('button', { name: 'Save' });
      await user.click(saveButton);

      await waitFor(() => {
        expect(screen.getByText('Storage quota exceeded')).toBeInTheDocument();
      });
    });
  });

  describe('cancel button', () => {
    it('should call onClose when Cancel is clicked', async () => {
      const user = userEvent.setup();
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const cancelButton = screen.getByRole('button', { name: 'Cancel' });
      await user.click(cancelButton);

      expect(mockOnClose).toHaveBeenCalled();
    });
  });

  describe('partial save and export', () => {
    const props = {
      isOpen: true,
      gameState: mockGameState,
      onClose: mockOnClose,
      onSaved: mockOnSaved,
    };
    function submitWithExport() {
      fireEvent.change(screen.getByLabelText(/Name/), { target: { value: 'Test Save' } });
      fireEvent.click(screen.getByRole('checkbox'));
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    }
    function rejectExport() {
      mockExportScenarioToFile.mockImplementationOnce(() => {
        throw new Error('Download blocked');
      });
    }

    it('requires a fresh Enter to retry a failed export from the name field', async () => {
      const user = userEvent.setup();
      rejectExport();
      render(<SaveStateDialog {...props} />);
      await user.click(screen.getByRole('checkbox'));
      await user.type(screen.getByLabelText(/Name/), 'Opening{Enter}');
      const retry = screen.getByRole('button', { name: 'Retry export' });
      expect(retry).toHaveFocus();
      expect(fireEvent.keyDown(retry, { key: 'Enter', repeat: true })).toBe(false);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      expect(mockOnClose).not.toHaveBeenCalled();
      await user.keyboard('{Enter}');
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(2);
      expect(mockOnClose).toHaveBeenCalledTimes(1);
    });

    it('prevents held Enter from repeating saves or fallback downloads', async () => {
      const user = userEvent.setup();
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('Storage full');
      });
      render(<SaveStateDialog {...props} />);
      const name = screen.getByLabelText(/Name/);
      await user.type(name, 'Opening{Enter}');
      const repeat = { key: 'Enter', repeat: true };
      const save = screen.getByRole('button', { name: 'Save' });
      const fallback = screen.getByRole('button', { name: 'Download JSON only' });
      expect(fireEvent.keyDown(name, repeat)).toBe(false);
      expect(fireEvent.keyDown(save, repeat)).toBe(false);
      fallback.focus();
      expect(fireEvent.keyDown(fallback, repeat)).toBe(false);
      expect(mockExportScenarioToFile).not.toHaveBeenCalled();
      await user.keyboard('{Enter}');
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      expect(mockOnClose).not.toHaveBeenCalled();
    });

    it('leaves held Enter in notes, composition and other keys to the browser', () => {
      render(<SaveStateDialog {...props} />);
      const name = screen.getByLabelText(/Name/);
      const repeat = { key: 'Enter', repeat: true };
      expect(fireEvent.keyDown(screen.getByLabelText(/Description/), repeat)).toBe(true);
      expect(fireEvent.keyDown(name, { ...repeat, isComposing: true })).toBe(true);
      expect(fireEvent.keyDown(name, { ...repeat, key: 'Backspace' })).toBe(true);
    });

    it('reports the local save immediately and offers only a file retry', () => {
      rejectExport();
      render(<SaveStateDialog {...props} />);
      submitWithExport();
      expect(screen.getByRole('alert')).toHaveTextContent(/saved locally.*export failed/i);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).toHaveBeenCalledWith(mockSaveCurrentGameState.mock.results[0].value);
      expect(mockOnClose).not.toHaveBeenCalled();
      expect(screen.getByLabelText(/Name/)).toBeDisabled();
      expect(screen.getByRole('checkbox')).toBeDisabled();
      fireEvent.click(screen.getByRole('button', { name: 'Close' }));
      expect(mockOnClose).toHaveBeenCalledTimes(1);
    });

    it('retries just the original file even if the board has since closed', () => {
      rejectExport();
      const { rerender } = render(<SaveStateDialog {...props} />);
      submitWithExport();
      const original = mockSaveCurrentGameState.mock.results[0].value;
      rerender(<SaveStateDialog {...props} gameState={null} />);
      const retry = screen.getByRole('button', { name: 'Retry export' });
      rejectExport();
      fireEvent.click(retry);
      expect(mockOnClose).not.toHaveBeenCalled();
      fireEvent.click(retry);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(3);
      for (const [scenario] of mockExportScenarioToFile.mock.calls) expect(scenario).toBe(original);
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(1);
      expect(mockOnSaved).toHaveBeenCalledTimes(1);
      expect(mockOnClose).toHaveBeenCalledTimes(1);
    });

    it('starts a new save after closing and reopening the dialog', () => {
      rejectExport();
      const { rerender } = render(<SaveStateDialog {...props} />);
      submitWithExport();
      rerender(<SaveStateDialog {...props} isOpen={false} />);
      rerender(<SaveStateDialog {...props} />);
      expect(screen.getByLabelText(/Name/)).toBeEnabled();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      fireEvent.change(screen.getByLabelText(/Name/), { target: { value: 'Second' } });
      fireEvent.click(screen.getByRole('button', { name: 'Save' }));
      expect(mockSaveCurrentGameState).toHaveBeenCalledTimes(2);
      expect(mockOnSaved).toHaveBeenCalledTimes(2);
      expect(mockExportScenarioToFile).toHaveBeenCalledTimes(1);
    });

    it('keeps local storage failures editable and never attempts export', () => {
      mockSaveCurrentGameState.mockImplementationOnce(() => {
        throw new Error('Storage full');
      });
      render(<SaveStateDialog {...props} />);
      submitWithExport();
      expect(screen.getByRole('alert')).toHaveTextContent('Storage full');
      expect(screen.queryByRole('link', { name: 'Open setup in a new tab' })).toBeNull();
      expect(screen.queryByText(/delete a position/i)).toBeNull();
      expect(mockOnSaved).not.toHaveBeenCalled();
      expect(mockExportScenarioToFile).not.toHaveBeenCalled();
      expect(screen.getByRole('button', { name: 'Save' })).toBeEnabled();
    });
  });

  describe('keyboard interactions', () => {
    it('should close on Escape key press', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      // The keydown handler is on the inner div with the form, not the dialog
      const dialogContent = screen.getByRole('dialog').querySelector('div')!;
      fireEvent.keyDown(dialogContent, { key: 'Escape' });

      expect(mockOnClose).toHaveBeenCalled();
    });
  });

  describe('accessibility', () => {
    it('should have aria-modal attribute', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-modal', 'true');
    });

    it('should have aria-labelledby pointing to title', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-labelledby', 'save-state-title');

      const title = document.getElementById('save-state-title');
      expect(title).toHaveTextContent('Save Game State');
    });

    it('should focus name input when dialog opens', () => {
      render(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      const nameInput = screen.getByLabelText(/Name/);
      expect(document.activeElement).toBe(nameInput);
    });
  });

  describe('form reset on open', () => {
    it('should reset form fields when dialog opens', async () => {
      const { rerender } = render(
        <SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />
      );

      const user = userEvent.setup();
      const nameInput = screen.getByLabelText(/Name/);
      await user.type(nameInput, 'Some name');

      // Close and reopen
      rerender(<SaveStateDialog isOpen={false} onClose={mockOnClose} gameState={mockGameState} />);

      rerender(<SaveStateDialog isOpen={true} onClose={mockOnClose} gameState={mockGameState} />);

      expect(screen.getByLabelText(/Name/)).toHaveValue('');
    });
  });
});
