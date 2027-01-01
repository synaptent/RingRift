import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import {
  BoardControlsOverlay,
  BoardControlsOverlayMode,
} from '../../../src/client/components/BoardControlsOverlay';

describe('BoardControlsOverlay', () => {
  const defaultProps = {
    mode: 'backend' as BoardControlsOverlayMode,
    onClose: jest.fn(),
  };

  it('distinguishes adding a ring from clearing a selection on this device', () => {
    render(<BoardControlsOverlay {...defaultProps} mode="sandbox" />);
    const help = screen.getByTestId('board-controls-basic-section');
    expect(help).toHaveTextContent(/press it again to add a ring/i);
    expect(help).toHaveTextContent(/must move that stack/i);
    expect(help).not.toHaveTextContent(/again to cancel|let go .*press it again/i);
    expect(help).toHaveTextContent(/Undo to take back the placement/);
  });

  it('names the online preview control without promising an undo after sending', () => {
    render(<BoardControlsOverlay {...defaultProps} mode="backend" />);
    const help = screen.getByTestId('board-controls-basic-section');
    expect(help).toHaveTextContent(/preview.*Take it back or press Esc/);
    expect(help).not.toHaveTextContent(/Undo|let go .*press it again/i);
  });

  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('is a labelled modal dialog', () => {
    render(<BoardControlsOverlay {...defaultProps} />);
    const dialog = screen.getByRole('dialog', { name: 'Controls' });
    expect(dialog).toHaveAttribute('aria-modal', 'true');
  });

  it.each([
    ['backend', /press the same space again/, true],
    ['sandbox', /up to three before you move/, false],
    ['spectator', /You are watching/, false],
  ] as const)('explains the board and the keys for %s', (mode, text, canResign) => {
    render(<BoardControlsOverlay {...defaultProps} mode={mode} />);
    expect(screen.getByTestId('board-controls-basic-section')).toHaveTextContent(text);
    const keys = screen.getByTestId('board-controls-keyboard-section');
    expect(keys).toHaveTextContent('Move around the board');
    expect(keys).toHaveTextContent('Turn sound on or off');
    expect(screen.queryByText('Resign') !== null).toBe(canResign);
    // Someone watching cannot use the keys that play.
    expect(screen.queryByText('Press the outlined space') !== null).toBe(mode !== 'spectator');
  });

  describe('closing', () => {
    it('calls onClose from the close button', async () => {
      const onClose = jest.fn();
      render(<BoardControlsOverlay {...defaultProps} onClose={onClose} />);
      await userEvent.setup().click(screen.getByRole('button', { name: 'Close board controls' }));
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('calls onClose when Escape key is pressed', () => {
      const onClose = jest.fn();
      render(<BoardControlsOverlay {...defaultProps} onClose={onClose} />);

      fireEvent.keyDown(document, { key: 'Escape' });

      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('calls onClose when backdrop is clicked', async () => {
      const onClose = jest.fn();
      const user = userEvent.setup();
      render(<BoardControlsOverlay {...defaultProps} onClose={onClose} />);

      // Click on the backdrop (the outer dialog element)
      await user.click(screen.getByTestId('board-controls-overlay'));

      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('does not call onClose when clicking inside the card', async () => {
      const onClose = jest.fn();
      const user = userEvent.setup();
      render(<BoardControlsOverlay {...defaultProps} onClose={onClose} />);

      // Click on content inside the card
      await user.click(screen.getByRole('heading', { name: 'Controls' }));

      expect(onClose).not.toHaveBeenCalled();
    });
  });

  describe('focus management', () => {
    it('focuses close button on mount', async () => {
      render(<BoardControlsOverlay {...defaultProps} />);

      await waitFor(() => {
        expect(screen.getByTestId('board-controls-close-button')).toHaveFocus();
      });
    });

    it('returns focus to previously focused element on unmount', async () => {
      const button = document.createElement('button');
      button.textContent = 'Previous focus';
      document.body.appendChild(button);
      button.focus();

      const { unmount } = render(<BoardControlsOverlay {...defaultProps} />);

      // Close button should have focus now
      await waitFor(() => {
        expect(screen.getByTestId('board-controls-close-button')).toHaveFocus();
      });

      unmount();

      expect(button).toHaveFocus();

      document.body.removeChild(button);
    });

    it('traps focus with Tab key - wraps from last to first', () => {
      render(<BoardControlsOverlay {...defaultProps} />);

      const closeButton = screen.getByTestId('board-controls-close-button');
      closeButton.focus();

      // Tab should stay within the dialog
      fireEvent.keyDown(document, { key: 'Tab' });

      // Focus should wrap to first focusable element (close button is only focusable)
      expect(closeButton).toHaveFocus();
    });

    it('traps focus with Shift+Tab - wraps from first to last', () => {
      render(<BoardControlsOverlay {...defaultProps} />);

      const closeButton = screen.getByTestId('board-controls-close-button');
      closeButton.focus();

      // Shift+Tab should wrap to last focusable (same element in this case)
      fireEvent.keyDown(document, { key: 'Tab', shiftKey: true });

      expect(closeButton).toHaveFocus();
    });
  });
});
