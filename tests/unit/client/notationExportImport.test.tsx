import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  NotationImportButton,
  SAMPLE_HEX8_RGN,
} from '../../../src/client/components/NotationImportDialog';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { replayGameNotation } from '../../../src/shared/engine/gameNotation';
import type { GameReview } from '../../../src/client/services/gameReview';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('Issue #107 client Export & Import UI', () => {
  it('exports canonical and compact RGN from GameReviewDialog and copies to clipboard', async () => {
    const replayed = replayGameNotation(SAMPLE_HEX8_RGN);
    const review: GameReview = {
      moves: replayed.moves,
      boardAt: (step) => replayed.states[step]?.board ?? null,
    };

    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={jest.fn()} offline />);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Export notation' }));
    const textarea = screen.getByTestId('review-notation-text') as HTMLTextAreaElement;
    expect(textarea.value).toContain('[Board "hex8"]');
    expect(textarea.value).toContain('1. P1:R e5');
    expect(textarea.value).toContain('P1:NL');

    // Toggle to Compact display mode -> omits bookkeeping moves
    fireEvent.click(screen.getByRole('button', { name: 'Compact' }));
    expect(textarea.value).not.toContain('P1:NL');
    expect(textarea.value).toContain('1. P1:R e5');

    // Copy RGN
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy RGN' }));
    });
    expect(writeText).toHaveBeenCalledWith(textarea.value);
    expect(screen.getByRole('button', { name: 'Copied RGN' })).toBeVisible();
  });

  it('imports RGN in NotationImportButton, catches errors, previews, and loads into Sandbox', () => {
    const onImportScenario = jest.fn();
    render(<NotationImportButton onImportScenario={onImportScenario} />);

    fireEvent.click(screen.getByTestId('open-notation-import'));
    const input = screen.getByTestId('notation-import-input');

    // Invalid input shows clear error
    fireEvent.change(input, { target: { value: '[Board "hex8"]\n[Players "2"]\n\n1. P1:R z99' } });
    fireEvent.click(screen.getByRole('button', { name: /Validate/i }));
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/out of bounds/i);

    // Load sample Hex8 game -> previews & loads into Sandbox
    fireEvent.click(screen.getByRole('button', { name: 'Load sample Hex8 game' }));
    expect(screen.getByTestId('notation-import-preview')).toHaveTextContent(/hex8 · 2 players/i);

    fireEvent.click(screen.getByRole('button', { name: 'Load into Sandbox' }));
    expect(onImportScenario).toHaveBeenCalledTimes(1);
    const loadedScenario = onImportScenario.mock.calls[0][0];
    expect(loadedScenario.boardType).toBe('hex8');
    expect(loadedScenario.playerCount).toBe(2);
    expect(loadedScenario.state.board.type).toBe('hex8');
  });
});
