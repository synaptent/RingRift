import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import {
  NotationImportButton,
  SAMPLE_HEX8_RGN,
} from '../../../src/client/components/NotationImportDialog';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { MAX_RGN_IMPORT_BYTES, replayGameNotation } from '../../../src/shared/engine/gameNotation';
import type { GameReview } from '../../../src/client/services/gameReview';

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

describe('Issue #107 client Export & Import UI', () => {
  it('exports canonical RGN with finished-game headers and handles clipboard success and blocked fallback', async () => {
    const replayed = replayGameNotation(SAMPLE_HEX8_RGN);
    const finishedFinal = {
      ...replayed.finalState,
      gameStatus: 'completed' as const,
      winner: 1,
      players: replayed.finalState.players.map((p) => ({
        ...p,
        username: p.playerNumber === 1 ? 'Alice' : 'Bob',
      })),
    };
    const states = [...replayed.states.slice(0, -1), finishedFinal];
    const review: GameReview = {
      moves: replayed.moves,
      boardAt: (step) => states[step]?.board ?? null,
      stateAt: (step) => states[step] ?? null,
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
    expect(textarea.value).toContain('[Result "1-0"]');
    expect(textarea.value).toContain('[Winner "1"]');
    expect(textarea.value).toContain('[Player1 "Alice"]');
    expect(textarea.value).toContain('[Player2 "Bob"]');
    expect(textarea.value).toContain('1. P1:R e5');
    expect(textarea.value).toContain('P1:NL');
    // Compact (lossy) mode toggle must not be offered
    expect(screen.queryByRole('button', { name: 'Compact' })).not.toBeInTheDocument();

    // Copy RGN succeeds
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy RGN' }));
    });
    expect(writeText).toHaveBeenCalledWith(textarea.value);
    expect(screen.getByRole('button', { name: 'Copied RGN' })).toBeVisible();

    // When clipboard is blocked, render visible fallback instructions
    writeText.mockRejectedValueOnce(new Error('Clipboard blocked'));
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copied RGN' }));
    });
    expect(screen.getByTestId('review-notation-copy-feedback')).toHaveTextContent(
      /Select & copy below/i
    );
  });

  it('imports RGN in NotationImportButton, catches errors, rejects >1MB files, previews, and loads into Sandbox', () => {
    const onImportScenario = jest.fn();
    render(<NotationImportButton onImportScenario={onImportScenario} />);

    fireEvent.click(screen.getByTestId('open-notation-import'));
    const input = screen.getByTestId('notation-import-input');

    // Invalid input shows clear error
    fireEvent.change(input, { target: { value: '[Board "hex8"]\n[Players "2"]\n\n1. P1:R z99' } });
    fireEvent.click(screen.getByRole('button', { name: /Validate/i }));
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/out of bounds/i);

    // Oversized file upload is rejected immediately before FileReader loads it
    const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    const hugeFile = new File(['x'], 'huge.rgn', { type: 'text/plain' });
    Object.defineProperty(hugeFile, 'size', { value: MAX_RGN_IMPORT_BYTES + 1024 });
    fireEvent.change(fileInput, { target: { files: [hugeFile] } });
    expect(screen.getByTestId('notation-import-error')).toHaveTextContent(/too large/i);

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
