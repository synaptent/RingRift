import '@testing-library/jest-dom';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import ChainPuzzlePage from '../../../src/client/pages/ChainPuzzlePage';
import { compactChainBank } from '../../../src/shared/puzzles/compactChainBank';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

jest.mock('../../../src/client/components/BoardView', () => ({ BoardView: () => null }));

const source = readFileSync(
  resolve(__dirname, '../../../src/shared/puzzles/hex8_2p_chain_capture.json'),
  'utf8'
);
const bank = JSON.parse(compactChainBank(source));
const originalFetch = globalThis.fetch;

describe('ChainPuzzlePage copy link navigation race', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    globalThis.fetch = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => bank,
    }) as typeof fetch;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('ignores a late clipboard resolution from Puzzle 1 after navigating to Puzzle 2', async () => {
    let resolveClipboard!: () => void;
    const writeText = jest.fn(
      () =>
        new Promise<void>((resolveCopy) => {
          resolveClipboard = resolveCopy;
        })
    );
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    render(
      <MemoryRouter>
        <ChainPuzzlePage />
      </MemoryRouter>
    );
    await act(async () => {
      await jest.advanceTimersByTimeAsync(0);
    });

    expect(screen.getByRole('heading', { name: /puzzle 1 of/i })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));

    // Player navigates to Puzzle 2 before Puzzle 1 clipboard finishes.
    fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
    expect(screen.getByRole('heading', { name: /puzzle 2 of/i })).toBeVisible();

    await act(async () => {
      resolveClipboard();
      await Promise.resolve();
    });

    // Puzzle 2 must NOT claim "Link copied" for Puzzle 1's URL.
    expect(screen.getByRole('button', { name: 'Copy link' })).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Link copied' })).not.toBeInTheDocument();
  });

  it('ignores a late clipboard rejection from Puzzle 1 after navigating to Puzzle 2', async () => {
    let rejectClipboard!: (err: Error) => void;
    const writeText = jest.fn(
      () =>
        new Promise<void>((_resolveCopy, rejectCopy) => {
          rejectClipboard = rejectCopy;
        })
    );
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });

    render(
      <MemoryRouter>
        <ChainPuzzlePage />
      </MemoryRouter>
    );
    await act(async () => {
      await jest.advanceTimersByTimeAsync(0);
    });

    fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));
    fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
    expect(screen.getByRole('heading', { name: /puzzle 2 of/i })).toBeVisible();

    await act(async () => {
      rejectClipboard(new Error('permission denied'));
      await Promise.resolve();
    });

    // Puzzle 2 must NOT display Puzzle 1's share URL as a fallback status.
    expect(screen.queryByText(/Share link:/)).not.toBeInTheDocument();
  });

  it('stops saying "Link copied" after 3 seconds, even while a second copy is pending', async () => {
    const writeText = jest
      .fn<Promise<void>, [string]>()
      .mockResolvedValueOnce(undefined)
      .mockReturnValueOnce(new Promise(() => undefined));
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    render(
      <MemoryRouter>
        <ChainPuzzlePage />
      </MemoryRouter>
    );
    await act(async () => {
      await jest.advanceTimersByTimeAsync(0);
    });

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));
      await Promise.resolve();
    });
    fireEvent.click(screen.getByRole('button', { name: 'Link copied' }));
    act(() => {
      jest.advanceTimersByTime(3000);
    });

    expect(screen.getByRole('button', { name: 'Copy link' })).toBeVisible();
  });
});
