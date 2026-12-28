import '@testing-library/jest-dom';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import {
  loadSolvedPuzzleIds,
  SOLVED_PUZZLES_STORAGE_KEY,
} from '../../../src/client/utils/puzzleProgress';
import ChainPuzzlePage from '../../../src/client/pages/ChainPuzzlePage';
import {
  AccessibilityProvider,
  type ColorVisionMode,
} from '../../../src/client/contexts/AccessibilityContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { getPlayerColors } from '../../../src/client/adapters/gameViewModels';
import { compactChainBank, type ChainPuzzle } from '../../../src/shared/puzzles/compactChainBank';

// The site navigation on this page asks who is signed in.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null, logout: jest.fn() }),
}));

jest.mock('../../../src/client/components/BoardView', () => {
  const { createElement } = jest.requireActual<typeof import('react')>('react');
  return {
    BoardView: ({ chainCapturePath }: { chainCapturePath?: unknown[] }) =>
      chainCapturePath
        ? createElement('div', { 'data-testid': 'path' }, JSON.stringify(chainCapturePath))
        : null,
  };
});

const source = readFileSync(
  resolve(__dirname, '../../../src/shared/puzzles/hex8_2p_chain_capture.json'),
  'utf8'
);
const bank = JSON.parse(compactChainBank(source));
const good = { ok: true, json: async () => bank };
const originalFetch = globalThis.fetch;
const request = jest.fn();

function show() {
  return render(
    <MemoryRouter>
      <ChainPuzzlePage />
    </MemoryRouter>
  );
}

function advance(ms: number) {
  return act(async () => {
    await jest.advanceTimersByTimeAsync(ms);
  });
}

describe('puzzle loading', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    globalThis.fetch = request.mockReset();
  });
  afterEach(() => {
    globalThis.fetch = originalFetch;
    jest.useRealTimers();
  });

  it('keeps direct links on the selected path through recovery, navigation and sharing', async () => {
    request.mockResolvedValueOnce(good);
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    render(
      <MemoryRouter initialEntries={['/puzzles/unknown?id=' + bank.puzzles[2].id]}>
        <Routes>
          <Route path="/puzzles/:puzzleId" element={<ChainPuzzlePage />} />
        </Routes>
      </MemoryRouter>
    );
    await advance(0);
    expect(screen.getByRole('alert')).toHaveTextContent('does not match');
    fireEvent.click(screen.getByRole('button', { name: 'Open first puzzle' }));
    expect(screen.getByRole('heading', { name: /puzzle 1 of/i })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
    expect(screen.getByRole('heading', { name: /puzzle 2 of/i })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));
    await advance(0);
    expect(writeText).toHaveBeenCalledWith(
      window.location.origin + '/puzzles/' + bank.puzzles[1].id
    );
    fireEvent.click(screen.getByRole('button', { name: /Prev/ }));
    expect(screen.getByRole('heading', { name: /puzzle 1 of/i })).toBeVisible();
    expect(request).toHaveBeenCalledTimes(1);
  });

  it('reveals the starting cell and every landing, then clears the overlay on reset', async () => {
    request.mockResolvedValueOnce(good);
    show();
    await advance(0);
    expect(screen.queryByTestId('path')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Show solution' }));
    const { moves } = (bank.puzzles[0] as ChainPuzzle).solution;
    expect(JSON.parse(screen.getByTestId('path').textContent!)).toEqual([
      moves[0].from,
      ...moves.map((move) => move.to),
    ]);
    fireEvent.click(screen.getByRole('button', { name: 'Restart' }));
    expect(screen.queryByTestId('path')).toBeNull();
  });

  it.each([null, { score: { rings: 6 } }])(
    'keeps adjacent challenges playable when another solution is damaged (%j)',
    async (solution) => {
      const [first, second, third] = bank.puzzles;
      const puzzles = [first, { ...second, solution }, third];
      request.mockResolvedValueOnce({
        ok: true,
        json: async () => ({ ...bank, count: 3, puzzles }),
      });
      show();
      await advance(0);
      expect(screen.getByRole('button', { name: 'Hint' })).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
      expect(screen.getByText(/invalid position or solution/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Hint' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
      expect(screen.getByRole('button', { name: 'Hint' })).toBeVisible();
      expect(screen.getByRole('heading', { name: /puzzle 3 of 3/i })).toBeVisible();
      expect(request).toHaveBeenCalledTimes(1);
    }
  );

  it('keeps invalid targets out of difficulty filters without renumbering the bank', async () => {
    const [first, second, third] = bank.puzzles;
    const puzzles = [first, { ...second, solution: { ...second.solution, score: '6' } }, third];
    request.mockResolvedValueOnce({ ok: true, json: async () => ({ ...bank, count: 3, puzzles }) });
    show();
    await advance(0);
    fireEvent.click(screen.getByText(/^Browse all/));
    expect(screen.getByRole('button', { name: 'Puzzle 2, target unavailable' })).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: '6+ rings' }));
    expect(screen.queryByRole('button', { name: /^Puzzle 2,/ })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'All (3)' }));
    fireEvent.click(screen.getByRole('button', { name: /^Puzzle 3,/ }));
    expect(screen.getByRole('heading', { name: /puzzle 3 of 3/i })).toBeVisible();
  });

  it.each(['fetch', 'body'])(
    'offers Retry after a stalled %s and ignores its late result',
    async (stage) => {
      let release!: (value: unknown) => void;
      const pending = new Promise((resolvePending) => {
        release = resolvePending;
      });
      request
        .mockImplementationOnce(() =>
          stage === 'fetch'
            ? pending
            : new Promise((done) => setTimeout(() => done({ ok: true, json: () => pending }), 5000))
        )
        .mockResolvedValueOnce(good);
      show();
      const signal = request.mock.calls[0][1].signal;
      await advance(7999);
      expect(screen.getByRole('status')).toHaveTextContent('Loading puzzles');
      await advance(1);
      expect(screen.getByRole('alert')).toHaveTextContent('Could not load');
      expect(screen.queryByText(/Loading puzzles/)).toBeNull();
      expect(signal.aborted).toBe(true);
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      await advance(0);
      expect(request).toHaveBeenCalledTimes(2);
      expect(request.mock.calls[1][1].signal.aborted).toBe(false);
      expect(screen.getByRole('button', { name: 'Hint' })).toBeVisible();
      const stale = { ...bank, count: 1, puzzles: bank.puzzles.slice(0, 1) };
      release(stage === 'fetch' ? { ok: true, json: async () => stale } : stale);
      await advance(9000);
      expect(screen.getByText('Puzzle 1 of ' + bank.count)).toBeVisible();
      expect(screen.queryByRole('alert')).toBeNull();
    }
  );

  describe('puzzle palette', () => {
    const storageKey = 'ringrift-accessibility-preferences';

    afterEach(() => {
      localStorage.removeItem(storageKey);
      delete document.documentElement.dataset.colorVision;
    });

    it.each<[ColorVisionMode, number, string]>([
      ['normal', 1, 'orange'],
      ['normal', 2, 'teal'],
      ['deuteranopia', 1, 'blue'],
      ['deuteranopia', 2, 'orange'],
      ['protanopia', 1, 'blue'],
      ['protanopia', 2, 'orange'],
      ['tritanopia', 1, 'pink'],
      ['tritanopia', 2, 'cyan'],
    ])('matches %s board rings for player %i', async (colorVisionMode, player, name) => {
      const puzzle = bank.puzzles.find((p: ChainPuzzle) => p.state.currentPlayer === player);
      localStorage.setItem(storageKey, JSON.stringify({ colorVisionMode }));
      request.mockResolvedValueOnce(good);
      render(
        <AccessibilityProvider>
          <MemoryRouter initialEntries={['/puzzles?id=' + encodeURIComponent(puzzle.id)]}>
            <ChainPuzzlePage />
          </MemoryRouter>
        </AccessibilityProvider>
      );
      await advance(0);
      const legend = screen.getByText(/^Player [12] /);
      expect(legend).toHaveTextContent('Player ' + player + ' (' + name + ')');
      const { ring, ringBorder } = getPlayerColors(player, colorVisionMode);
      expect(legend.querySelector('[aria-hidden="true"]')).toHaveClass(ring, ringBorder);
    });

    it.each([
      ['poster', 1, 'blue'],
      ['poster', 2, 'yellow'],
      ['chart', 1, 'plum'],
      ['chart', 2, 'blue'],
      ['notebook', 1, 'blue'],
      ['notebook', 2, 'rust'],
      ['approachable', 1, 'red'],
      ['lattice', 1, 'black'],
      ['lattice', 2, 'white'],
      ['original', 1, 'green'],
      ['original', 2, 'blue'],
    ])("names the %s look's own colour for player %i", async (look, player, name) => {
      const puzzle = bank.puzzles.find((p: ChainPuzzle) => p.state.currentPlayer === player);
      localStorage.setItem('ringrift:look', look);
      request.mockResolvedValueOnce(good);
      render(
        <ThemeProvider>
          <MemoryRouter initialEntries={['/puzzles?id=' + encodeURIComponent(puzzle.id)]}>
            <ChainPuzzlePage />
          </MemoryRouter>
        </ThemeProvider>
      );
      await advance(0);
      expect(screen.getByText(/^Player [12] /)).toHaveTextContent(`Player ${player} (${name})`);
      localStorage.removeItem('ringrift:look');
    });
  });

  describe('puzzle interaction by coordinate', () => {
    const button = (name: string | RegExp) => screen.getByRole('button', { name });
    async function choose(name: string | RegExp) {
      const option = button(name);
      option.focus();
      fireEvent.click(option);
      await advance(20);
    }

    beforeEach(async () => {
      request.mockResolvedValueOnce(good);
      show();
      await advance(0);
      fireEvent.click(screen.getByText('Play by coordinate'));
    });

    it.each(['h7', 'h8'])('focuses Restart for a short chain ending on %s', async (to) => {
      await choose('Choose stack h4');
      expect(screen.getByText('Land from h4')).toHaveFocus();
      await choose(new RegExp('^Land on ' + to + ','));
      expect(screen.getByRole('status')).toHaveTextContent('That chain ended early');
      expect(screen.getByRole('status')).toHaveTextContent('Try a different first jump');
      expect(button('Restart')).toHaveFocus();
      fireEvent.click(button('Restart'));
      expect(screen.getByText('0 of 3 captured')).toBeVisible();
      expect(button('Hint')).toBeEnabled();
    });

    it('restarts the shown line after a different opening jump', async () => {
      await choose('Choose stack h4');
      await choose(/^Land on h7,/);
      fireEvent.click(button('Show solution'));
      fireEvent.click(button('Step solution on board'));
      expect(screen.getByRole('status')).toHaveTextContent('Solution step 1 of 3: h4 → h9');
      fireEvent.click(screen.getByText('Play by coordinate'));
      expect(screen.getByText('Land from h9')).toBeVisible();
    });

    it('keeps the next landing in reach and focuses Next puzzle only after solving', async () => {
      for (const [from, to] of [
        ['h4', 'h9'],
        ['h9', 'c4'],
        ['c4', 'f7'],
      ]) {
        fireEvent.click(button('Hint'));
        expect(screen.getByRole('status')).toHaveTextContent('Jump from ' + from + ' to ' + to);
        await choose(new RegExp('^Land on ' + to + ','));
        if (from === 'h4') expect(screen.getByRole('status')).toHaveTextContent('Correct first jump');
        if (to !== 'f7') {
          expect(screen.getByText('Land from ' + to)).toHaveFocus();
          expect(screen.getByRole('status')).toHaveTextContent('Keep capturing');
        }
      }
      expect(screen.getByRole('status')).toHaveTextContent('Solved!');
      expect(button('Next puzzle')).toHaveFocus();
    });

    it('clears the hint on changing stack or restarting', () => {
      for (const action of ['Change stack', 'Restart']) {
        fireEvent.click(button('Hint'));
        expect(screen.getByRole('status')).toHaveTextContent('Jump from h4 to h9');
        fireEvent.click(button(action));
        expect(screen.getByRole('status')).toHaveTextContent('Choose your stack');
        expect(button('Choose stack h4')).toBeEnabled();
        expect(screen.queryByRole('button', { name: /^Land on / })).toBeNull();
      }
    });
  });

  it('cancels a pending attempt on unmount', async () => {
    request.mockReturnValueOnce(new Promise(() => {}));
    const { unmount } = show();
    unmount();
    expect(request.mock.calls[0][1].signal.aborted).toBe(true);
    expect(jest.getTimerCount()).toBe(0);
    await advance(9000);
    expect(request).toHaveBeenCalledTimes(1);
  });

  it('clears the deadline after normal success', async () => {
    request.mockResolvedValueOnce(good);
    show();
    await advance(0);
    expect(jest.getTimerCount()).toBe(0);
    await advance(9000);
    expect(screen.getByRole('button', { name: 'Hint' })).toBeVisible();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(request.mock.calls[0][1].signal.aborted).toBe(false);
  });

  it('shows an immediate failure without waiting for the deadline', async () => {
    request.mockResolvedValueOnce({ ok: false });
    show();
    await advance(0);
    expect(screen.getByRole('button', { name: 'Retry' })).toBeVisible();
    expect(jest.getTimerCount()).toBe(0);
  });
});

describe('Issue #104 Hex8 player features (progress, undo, step solution, daily, filter, share)', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    localStorage.removeItem('ringrift_solved_puzzles_v1');
    globalThis.fetch = request.mockReset();
    request.mockResolvedValue(good);
  });
  afterEach(() => {
    localStorage.removeItem('ringrift_solved_puzzles_v1');
    globalThis.fetch = originalFetch;
    jest.useRealTimers();
  });

  function solveFirst() {
    fireEvent.click(screen.getByRole('button', { name: 'Choose stack h4' }));
    fireEvent.click(screen.getByRole('button', { name: /^Land on h9,/ }));
    fireEvent.click(screen.getByRole('button', { name: /^Land on c4,/ }));
    fireEvent.click(screen.getByRole('button', { name: /^Land on f7,/ }));
  }

  it('keeps a solve from another tab even before its storage event reaches this page', async () => {
    const view = show();
    await advance(0);
    fireEvent.click(screen.getByText('Play by coordinate'));
    const first = bank.puzzles[0].id;
    const second = bank.puzzles[1].id;
    localStorage.setItem(SOLVED_PUZZLES_STORAGE_KEY, JSON.stringify([second]));
    solveFirst();
    expect(loadSolvedPuzzleIds()).toEqual(new Set([first, second]));
    expect(screen.getByText(`2/${bank.count} solved`)).toBeVisible();
    view.unmount();
    show();
    await advance(0);
    expect(screen.getByText(`2/${bank.count} solved`)).toBeVisible();
  });

  it('refreshes solved counts after another tab saves or clears without disturbing a jump', async () => {
    show();
    await advance(0);
    fireEvent.click(screen.getByText('Play by coordinate'));
    fireEvent.click(screen.getByRole('button', { name: 'Choose stack h4' }));
    fireEvent.click(screen.getByRole('button', { name: /^Land on h9,/ }));
    const key = SOLVED_PUZZLES_STORAGE_KEY;
    // A queued event can be older than the current stored list.
    localStorage.setItem(key, JSON.stringify([bank.puzzles[1].id, bank.puzzles[2].id]));
    fireEvent(
      window,
      new StorageEvent('storage', { key, storageArea: localStorage, newValue: '[]' })
    );
    expect(screen.getByText(`2/${bank.count} solved`)).toBeVisible();
    expect(screen.getByText('1 of 3 captured')).toBeVisible();
    localStorage.removeItem(key);
    fireEvent(window, new StorageEvent('storage', { key: null, storageArea: localStorage }));
    expect(screen.getByText(`0/${bank.count} solved`)).toBeVisible();
    expect(screen.getByText('1 of 3 captured')).toBeVisible();
  });

  it('keeps displayed progress when a storage notification arrives during a blocked read', async () => {
    const key = SOLVED_PUZZLES_STORAGE_KEY;
    localStorage.setItem(key, JSON.stringify([bank.puzzles[1].id]));
    show();
    await advance(0);
    const read = jest.spyOn(Storage.prototype, 'getItem').mockImplementationOnce(() => {
      throw new Error('Blocked');
    });
    try {
      fireEvent(window, new StorageEvent('storage', { key, storageArea: localStorage }));
      expect(screen.getByText(`1/${bank.count} solved`)).toBeVisible();
    } finally {
      read.mockRestore();
    }
  });

  it('keeps an unsaved solve in this tab and merges it on the next successful solve', async () => {
    show();
    await advance(0);
    fireEvent.click(screen.getByText('Play by coordinate'));
    const write = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Quota exceeded');
    });
    try {
      solveFirst();
      expect(screen.getByText(`1/${bank.count} solved`)).toBeVisible();
      expect(loadSolvedPuzzleIds().size).toBe(0);
    } finally {
      write.mockRestore();
    }

    const key = SOLVED_PUZZLES_STORAGE_KEY;
    localStorage.setItem(key, JSON.stringify([bank.puzzles[1].id]));
    fireEvent(window, new StorageEvent('storage', { key, storageArea: localStorage }));
    expect(screen.getByText(`2/${bank.count} solved`)).toBeVisible();
    expect(loadSolvedPuzzleIds().size).toBe(1);
    fireEvent.click(screen.getByRole('button', { name: 'Restart' }));
    solveFirst();
    expect(loadSolvedPuzzleIds()).toEqual(new Set([bank.puzzles[0].id, bank.puzzles[1].id]));
  });

  it('does not restore cleared solves from the list loaded on mount', async () => {
    const key = SOLVED_PUZZLES_STORAGE_KEY;
    localStorage.setItem(key, JSON.stringify([bank.puzzles[1].id]));
    show();
    await advance(0);
    localStorage.removeItem(key);
    fireEvent.click(screen.getByText('Play by coordinate'));
    solveFirst();
    expect(loadSolvedPuzzleIds()).toEqual(new Set([bank.puzzles[0].id]));
    expect(screen.getByText(`1/${bank.count} solved`)).toBeVisible();
  });

  it('persists solved progress, supports Undo step, and navigates Prev/Next/Daily/Filter', async () => {
    show();
    await advance(0);
    expect(screen.getByText(`0/${bank.count} solved`)).toBeVisible();

    // Take 1 jump via Play by coordinate, then Undo step back to 0 of 3
    fireEvent.click(screen.getByText('Play by coordinate'));
    fireEvent.click(screen.getByRole('button', { name: 'Choose stack h4' }));
    fireEvent.click(screen.getByRole('button', { name: /^Land on h9,/ }));
    expect(screen.getByText('1 of 3 captured')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Undo step' }));
    expect(screen.getByText('0 of 3 captured')).toBeVisible();
    expect(screen.getByRole('status')).toHaveTextContent('Undid last jump');

    // Solve puzzle #1 completely -> updates solved count & localStorage
    solveFirst();
    expect(screen.getByRole('status')).toHaveTextContent('Solved!');
    expect(screen.getByText(`1/${bank.count} solved`)).toBeVisible();
    expect(screen.getByText('Solved')).toBeVisible();

    // Next -> Prev returns cleanly to Puzzle 1
    fireEvent.click(screen.getByRole('button', { name: /Next puzzle/ }));
    expect(screen.getByText(`Puzzle 2 of ${bank.count}`)).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: /Prev/ }));
    expect(screen.getByText(`Puzzle 1 of ${bank.count}`)).toBeVisible();

    // Browse puzzles difficulty filter (6+ rings) jumps to a hard puzzle
    fireEvent.click(screen.getByText(/^Browse all/));
    fireEvent.click(screen.getByRole('button', { name: '6+ rings' }));
    const hardButtons = screen.getAllByRole('button', { name: /Puzzle \d+, [6-9]|10 rings/ });
    expect(hardButtons.length).toBeGreaterThan(0);
    fireEvent.click(hardButtons[0]);
    expect(screen.getByText(/Capture (?:[6-9]|10) rings in one turn\./)).toBeVisible();
    // No false uniqueness or misleading difficulty labels
    expect(screen.queryByText(/Unique best chain/i)).toBeNull();
    expect(screen.queryByText(/Difficulty:/i)).toBeNull();
  });

  it('does not count stepping to the last jump and manually playing it as solved', async () => {
    show();
    await advance(0);
    fireEvent.click(screen.getByRole('button', { name: 'Show solution' }));
    const stepBtn = screen.getByRole('button', { name: 'Step solution on board' });
    // Step through jumps 1 and 2 via solution playback
    fireEvent.click(stepBtn);
    fireEvent.click(stepBtn);
    expect(screen.getByText('2 of 3 captured')).toBeVisible();

    // Manually play the final jump (c4 -> f7)
    fireEvent.click(screen.getByText('Play by coordinate'));
    fireEvent.click(screen.getByRole('button', { name: /^Land on f7,/ }));
    expect(screen.getByText('3 of 3 captured')).toBeVisible();
    expect(screen.getByRole('status')).toHaveTextContent('Restart to solve it yourself');
    expect(screen.getByText(`0/${bank.count} solved`)).toBeVisible();
  });

  it('keeps the share link visible when clipboard copying fails', async () => {
    const writeText = jest.fn().mockRejectedValue(new Error('Clipboard blocked'));
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    show();
    await advance(0);
    fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));
    await advance(0);
    expect(screen.getByText(/Share link:.*\?id=/)).toBeVisible();
    // Must stay visible past 3 seconds so the user can manually copy it
    await advance(10_000);
    expect(screen.getByText(/Share link:.*\?id=/)).toBeVisible();
  });

  it('steps through the winning solution on the board without marking solved', async () => {
    show();
    await advance(0);
    fireEvent.click(screen.getByRole('button', { name: 'Show solution' }));
    const stepBtn = screen.getByRole('button', { name: 'Step solution on board' });
    fireEvent.click(stepBtn);
    expect(screen.getByText('1 of 3 captured')).toBeVisible();
    fireEvent.click(stepBtn);
    expect(screen.getByText('2 of 3 captured')).toBeVisible();
    fireEvent.click(stepBtn);
    expect(screen.getByText('3 of 3 captured')).toBeVisible();
    expect(screen.getByRole('status')).toHaveTextContent('Solution complete');
    // Stepping through solution should NOT falsely credit as self-solved
    expect(screen.getByText(`0/${bank.count} solved`)).toBeVisible();
  });

  it('copies a direct shareable puzzle URL via Copy link', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    show();
    await advance(0);
    fireEvent.click(screen.getByRole('button', { name: 'Copy link' }));
    await advance(0);
    expect(writeText).toHaveBeenCalledWith(
      expect.stringContaining(`?id=${encodeURIComponent(bank.puzzles[0].id)}`)
    );
    expect(screen.getByRole('button', { name: 'Link copied' })).toBeVisible();
  });
});
