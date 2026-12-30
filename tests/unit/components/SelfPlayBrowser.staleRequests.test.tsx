import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { SelfPlayBrowser } from '../../../src/client/components/SelfPlayBrowser';

function game(gameId: string) {
  return {
    gameId,
    boardType: 'square8',
    numPlayers: 2,
    winner: null,
    totalMoves: 0,
    totalTurns: 0,
    createdAt: '2025-12-01T10:56:51Z',
    completedAt: null,
    source: gameId,
    terminationReason: null,
    durationMs: null,
    initialState: {},
    moves: [],
    players: [],
  };
}

function action(moveNumber: number) {
  return {
    moveNumber,
    phase: 'ring_placement',
    moveType: 'place_ring',
    player: 1,
    move: { type: 'place_ring', player: 1, moveNumber, to: { x: 1, y: 2 } },
  };
}

function pending() {
  let finish!: (response: Response) => void;
  // Resolve even after cancellation to exercise clients that ignore the signal.
  const response = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  return {
    response,
    async reply(payload: unknown, status = 200) {
      await act(async () =>
        finish({ ok: status === 200, status, json: async () => payload } as Response)
      );
    },
  };
}

function browser() {
  const requests: Array<ReturnType<typeof pending> & { signal?: AbortSignal | null; url: string }> =
    [];
  global.fetch = jest.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const request = { ...pending(), signal: init?.signal ?? null, url: String(input) };
    requests.push(request);
    return request.response;
  });
  const select = jest.fn();
  const close = jest.fn();
  const dialog = (open: boolean) => (
    <SelfPlayBrowser isOpen={open} onClose={close} onSelectGame={select} />
  );
  const view = render(dialog(true));
  const latest = () => requests[requests.length - 1];
  return {
    select,
    close,
    requests,
    latest,
    toggle: (open: boolean) => view.rerender(dialog(open)),
    unmount: view.unmount,
  };
}

const archives = {
  success: true,
  databases: ['one', 'two'].map((name) => ({ path: name, name, gameCount: 2 })),
};
const games = { success: true, games: [game('first'), game('second')] };
async function withList() {
  const current = browser();
  await current.latest().reply(archives);
  expect(current.latest().url).toContain('/selfplay/games?');
  return current;
}

function choose(index: number) {
  fireEvent.click(screen.getAllByRole('button', { name: /^Load(ing\.\.\.)?$/ })[index]);
}

describe('SelfPlayBrowser request ownership', () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
  });

  it.each(['Retry', 'Dismiss'])(
    'requires a fresh Enter after focus moves to or from %s',
    async (action) => {
      const user = userEvent.setup();
      const { latest, requests } = await withList();
      await latest().reply(games);
      const chosen = screen.getAllByRole('button', { name: 'Load' })[1];
      chosen.focus();
      await user.keyboard('{Enter}');
      const failed = latest();
      await failed.reply({ error: 'Archive busy' }, 503);
      const retry = screen.getByRole('button', { name: 'Retry' });
      expect(retry).toHaveFocus();
      if (action === 'Dismiss') {
        await user.tab();
        expect(screen.getByRole('button', { name: 'Dismiss' })).toHaveFocus();
        await user.keyboard('{Enter}');
      }

      const button = action === 'Retry' ? retry : chosen;
      expect(button).toHaveFocus();
      const count = requests.length;
      // jsdom doesn't dispatch the default button click for an uncancelled keydown.
      if (fireEvent.keyDown(button, { key: 'Enter', repeat: true })) {
        fireEvent.click(button, { detail: 0 });
      }
      expect(requests).toHaveLength(count);
      expect(button).toHaveFocus();
      expect(fireEvent.keyDown(button, { key: ' ', repeat: true })).toBe(true);
      await user.keyboard('{Enter}');
      expect(requests).toHaveLength(count + 1);
      expect(latest().url).toBe(failed.url);
    }
  );

  it('keeps a failed keyboard load inside the dialog and returns from Dismiss to that row', async () => {
    const user = userEvent.setup();
    const { latest } = await withList();
    await latest().reply(games);
    const chosen = screen.getAllByRole('button', { name: 'Load' })[1];
    chosen.focus();
    await user.keyboard('{Enter}');
    expect(chosen).toBeDisabled();
    const waiting = document.activeElement;
    await latest().reply({ error: 'Archive busy' }, 503);
    expect(screen.getByRole('button', { name: 'Retry' })).toHaveFocus();
    expect(waiting).toBe(screen.getByRole('region', { name: 'Recordings' }));
    await user.tab();
    expect(screen.getByRole('button', { name: 'Dismiss' })).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(chosen).toHaveFocus();
  });

  it('leaves focus alone when the player moves on before a detail failure', async () => {
    const { latest } = await withList();
    await latest().reply(games);
    const [first, other] = screen.getAllByRole('button', { name: 'Load' });
    first.focus();
    fireEvent.click(first);
    other.focus();
    await latest().reply({ error: 'Archive busy' }, 503);
    expect(other).toHaveFocus();
  });

  it.each(['Retry', 'Dismiss'])('keeps keyboard focus in the browser after %s', async (label) => {
    const { latest } = await withList();
    await latest().reply(games);
    const selected = screen.getAllByRole('button', { name: 'Load' })[1];
    fireEvent.click(selected);
    await latest().reply({ error: 'Archive busy' }, 503);
    const action = screen.getByRole('button', { name: label });
    action.focus();
    fireEvent.click(action);
    expect(action).not.toBeInTheDocument();
    if (label === 'Dismiss') expect(selected).toHaveFocus();
    else {
      expect(selected).toBeDisabled();
      expect(screen.getByRole('heading', { name: 'Self-Play Game Browser' })).toHaveFocus();
    }
  });

  it.each(['databases', 'games'])(
    'keeps keyboard focus in the browser on a %s retry',
    async (step) => {
      const { latest } = step === 'databases' ? browser() : await withList();
      await latest().reply({ error: 'Archive busy' }, 503);
      const retry = screen.getByRole('button', { name: 'Retry' });
      retry.focus();
      fireEvent.click(retry);
      expect(screen.getByRole('heading', { name: 'Self-Play Game Browser' })).toHaveFocus();
      const filter = screen.getByRole('combobox', { name: 'Board Type' });
      filter.focus();
      await latest().reply(step === 'databases' ? archives : games);
      expect(filter).toHaveFocus();
    }
  );

  it.each(['Retry', 'Dismiss'])('preserves filter focus on pointer %s', async (label) => {
    const { latest } = await withList();
    await latest().reply(games);
    choose(1);
    await latest().reply({ error: 'Archive busy' }, 503);
    const filter = screen.getByRole('combobox', { name: 'Board Type' });
    filter.focus();
    fireEvent.click(screen.getByRole('button', { name: label }));
    expect(filter).toHaveFocus();
  });

  it('keeps focus inside the archive during discovery and returns it on close', async () => {
    const opener = document.createElement('button');
    document.body.append(opener);
    opener.focus();
    try {
      const { latest, toggle } = browser();
      const title = screen.getByRole('heading', { name: 'Self-Play Game Browser' });
      expect(title).toHaveFocus();
      expect(screen.getByRole('combobox', { name: 'Database' })).toBeDisabled();
      await latest().reply(archives);
      expect(title).toHaveFocus();
      const filter = screen.getByRole('combobox', { name: 'Board Type' });
      filter.focus();
      await latest().reply(games);
      expect(filter).toHaveFocus();
      toggle(false);
      expect(opener).toHaveFocus();
    } finally {
      opener.remove();
    }
  });

  it('distinguishes recordings with identical summaries before the player chooses Load', async () => {
    const { latest, select } = await withList();
    const first = { ...game('batch-2026-12-29-game-001'), source: 'selfplay' };
    const second = { ...first, gameId: 'batch-2026-12-29-game-002' };
    await latest().reply({ success: true, games: [first, second] });

    const [one, two] = screen.getAllByRole('button', { name: 'Load' });
    expect(one).toHaveAccessibleDescription('Game ID ' + first.gameId);
    expect(two).toHaveAccessibleDescription('Game ID ' + second.gameId);
    expect(screen.getByText('Game ID ' + second.gameId)).toBeVisible();
    fireEvent.click(two);
    expect(latest().url).toContain('/selfplay/games/' + second.gameId + '?db=one');
    await latest().reply({ success: true, game: second });
    expect(select).toHaveBeenCalledTimes(1);
    expect(select.mock.calls[0][0].selfPlayMeta.gameId).toBe(second.gameId);
  });

  it('names the database selector and all four recording filters', async () => {
    await withList();
    for (const name of ['Database', 'Board Type', 'Players', 'Source', 'Outcome']) {
      expect(screen.getByRole('combobox', { name })).toBeEnabled();
    }
  });

  const finished = '2025-12-01T11:00:00Z';
  const outcomes = [
    { record: game('partial'), label: 'Unfinished' },
    {
      record: { ...game('no-winner'), completedAt: finished },
      label: 'Completed without a winner',
    },
    {
      record: { ...game('limited'), completedAt: finished, terminationReason: 'turn_limit' },
      label: 'Completed without a winner (turn limit)',
    },
  ];

  it('distinguishes unfinished recordings from completed results in the archive', async () => {
    const { latest } = await withList();
    await latest().reply({
      success: true,
      games: [
        ...outcomes.map(({ record }) => record),
        { ...game('won'), completedAt: finished, winner: 2 },
      ],
    });
    for (const { label } of outcomes) {
      expect(screen.getByRole('cell', { name: label })).toBeInTheDocument();
    }
    expect(screen.getByRole('cell', { name: 'P2' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'No recorded winner' })).toHaveValue('false');
  });

  it.each(outcomes)('describes a loaded recording as $label', async ({ record, label }) => {
    const { latest, select } = await withList();
    await latest().reply({ success: true, games: [record] });
    choose(0);
    await latest().reply({ success: true, game: record });
    expect(select).toHaveBeenCalledTimes(1);
    expect(select.mock.calls[0][0].description).toContain(label);
    expect(select.mock.calls[0][0].description).not.toMatch(/draw/i);
    expect(select.mock.calls[0][0].selfPlayMeta).toMatchObject({
      completed: Boolean(record.completedAt),
      winner: null,
    });
  });

  it.each([
    { completed: false, completedAt: finished, label: 'Unfinished' },
    { completed: true, completedAt: null, label: 'Completed without a winner' },
  ])(
    'honors explicit completion over timestamps for $label',
    async ({ completed, completedAt, label }) => {
      const { latest, select } = await withList();
      const record = { ...game('status'), completed, completedAt };
      await latest().reply({ success: true, games: [record] });
      expect(screen.getByRole('cell', { name: label })).toBeInTheDocument();
      choose(0);
      await latest().reply({ success: true, game: record });
      expect(select.mock.calls[0][0].description).toContain(label);
      expect(select.mock.calls[0][0].selfPlayMeta.completed).toBe(completed);
    }
  );

  it.each([
    { completed: false, completedAt: finished, label: 'Unfinished', metadataCompleted: false },
    { completed: null, completedAt: null, label: 'Completion unknown', metadataCompleted: true },
    {
      completed: undefined,
      completedAt: null,
      label: 'Completion unknown',
      metadataCompleted: false,
    },
  ])(
    'qualifies a recorded winner when completion is $completed',
    async ({ completed, completedAt, label, metadataCompleted }) => {
      const { latest, select } = await withList();
      const record = { ...game('flagged'), winner: 2, completed, completedAt };
      await latest().reply({ success: true, games: [record] });
      const result = `${label} (P2 listed as winner)`;
      expect(screen.queryByRole('cell', { name: 'P2' })).toBeNull();
      expect(screen.getByRole('cell', { name: result })).toBeVisible();
      choose(0);
      await latest().reply({ success: true, game: record });
      const scenario = select.mock.calls[0][0];
      expect(scenario.description).toContain(result);
      expect(scenario.description).not.toContain('Winner: P2');
      // The replay checker must still compare the final position with this seat.
      expect(scenario.selfPlayMeta).toMatchObject({ completed: metadataCompleted, winner: 2 });
    }
  );

  it('keeps a newly recorded winner provisional in an unfinished replay', async () => {
    const { latest, select } = await withList();
    const gameInProgress = { ...game('in-progress'), completed: false };
    await latest().reply({ success: true, games: [gameInProgress] });
    choose(0);
    await latest().reply({
      success: true,
      game: { ...gameInProgress, totalMoves: 1, moves: [action(1)], winner: 1 },
    });
    const scenario = select.mock.calls[0][0];
    expect(scenario.description).toContain('Unfinished (P1 listed as winner)');
    expect(scenario.description).toContain('1 move,');
    expect(scenario.selfPlayMeta).toMatchObject({ completed: false, winner: 1, totalMoves: 1 });
  });

  it('reports the recorded winner once the details confirm the finish', async () => {
    const { latest, select } = await withList();
    const record = { ...game('finishing'), winner: 1, completed: false };
    await latest().reply({ success: true, games: [record] });
    choose(0);
    await latest().reply({ success: true, game: { ...record, completed: true } });
    expect(select.mock.calls[0][0].description).toContain('Winner: P1');
    expect(select.mock.calls[0][0].selfPlayMeta).toMatchObject({ completed: true, winner: 1 });
  });

  it('does not invent an outcome when the archive has no completion fields', async () => {
    const { latest, select } = await withList();
    const record = { ...game('legacy'), completed: null };
    await latest().reply({ success: true, games: [record] });
    expect(screen.getByRole('cell', { name: 'Completion unknown' })).toBeInTheDocument();
    choose(0);
    await latest().reply({ success: true, game: record });
    expect(select.mock.calls[0][0].description).toContain('Completion unknown');
    // Missing status must not bypass the strict final-state check.
    expect(select.mock.calls[0][0].selfPlayMeta.completed).toBe(true);
  });

  it('ignores a closed session when the browser reopens', async () => {
    const { latest, toggle } = browser();
    const first = latest();
    toggle(false);
    toggle(true);
    const second = latest();
    await first.reply({ error: 'expired' }, 503);
    expect(screen.queryByText('expired')).not.toBeInTheDocument();
    expect(first.signal?.aborted).toBe(true);
    expect(second.signal?.aborted).toBe(false);
    await second.reply(archives);
    await latest().reply(games);
    expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
  });

  it('keeps the current archive rows when the previous list arrives last', async () => {
    const { latest, requests } = await withList();
    const earlier = latest();
    fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'two' } });
    expect(latest().url).toContain('db=two');
    await latest().reply({ success: true, games: [game('current')] });
    await earlier.reply(games);
    expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(1);
    expect(earlier.signal?.aborted).toBe(true);
    expect(requests.filter((r) => r.url.endsWith('/databases'))).toHaveLength(1);
  });

  it('does not stop loading a new filter or show a superseded error', async () => {
    const { latest } = await withList();
    const earlier = latest();
    fireEvent.change(screen.getAllByRole('combobox')[2], { target: { value: '3' } });
    await earlier.reply({ error: 'old filter' }, 400);
    expect(screen.getByText('Loading games...')).toBeInTheDocument();
    expect(screen.queryByText('old filter')).not.toBeInTheDocument();
    await latest().reply({ error: 'current filter' }, 400);
    expect(screen.getByText('current filter')).toBeInTheDocument();
  });

  it('opens only the most recently selected recording', async () => {
    const { latest, select, close } = await withList();
    await latest().reply(games);
    choose(0);
    const first = latest();
    choose(1);
    await latest().reply({ success: true, game: game('second') });
    await first.reply({ success: true, game: game('first') });
    expect(select).toHaveBeenCalledTimes(1);
    expect(select).toHaveBeenCalledWith(
      expect.objectContaining({ id: 'selfplay-second' }),
      expect.any(AbortSignal)
    );
    expect(close).toHaveBeenCalledTimes(1);
    expect(first.signal?.aborted).toBe(true);
  });

  it.each([true, false])(
    'discards an old playback check after the database changes (accepted: %s)',
    async (accepted) => {
      const { latest, select, close } = await withList();
      await latest().reply(games);
      let finish!: () => void;
      select.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve(accepted ? undefined : { error: 'Old playback error' });
        })
      );
      choose(0);
      await latest().reply({ success: true, game: game('first') });
      expect(close).not.toHaveBeenCalled();
      expect(screen.getByRole('button', { name: 'Loading...' })).toBeDisabled();
      const signal: AbortSignal = select.mock.calls[0][1];
      expect(signal.aborted).toBe(false);
      fireEvent.change(screen.getByRole('combobox', { name: 'Database' }), {
        target: { value: 'two' },
      });
      expect(signal.aborted).toBe(true);
      await latest().reply(games);
      await act(async () => finish());
      expect(close).not.toHaveBeenCalled();
      expect(screen.queryByText('Old playback error')).not.toBeInTheDocument();
      choose(1);
      expect(latest().url).toContain('second?db=two');
      await latest().reply({ success: true, game: game('second') });
      expect(close).toHaveBeenCalledTimes(1);
    }
  );

  it('keeps the new recording busy when a previous load fails', async () => {
    const { latest } = await withList();
    await latest().reply(games);
    choose(0);
    const first = latest();
    choose(1);
    await first.reply({ error: 'expired' }, 503);
    expect(screen.getByRole('button', { name: 'Loading...' })).toBeDisabled();
    expect(screen.queryByText('expired')).not.toBeInTheDocument();
    await latest().reply({ error: 'unavailable' }, 404);
    expect(screen.getByText('unavailable')).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
  });

  it.each(['close', 'unmount', 'filter', 'archive'])(
    'retires a pending recording on %s',
    async (action) => {
      const { latest, toggle, unmount, select, close } = await withList();
      await latest().reply(games);
      choose(0);
      const first = latest();
      if (action === 'close') toggle(false);
      else if (action === 'unmount') unmount();
      else if (action === 'filter')
        fireEvent.change(screen.getAllByRole('combobox')[2], { target: { value: '3' } });
      else fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'two' } });
      await first.reply({ success: true, game: game('first') });
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
      expect(first.signal?.aborted).toBe(true);
    }
  );

  describe('archive pagination', () => {
    const page = Array.from({ length: 101 }, (_, index) => ({
      ...game('game-' + index),
      source: 'selfplay',
      totalMoves: index + 1,
    }));
    const query = (req: { url: string }) =>
      new URL(req.url, 'https://example.invalid').searchParams;
    const next = () => fireEvent.click(screen.getByText('Next'));
    const filter = (i: number, value: string) =>
      fireEvent.change(screen.getAllByRole('combobox')[i], { target: { value } });

    it.each(['Next', 'Previous'])(
      'keeps keyboard navigation at the new results after %s',
      async (label) => {
        const user = userEvent.setup();
        const { latest } = await withList();
        await latest().reply({ success: true, games: page });
        if (label === 'Previous') {
          next();
          await latest().reply({ success: true, games: [page[100]] });
        }
        screen.getByRole('button', { name: label }).focus();
        await user.keyboard('{Enter}');
        expect(screen.getByText('Loading games...')).toBeInTheDocument();
        const results = document.activeElement;
        // An archive can shrink while browsing, removing Previous altogether.
        await latest().reply({ success: true, games: [page[label === 'Next' ? 100 : 0]] });
        expect(results).toHaveFocus();
        expect(screen.getByRole('dialog').contains(results)).toBe(true);
        expect(results).not.toBeDisabled();
        await user.tab();
        expect(screen.getByRole('button', { name: 'Load' })).toHaveFocus();
      }
    );

    it('lets the keyboard go back from an empty results page', async () => {
      const user = userEvent.setup();
      const { latest } = await withList();
      await latest().reply({ success: true, games: page });
      screen.getByText('Next').focus();
      await user.keyboard('{Enter}');
      await latest().reply({ success: true, games: [] });
      expect(screen.getByText('No more games on this page.')).toBeInTheDocument();
      await user.tab({ shift: true });
      expect(screen.getByRole('button', { name: 'Previous' })).toHaveFocus();
    });

    it('does not pull focus back from a filter when the new results arrive', async () => {
      const { latest } = await withList();
      await latest().reply({ success: true, games: page });
      screen.getByText('Next').focus();
      next();
      const source = screen.getByRole('combobox', { name: 'Source' });
      source.focus();
      await latest().reply({ success: true, games: [page[100]] });
      expect(source).toHaveFocus();
    });

    it('leaves focus on a filter during pointer paging and after a failed request', async () => {
      const { latest } = await withList();
      await latest().reply({ success: true, games: page });
      const source = screen.getByRole('combobox', { name: 'Source' });
      source.focus();
      next();
      expect(source).toHaveFocus();
      await latest().reply({ error: 'Archive busy' }, 503);
      expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled();
      expect(source).toHaveFocus();
    });

    it('filters a literal all source and retires the previous recording request', async () => {
      const user = userEvent.setup();
      const { latest, select } = await withList();
      const tagged = { ...game('tagged'), source: 'all' };
      await latest().reply({ success: true, games: [game('other'), tagged] });
      choose(0);
      const detail = latest();
      const source = screen.getByRole('combobox', { name: 'Source' });
      await user.selectOptions(source, screen.getByRole('option', { name: 'all' }));
      expect(query(latest()).get('source')).toBe('all');
      expect(detail.signal?.aborted).toBe(true);
      await detail.reply({ success: true, game: game('other') });
      expect(select).not.toHaveBeenCalled();
      await latest().reply({ success: true, games: [tagged] });
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(1);
    });

    it('clears a literal all source even when the next database has no matches', async () => {
      const user = userEvent.setup();
      const { latest } = await withList();
      await latest().reply({ success: true, games: [game('all')] });
      const source = screen.getByRole('combobox', { name: 'Source' });
      await user.selectOptions(source, 'all');
      await user.selectOptions(screen.getByRole('combobox', { name: 'Database' }), 'two');
      expect(query(latest()).get('source')).toBe('all');
      await latest().reply({ success: true, games: [] });
      expect(source).toHaveDisplayValue('all');
      await user.selectOptions(source, 'All sources');
      expect(query(latest()).has('source')).toBe(false);
      expect(query(latest()).get('db')).toBe('two');
      await latest().reply(games);
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
    });

    it('pages past the first 100 rows with all filters and loads a later recording', async () => {
      const { latest, select } = await withList();
      await latest().reply({ success: true, games: [page[0]] });
      filter(3, 'selfplay');
      filter(1, 'square8');
      filter(2, '2');
      filter(4, 'false');
      await latest().reply({ success: true, games: page });
      expect(screen.getByText('Previous')).toBeDisabled();
      expect(screen.getByText('Showing 1–100')).toBeInTheDocument();
      expect(screen.queryByText('101')).not.toBeInTheDocument();
      next();
      expect(Object.fromEntries(query(latest()))).toEqual({
        db: 'one',
        limit: '101',
        offset: '100',
        boardType: 'square8',
        numPlayers: '2',
        source: 'selfplay',
        hasWinner: 'false',
      });
      await latest().reply({ success: true, games: [page[100]] });
      expect(screen.getByText('Showing game 101')).toBeInTheDocument();
      expect(screen.getByText('Next')).toBeDisabled();
      choose(0);
      expect(latest().url).toContain('/selfplay/games/game-100?db=one');
      await latest().reply({
        success: true,
        game: {
          ...page[100],
          moves: Array.from({ length: page[100].totalMoves }, (_, index) => action(index + 1)),
        },
      });
      expect(select).toHaveBeenCalledWith(
        expect.objectContaining({ id: 'selfplay-game-100' }),
        expect.any(AbortSignal)
      );
    });

    it('retries the failed page and returns from an empty page after archive changes', async () => {
      const { latest } = await withList();
      await latest().reply({ success: true, games: page });
      screen.getByText('Next').focus();
      next();
      const failed = latest();
      await failed.reply({ error: 'temporarily unavailable' }, 503);
      expect(screen.getByText('Retry')).toHaveFocus();
      fireEvent.click(screen.getByText('Retry'));
      expect(latest().url).toBe(failed.url);
      expect(query(latest()).get('offset')).toBe('100');
      await latest().reply({ success: true, games: [] });
      expect(screen.getByText('Next')).toBeDisabled();
      fireEvent.click(screen.getByText('Previous'));
      expect(query(latest()).get('offset')).toBe('0');
      await latest().reply({ success: true, games: page.slice(0, 100) });
      expect(screen.getByText('Next')).toBeDisabled();
      expect(screen.getByText('Previous')).toBeDisabled();
    });

    it.each([
      [0, 'two'],
      [1, 'hex8'],
      [2, '3'],
      [3, 'selfplay'],
      [4, 'true'],
    ] as const)(
      'resets to the first page on change to selector %i and ignores the abandoned page',
      async (index, value) => {
        const { latest } = await withList();
        await latest().reply({ success: true, games: page });
        next();
        const old = latest();
        // Only current-page sources are offered. Supply the new page before choosing one.
        if (index === 3) await old.reply({ success: true, games: [page[100]] });
        filter(index, value);
        expect(query(latest()).get('offset')).toBe('0');
        await latest().reply(games);
        if (index !== 3) await old.reply({ success: true, games: [page[100]] });
        expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
        expect(screen.queryByText('101')).not.toBeInTheDocument();
      }
    );

    it('retires a pending recording on page change and resets on reopen', async () => {
      const { latest, select, toggle } = await withList();
      await latest().reply({ success: true, games: page });
      fireEvent.click(screen.getAllByText('Load')[0]);
      const detail = latest();
      next();
      await detail.reply({ success: true, game: page[0] });
      expect(select).not.toHaveBeenCalled();
      toggle(false);
      toggle(true);
      await latest().reply(archives);
      expect(query(latest()).get('offset')).toBe('0');
    });
  });

  describe('unreadable archive lists', () => {
    it.each([
      ['missing list', { success: true }],
      ['invalid path', { success: true, databases: [{ ...archives.databases[0], path: '' }] }],
      ['error object', { success: false, error: { message: 'unavailable' } }],
      ['false success', { ...archives, success: 'false' }],
    ])('retries discovery without picking a database after %s', async (_, payload) => {
      const { latest, requests } = browser();
      await latest().reply(payload);
      expect(requests).toHaveLength(1);
      expect(screen.queryByText('No databases found')).toBeNull();
      expect(screen.getByText('Failed to load databases')).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(latest().url).toBe(requests[0].url);
      await latest().reply(archives);
      await latest().reply(games);
      expect(screen.getByRole('cell', { name: 'first' })).toBeVisible();
    });

    it.each([
      ['non-list games', { success: true, games: {} }],
      ['missing ID', { success: true, games: [game(' ')] }],
      ['invalid result', { success: true, games: [{ ...game('bad'), winner: 3 }] }],
      ['structured failure', { success: false, error: { message: 'unavailable' } }],
    ])(
      'keeps the query and retries instead of showing an empty archive for %s',
      async (_, body) => {
        const { latest, select } = await withList();
        const page = latest().url;
        await latest().reply(body);
        expect(screen.getByText('Failed to load games')).toBeVisible();
        expect(screen.queryByText(/No games match/)).toBeNull();
        expect(screen.queryByRole('button', { name: 'Load' })).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        expect(latest().url).toBe(page);
        await latest().reply({ success: true, games: [] });
        expect(screen.getByText(/No games match/)).toBeVisible();
        expect(select).not.toHaveBeenCalled();
      }
    );

    it('can skip a full page of unreadable rows without consuming the next game', async () => {
      const { latest } = await withList();
      const next = game('next-game');
      await latest().reply({ success: true, games: [...Array(100).fill(null), next] });
      expect(screen.getByText(/some games could not be displayed/i)).toBeVisible();
      expect(screen.queryByRole('button', { name: 'Load' })).toBeNull();
      expect(screen.queryByText(/No games match/)).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Next' }));
      expect(latest().url).toContain('offset=100');
      await latest().reply({ success: true, games: [next] });
      expect(screen.getByRole('cell', { name: 'next-game' })).toBeVisible();
    });

    it('keeps readable archives and recordings without shifting the next page into this one', async () => {
      const { latest, select, close } = browser();
      await latest().reply({ success: true, databases: [null, archives.databases[1]] });
      expect(screen.getByText(/some databases could not be displayed/i)).toBeVisible();
      expect(latest().url).toContain('db=two');
      const rows = Array.from({ length: 101 }, (_, index) => game('row-' + index));
      await latest().reply({
        success: true,
        games: [null, { ...rows[1], source: {} }, ...rows.slice(2)],
      });
      expect(screen.getByText(/some games could not be displayed/i)).toBeVisible();
      expect(screen.getByText('row-2', { selector: 'td' })).toBeVisible();
      expect(screen.queryByText('row-100')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Next' }));
      expect(latest().url).toContain('offset=100');
      await latest().reply({ success: true, games: [rows[100]] });
      expect(screen.queryByText(/some games could not be displayed/i)).toBeNull();
      choose(0);
      expect(latest().url).toContain('/selfplay/games/row-100?db=two');
      await latest().reply({ success: true, game: rows[100] });
      expect(select).toHaveBeenCalledTimes(1);
      expect(close).toHaveBeenCalledTimes(1);
    });
  });

  describe('recording integrity', () => {
    it.each([
      ['a reused game ID', { createdAt: '2025-12-02T10:56:51Z' }],
      ['a different source after a source filter', { source: 'other' }],
    ])('refreshes the original selection on a detail retry with %s', async (_, change) => {
      const { latest, select, close } = await withList();
      const selected = { ...game('shared'), source: 'league', completed: false };
      const page = { success: true, games: [selected] };
      await latest().reply(page);
      fireEvent.change(screen.getByRole('combobox', { name: 'Source' }), {
        target: { value: 'league' },
      });
      const list = latest().url;
      expect(list).toContain('source=league');
      await latest().reply(page);
      choose(0);
      await latest().reply({ error: 'Archive busy' }, 503);
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      await latest().reply({ success: true, game: { ...selected, ...change } });
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
      expect(screen.getByText(/recording has changed/i)).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(latest().url).toBe(list);
      await latest().reply(page);
      choose(0);
      await latest().reply({ success: true, game: selected });
      expect(select).toHaveBeenCalledTimes(1);
      expect(close).toHaveBeenCalledTimes(1);
    });

    it('allows a source update at the same creation time without a source filter', async () => {
      const { latest, select } = await withList();
      const selected = { ...game('shared'), completed: false };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      await latest().reply({
        success: true,
        game: { ...selected, completed: true, source: 'final' },
      });
      expect(select).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['shorter history', { totalMoves: 0, moves: [] }],
      ['longer history', { totalMoves: 2, moves: [action(1), action(2)] }],
      ['reused ID', { createdAt: '2025-12-02T10:56:51Z' }],
      ['different winner', { winner: 2 }],
      ['winner erased', { winner: null }],
      ['completion revoked', { completed: false }],
    ])('checks a finished recording for conflicts (%s)', async (_, change) => {
      const { latest, select, close } = await withList();
      const selected = { ...game('done'), totalMoves: 1, winner: 1, completed: true };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      await latest().reply({
        success: true,
        game: { ...selected, moves: [action(1)], ...change },
      });
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
      expect(screen.getByText(/recording has changed/i)).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(latest().url).toContain('/selfplay/games?');
      await latest().reply({ success: true, games: [game('updated')] });
      expect(screen.getByRole('cell', { name: 'updated' })).toBeVisible();
      expect(screen.queryByText(/recording has changed/i)).toBeNull();
    });

    it('does not assign a new winner to a completed winnerless selection', async () => {
      const { latest, select, close } = await withList();
      const selected = { ...game('done'), completedAt: finished };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      await latest().reply({ success: true, game: { ...selected, winner: 1 } });
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
      expect(screen.getByText(/recording has changed/i)).toBeVisible();
    });

    it.each([
      ['an unfinished recording that lost actions', false, 2],
      ['an unknown result that now skips the terminal check', null, 1],
    ] as const)('refreshes the list for %s', async (_, completed, totalMoves) => {
      const { latest, select, close } = await withList();
      const selected = { ...game('older'), totalMoves, completed };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      await latest().reply({
        success: true,
        game: { ...selected, completed: false, totalMoves: 1, moves: [action(1)] },
      });
      expect(screen.getByText(/recording has changed/i)).toBeVisible();
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
    });

    it('allows an unfinished game to advance and finish between requests', async () => {
      const { latest, select, close } = await withList();
      const selected = { ...game('active'), completed: false, completedAt: finished };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      await latest().reply({
        success: true,
        game: { ...selected, totalMoves: 1, moves: [action(1)], completed: true, winner: 2 },
      });
      expect(select.mock.calls[0][0].selfPlayMeta).toMatchObject({
        completed: true,
        winner: 2,
        totalMoves: 1,
      });
      expect(close).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['absent actions', undefined],
      ['null actions', null],
      ['non-list actions', {}],
      ['missing action', []],
      ['extra action', [action(1), action(2)]],
      ['empty row', [{}]],
      ['blank action type', [{ ...action(1), move: { type: ' ' } }]],
    ])('keeps the picker open for %s and retries the recording', async (_, moves) => {
      const { latest, select, close } = await withList();
      const selected = { ...game('first'), totalMoves: 1, completedAt: finished, winner: 1 };
      await latest().reply({ success: true, games: [selected] });
      choose(0);
      const detail = latest();
      await detail.reply({ success: true, game: { ...selected, moves } });
      expect(select).not.toHaveBeenCalled();
      expect(close).not.toHaveBeenCalled();
      expect(screen.getByText(/missing or extra actions/i)).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(latest().url).toBe(detail.url);
      await latest().reply({ success: true, game: { ...selected, moves: [action(1)] } });
      expect(select).toHaveBeenCalledTimes(1);
      expect(close).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['missing state', { initialState: null }, /starting position/i],
      ['text state', { initialState: 'invalid' }, /starting position/i],
      ['array state', { initialState: [] }, /starting position/i],
      ['different game', { gameId: 'second' }, /selected game/i],
      ['different board', { boardType: 'hex8' }, /selected game/i],
      ['different seats', { numPlayers: 3 }, /selected game/i],
      ['unknown winning seat', { winner: 3 }, /recording details/i],
      ['invalid status', { completed: 'false' }, /recording details/i],
      ['object tag', { source: {} }, /recording details/i],
    ] as const)(
      'keeps the browser open on %s and lets the player retry',
      async (_, fields, message) => {
        const { latest, select, close } = await withList();
        await latest().reply(games);
        choose(0);
        const requested = latest();
        await requested.reply({ success: true, game: { ...game('first'), ...fields } });
        expect(select).not.toHaveBeenCalled();
        expect(close).not.toHaveBeenCalled();
        expect(screen.getByText(message)).toBeInTheDocument();
        expect(screen.getAllByRole('button', { name: 'Load' })[0]).toBeEnabled();
        fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
        expect(latest().url).toBe(requested.url);
        await latest().reply({ success: true, game: game('first') });
        expect(select).toHaveBeenCalledTimes(1);
        expect(close).toHaveBeenCalledTimes(1);
      }
    );

    it('preserves the mid-game position and its recorded suffix without duplicating prior actions', async () => {
      const { latest, select, close } = await withList();
      const summary = { ...game('first'), totalMoves: 1 };
      const before = {
        boardType: 'square8',
        currentPlayer: 2,
        moveHistory: [{ moveNumber: 17 }],
        history: [{ player: 1 }],
      };
      const move = {
        moveNumber: 1,
        player: 2,
        type: 'place_ring',
        to: { x: 2, y: 4 },
        timestamp: summary.createdAt,
      };
      await latest().reply({ success: true, games: [summary] });
      choose(0);
      await latest().reply({
        success: true,
        game: {
          ...summary,
          initialState: before,
          moves: [{ moveNumber: 1, player: 2, phase: 'ring_placement', moveType: move.type, move }],
        },
      });
      expect(select).toHaveBeenCalledTimes(1);
      expect(select.mock.calls[0][0]).toMatchObject({
        state: { ...before, moveHistory: [], history: [] },
        selfPlayMeta: {
          gameId: 'first',
          moves: [{ ...move, timestamp: new Date(move.timestamp) }],
        },
      });
      expect(before.moveHistory).toHaveLength(1);
      expect(before.history).toHaveLength(1);
      expect(close).toHaveBeenCalledTimes(1);
    });
  });

  describe('board filter', () => {
    it('offers every supported board and never the ambiguous hex value', async () => {
      await withList();
      const filter = screen.getAllByRole('combobox')[1] as HTMLSelectElement;
      expect(Array.from(filter.options, (option) => option.value)).toEqual([
        'all',
        'square8',
        'square19',
        'hex8',
        'hexagonal',
      ]);
    });

    it.each(['hex8', 'hexagonal', 'square8', 'square19'])(
      'requests exactly %s and removes the filter on All',
      async (board) => {
        const { latest, requests } = await withList();
        const filter = screen.getAllByRole('combobox')[1];
        const query = () => new URL(latest().url, 'https://example.invalid').searchParams;
        fireEvent.change(filter, { target: { value: board } });
        expect(query().get('boardType')).toBe(board);
        expect(query().get('db')).toBe('one');
        await latest().reply({ success: true, games: [{ ...game('sample'), boardType: board }] });
        expect(screen.getByRole('cell', { name: board })).toBeInTheDocument();
        fireEvent.change(filter, { target: { value: 'all' } });
        expect(query().has('boardType')).toBe(false);
        expect(requests.some((r) => /[?&]boardType=hex(&|$)/.test(r.url))).toBe(false);
      }
    );
  });

  describe('archive deadline', () => {
    beforeEach(() => {
      jest.useFakeTimers();
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    async function advance(ms = 30_000) {
      await act(async () => {
        jest.advanceTimersByTime(ms);
      });
    }

    function retry() {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    }

    it('expires stalled discovery once and retries manually', async () => {
      const { requests, latest } = browser();
      const first = latest();
      await advance(29_999);
      expect(screen.getByText('Loading games...')).toBeInTheDocument();
      await advance(1);
      expect(screen.queryByText('Loading games...')).not.toBeInTheDocument();
      expect(screen.getByText(/timed out/i)).toBeInTheDocument();
      expect(first.signal?.aborted).toBe(true);
      expect(requests).toHaveLength(1);
      retry();
      expect(latest().url).toBe(first.url);
      await latest().reply(archives);
      await latest().reply(games);
      await first.reply({ error: 'expired' }, 503);
      expect(screen.queryByText('expired')).not.toBeInTheDocument();
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
    });

    it('bounds the full body read and retries only the filtered list', async () => {
      const { latest, requests } = await withList();
      fireEvent.change(screen.getAllByRole('combobox')[2], { target: { value: '3' } });
      const stalled = latest();
      await advance(20_000);
      let finish!: (value: unknown) => void;
      const body = new Promise((resolve) => {
        finish = resolve;
      });
      await stalled.reply(body);
      await advance(10_000);
      expect(screen.getByText(/timed out/i)).toBeInTheDocument();
      expect(stalled.signal?.aborted).toBe(true);
      const count = requests.length;
      retry();
      expect(requests).toHaveLength(count + 1);
      expect(latest().url).toBe(stalled.url);
      expect(latest().url).toContain('numPlayers=3');
      await latest().reply(games);
      await act(async () => finish({ success: true, games: [] }));
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
    });

    it('reenables Load and retries only the selected recording', async () => {
      const { latest, select, close } = await withList();
      await latest().reply(games);
      choose(1);
      const old = latest();
      await advance();
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
      expect(screen.getByText(/timed out/i)).toBeInTheDocument();
      expect(old.signal?.aborted).toBe(true);
      retry();
      expect(latest().url).toBe(old.url);
      await old.reply({ success: true, game: game('second') });
      expect(select).not.toHaveBeenCalled();
      expect(screen.getByRole('button', { name: 'Loading...' })).toBeDisabled();
      await latest().reply({ success: true, game: game('second') });
      expect(select).toHaveBeenCalledTimes(1);
      expect(close).toHaveBeenCalledTimes(1);
    });

    it('offers retry after a list error and clears it on success', async () => {
      const { latest } = await withList();
      await latest().reply({ error: 'archive busy' }, 503);
      expect(screen.getByText('archive busy')).toBeInTheDocument();
      retry();
      await latest().reply(games);
      expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
      expect(screen.getAllByRole('button', { name: 'Load' })).toHaveLength(2);
    });

    it('clears the deadline on replacement, close, success and unmount', async () => {
      const { latest, select, toggle, unmount } = await withList();
      await latest().reply(games);
      await advance(100);
      const timers = jest.getTimerCount();
      choose(0);
      choose(1);
      expect(jest.getTimerCount()).toBe(timers + 1);
      toggle(false);
      expect(jest.getTimerCount()).toBeLessThanOrEqual(timers);
      await advance();
      toggle(true);
      await latest().reply(archives);
      await latest().reply(games);
      await advance();
      expect(screen.queryByText(/timed out/i)).not.toBeInTheDocument();
      expect(select).not.toHaveBeenCalled();
      choose(1);
      unmount();
      expect(jest.getTimerCount()).toBeLessThanOrEqual(timers);
    });
  });
});
