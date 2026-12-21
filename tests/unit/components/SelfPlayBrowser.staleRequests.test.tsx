import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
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
    expect(select).toHaveBeenCalledWith(expect.objectContaining({ id: 'selfplay-second' }));
    expect(close).toHaveBeenCalledTimes(1);
    expect(first.signal?.aborted).toBe(true);
  });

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
});
