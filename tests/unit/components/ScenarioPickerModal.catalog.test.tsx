import '@testing-library/jest-dom';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { ScenarioPickerModal } from '../../../src/client/components/ScenarioPickerModal';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

const savedFetch = global.fetch;

afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
});

function response(bundle: unknown, ok = true) {
  return { ok, status: ok ? 200 : 503, json: async () => bundle } as Response;
}

async function open(failure?: 'learning' | 'tests' | 'partial') {
  jest.spyOn(console, 'warn').mockImplementation(() => {});
  const fetchCatalog = jest.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith('/curated.json')) return response({ scenarios: [] }, failure !== 'learning');
    if (failure === 'partial') {
      if (url.endsWith('/placement.vectors.json')) return response({}, false);
      if (url.endsWith('/movement.vectors.json'))
        return response({
          vectors: [
            {
              id: 'safe_move',
              category: 'movement',
              description: 'Save a stack',
              input: { state: serializeGameState(createTestGameState({ currentPlayer: 1 })) },
            },
          ],
        });
    }
    return response({ vectors: [] }, failure !== 'tests');
  });
  global.fetch = fetchCatalog;
  await act(async () => {
    render(
      <ScenarioPickerModal
        isOpen
        developerToolsEnabled
        onClose={jest.fn()}
        onSelectScenario={jest.fn()}
      />
    );
  });
  if (failure === 'tests' || failure === 'partial')
    fireEvent.click(screen.getByRole('button', { name: /Test Scenarios/ }));
  expect(screen.queryByText('Loading scenarios...')).toBeNull();
  return fetchCatalog;
}

it('recognizes an available but empty learning list', async () => {
  await open();
  expect(screen.getByText('No curated scenarios available yet.')).toBeVisible();
  expect(screen.queryByRole('alert')).toBeNull();
});

it.each(['learning', 'tests'] as const)(
  'reports an unavailable %s catalog on HTTP 503',
  async (catalog) => {
    await open(catalog);
    expect(screen.queryByText(/no curated scenarios|no scenarios match/i)).toBeNull();
    expect(screen.getByRole('alert')).toHaveTextContent('Could not load');
    expect(screen.getByRole('button', { name: /retry/i })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: /My Scenarios/ }));
    expect(screen.queryByRole('alert')).toBeNull();
  }
);

it('keeps loadable test positions when another bundle fails and hides the incomplete total', async () => {
  await open('partial');
  expect(screen.getByRole('alert')).toHaveTextContent('Some scenarios');
  expect(screen.getByRole('button', { name: 'Test Scenarios' })).toBeVisible();
  expect(screen.getByText('Safe move')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: /Learning/ }));
  expect(screen.queryByRole('alert')).toBeNull();
  expect(screen.getByText('No curated scenarios available yet.')).toBeVisible();
});

it('keeps already downloaded test cards if a retry goes offline', async () => {
  const fetchCatalog = await open('partial');
  fetchCatalog.mockClear().mockResolvedValue(response({}, false));
  fireEvent.click(screen.getByRole('button', { name: /retry/i }));
  expect(screen.getByText('Safe move')).toBeVisible();
  expect(await screen.findByRole('button', { name: 'Retry download' })).toBeEnabled();
  expect(screen.getByText('Safe move')).toBeVisible();
  expect(fetchCatalog).toHaveBeenCalled();
  expect(fetchCatalog.mock.calls.every(([url]) => String(url).includes('/vectors/'))).toBe(true);
});

it('retries only the affected list without discarding a file preview or its search', async () => {
  const fetchCatalog = await open('learning');
  fireEvent.click(screen.getByRole('button', { name: /My Scenarios/ }));
  const preview = {
    id: 'corner',
    name: 'Corner trap',
    boardType: 'square8',
    state: serializeGameState(createTestGameState({ currentPlayer: 1 })),
  };
  const file = { text: async () => JSON.stringify(preview) };
  const input = document.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) throw new Error('Missing scenario file input');
  fireEvent.change(input, { target: { files: [file] } });
  expect(await screen.findByText(preview.name)).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: /Learning/ }));
  const search = screen.getByRole('textbox', { name: /Search scenarios/ });
  fireEvent.change(search, { target: { value: 'Corner' } });
  fetchCatalog.mockClear().mockResolvedValue(response({ scenarios: [] }));
  const retry = screen.getByRole('button', { name: /retry/i });
  retry.focus();
  fireEvent.click(retry);
  expect(search).toHaveFocus();
  expect(await screen.findByText('No curated scenarios available yet.')).toBeVisible();
  expect(screen.queryByRole('alert')).toBeNull();
  expect(fetchCatalog.mock.calls.map(([url]) => url)).toEqual(['/scenarios/curated.json']);
  expect(search).toHaveValue('Corner');
  fireEvent.click(screen.getByRole('button', { name: /My Scenarios/ }));
  expect(screen.getByText(preview.name)).toBeVisible();
});

function bundle(id: string, description: string) {
  return response({
    vectors: [
      {
        id,
        description,
        category: 'placement',
        input: { state: serializeGameState(createTestGameState({ currentPlayer: 1 })) },
      },
    ],
  });
}

async function retry() {
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Retry download' }));
  });
}

it.each(['offline', 'bad list', 'no readable rows'])(
  'keeps each file in order when a retry recovers placement but loses movement (%s)',
  async (failure) => {
    const fetchCatalog = await open('partial');
    fetchCatalog.mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/placement.vectors.json')) return bundle('strong_start', 'Start a stack');
      if (url.endsWith('/movement.vectors.json')) {
        if (failure === 'offline') return response({}, false);
        return response({ vectors: failure === 'bad list' ? null : [null] });
      }
      return response({ vectors: [] });
    });
    await retry();
    expect(screen.getByRole('alert')).toHaveTextContent('Some scenarios');
    expect(
      screen.getAllByRole('heading', { level: 3 }).map((heading) => heading.textContent)
    ).toEqual(['Strong start', 'Safe move']);

    // A subsequent failed download must retain both good files without duplication.
    fetchCatalog.mockResolvedValue(response({}, false));
    await retry();
    expect(screen.getAllByRole('heading', { level: 3 })).toHaveLength(2);
  }
);

it('does not merge files by card ID and replaces a revised file without retaining stale cards', async () => {
  const fetchCatalog = await open('partial');
  fetchCatalog.mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith('/placement.vectors.json')) return bundle('safe_move', 'A placement');
    if (url.endsWith('/movement.vectors.json')) return response({}, false);
    return response({ vectors: [] });
  });
  await retry();
  expect(screen.getAllByText('Safe move')).toHaveLength(2);
  expect(screen.getByText('A placement')).toBeVisible();
  expect(screen.getByText('Save a stack')).toBeVisible();

  fetchCatalog.mockImplementation(async (input) =>
    String(input).endsWith('/movement.vectors.json')
      ? bundle('revised_move', 'New movement')
      : response({}, false)
  );
  await retry();
  expect(screen.getByText('A placement')).toBeVisible();
  expect(screen.getByText('New movement')).toBeVisible();
  expect(screen.queryByText('Save a stack')).toBeNull();

  fetchCatalog.mockResolvedValue(response({ vectors: [] }));
  await retry();
  expect(screen.queryByRole('alert')).toBeNull();
  expect(screen.queryAllByRole('heading', { level: 3 })).toHaveLength(0);
});

it('honors an empty movement file even if placement is still offline', async () => {
  const fetchCatalog = await open('partial');
  fetchCatalog.mockImplementation(async (input) =>
    response({ vectors: [] }, !String(input).endsWith('/placement.vectors.json'))
  );
  await retry();
  expect(screen.getByRole('alert')).toHaveTextContent('Could not load');
  expect(screen.queryByText('Safe move')).toBeNull();
});

it('does not carry a downloaded file through closing and reopening the same picker', async () => {
  jest.spyOn(console, 'warn').mockImplementation(() => {});
  const picker = (isOpen: boolean) => (
    <ScenarioPickerModal
      isOpen={isOpen}
      developerToolsEnabled
      onClose={jest.fn()}
      onSelectScenario={jest.fn()}
    />
  );
  const fetchCatalog = jest.fn(async (input: RequestInfo | URL) =>
    String(input).endsWith('/movement.vectors.json')
      ? bundle('first_file', 'Old file')
      : response({}, false)
  );
  global.fetch = fetchCatalog;
  const view = render(picker(true));
  fireEvent.click(screen.getByRole('button', { name: /Test Scenarios/ }));
  expect(await screen.findByText('Old file')).toBeVisible();
  view.rerender(picker(false));
  fetchCatalog.mockResolvedValue(response({}, false));
  await act(async () => view.rerender(picker(true)));
  expect(screen.getByRole('alert')).toHaveTextContent('Could not load');
  expect(screen.queryByText('Old file')).toBeNull();
});

it.each(['close', 'unmount'])(
  'cancels outstanding scenario transfers on %s without reporting a failure',
  async (exit) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const signals: AbortSignal[] = [];
    let release!: (value: Response) => void;
    const stalled = new Promise<Response>((resolve) => {
      release = resolve;
    });
    const lateBody = jest.fn().mockResolvedValue({ vectors: [] });
    global.fetch = jest.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.signal) signals.push(init.signal);
      if (String(input).endsWith('curated.json')) {
        return { ok: true, json: () => new Promise(() => {}) } as Response;
      }
      return stalled;
    });
    const picker = (isOpen: boolean) => (
      <ScenarioPickerModal isOpen={isOpen} onClose={jest.fn()} onSelectScenario={jest.fn()} />
    );
    const view = render(picker(true));
    expect(signals).toHaveLength(8);
    expect(signals.every((signal) => !signal.aborted)).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: /My Scenarios/ }));
    expect(signals.every((signal) => !signal.aborted)).toBe(true);
    await act(async () => {
      if (exit === 'close') view.rerender(picker(false));
      else view.unmount();
    });
    const cancelled = signals.filter((signal) => signal.aborted).length;
    await act(async () => release({ ok: true, json: lateBody } as unknown as Response));
    expect(cancelled).toBe(8);
    expect(lateBody).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();
  }
);

it('stops only the unfinished retry downloads when closing', async () => {
  const fetchCatalog = await open('partial');
  const signals: AbortSignal[] = [];
  const retryFetch = jest.fn((_input: RequestInfo | URL, options?: RequestInit) => {
    if (options?.signal) signals.push(options.signal);
    return new Promise<Response>(() => {});
  });
  global.fetch = retryFetch;
  fireEvent.click(screen.getByRole('button', { name: 'Retry download' }));
  expect(signals).toHaveLength(7);
  await act(async () => cleanup());
  expect(signals.every((signal) => signal.aborted)).toBe(true);
  for (const call of fetchCatalog.mock.calls) {
    const [, options] = call as [RequestInfo | URL, RequestInit?];
    expect(options?.signal?.aborted).toBe(false);
  }
});
