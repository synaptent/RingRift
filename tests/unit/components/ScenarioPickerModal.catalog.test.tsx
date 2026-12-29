import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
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
