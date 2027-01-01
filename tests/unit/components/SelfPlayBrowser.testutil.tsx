import { act, fireEvent, render, screen } from '@testing-library/react';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import { SelfPlayBrowser } from '../../../src/client/components/SelfPlayBrowser';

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

export function browser() {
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

// Deliver each response inside act so the next step depends on the request,
// not how quickly a busy runner can paint a Load button.
export async function openRecording(
  summaryOverrides: Record<string, unknown> = {},
  detailOverrides: Record<string, unknown> = {}
) {
  const { latest, select, close } = browser();
  const path = '/tmp/selfplay.db';
  const summary = {
    gameId: 'game-edge-1',
    boardType: 'square8',
    numPlayers: 2,
    winner: 1,
    totalMoves: 1,
    totalTurns: 1,
    createdAt: '2025-12-01T10:56:51.370554Z',
    completedAt: '2025-12-01T10:57:51.370554Z',
    source: 'selfplay',
    terminationReason: null,
    durationMs: 60000,
    ...summaryOverrides,
  };

  expect(latest().url).toBe('/api/selfplay/databases');
  await latest().reply({
    success: true,
    databases: [
      { path, name: 'selfplay.db', gameCount: 1, createdAt: '2025-12-01T10:56:51.370554Z' },
    ],
  });
  expect(latest().url).toContain('/api/selfplay/games?');
  await latest().reply({
    success: true,
    games: [summary],
    pagination: { limit: 100, offset: 0, returned: 1 },
  });

  return {
    close,
    async load(): Promise<LoadableScenario> {
      fireEvent.click(screen.getByRole('button', { name: 'Load' }));
      expect(latest().url).toBe(
        `/api/selfplay/games/${encodeURIComponent(summary.gameId)}?db=${encodeURIComponent(path)}`
      );
      expect(select).not.toHaveBeenCalled();
      await latest().reply({
        success: true,
        game: { ...summary, initialState: {}, moves: [], players: [], ...detailOverrides },
      });
      expect(select).toHaveBeenCalledTimes(1);
      return select.mock.calls[0][0];
    },
  };
}
