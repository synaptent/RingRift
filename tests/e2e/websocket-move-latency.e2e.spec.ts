import { test, expect, type Page } from '@playwright/test';
import {
  measureMoveLatency,
  moveLatencyBreaches,
  summarizeMoveLatency,
} from './helpers/moveLatency';
import { registerAndLogin, createGame } from './helpers/test-utils';
import { GamePage } from './pages';

/**
 * WebSocket move latency E2E spec
 * ---------------------------------------------------------------------------
 *
 * Measures browser-observed round-trip latency for human moves over the
 * real SPA + GameContext WebSocket path. This is intended as a small
 * "perf smoke" guardrail that runs against dev/staging environments.
 *
 * The first test:
 * - Logs in a fresh test user
 * - Creates a fresh backend human-vs-AI game for each sample
 * - Waits for each game board and WebSocket connection to be ready
 * - Plays the first one-ring placement via the UI
 * - Measures confirmation-to-authoritative-move-counter latency
 * - Checks all samples together against the limits in helpers/moveLatency.ts
 * - If they break a limit, measures one fresh set, and fails if that does too
 *
 * The second test delays the same connection on purpose and requires the same
 * rule to reject it, so a check that stopped noticing slowdowns would fail here.
 *
 * Each game ends before the opponent's first turn, so no AI service is needed.
 * The browser answers the lobby's availability check itself.
 */

const SAMPLES = 36;
const DELAYED_SAMPLES = 8;
const DELAY_MS = 100;

test.describe('WebSocket move latency E2E', () => {
  // Each sample creates a fresh game so setup time needs headroom. Setup is
  // intentionally outside the per-move SLO measurement.
  test.setTimeout(240_000);

  test('websocket move latency stays within SLOs', async ({ page }) => {
    await openLobby(page);
    const { sets, breaches } = await measureMoveLatency(() => collectMoveRtts(page, SAMPLES));
    // eslint-disable-next-line no-console
    console.log('WebSocket move RTT (ms):', sets.map(summarizeMoveLatency));
    if (sets.length > 1) {
      // Shown on the run's page, so that stalls stay visible when the second set passes.
      // eslint-disable-next-line no-console
      console.log(
        `::warning title=Slow moves::First set: ${moveLatencyBreaches(sets[0]).join(', ')}. ` +
          `Second set: ${breaches.join(', ') || 'within the limits'}.`
      );
    }
    expect(breaches, `Sets: ${JSON.stringify(sets)}`).toEqual([]);
  });

  test('websocket move latency limits reject a delayed connection', async ({ page }) => {
    let delayed = 0;
    await page.routeWebSocket(/\/socket\.io\//, (socket) => {
      const server = socket.connectToServer();
      socket.onMessage((message) => {
        delayed += 1;
        setTimeout(() => server.send(message), DELAY_MS);
      });
    });
    await openLobby(page);
    const { sets, breaches } = await measureMoveLatency(() =>
      collectMoveRtts(page, DELAYED_SAMPLES)
    );
    // eslint-disable-next-line no-console
    console.log('Delayed WebSocket move RTT (ms):', sets.map(summarizeMoveLatency));
    expect(delayed).toBeGreaterThan(0);
    expect(breaches, `Sets: ${JSON.stringify(sets)}`).not.toEqual([]);
  });
});

/** Log in a fresh user, who stays in the lobby between games. */
async function openLobby(page: Page): Promise<void> {
  await page.route('**/sandbox/ai/ladder/health*', (route) =>
    route.fulfill({
      json: {
        tiers: [
          { difficulty: 2, board_type: 'square8', num_players: 2, availability: 'available' },
        ],
      },
    })
  );
  await registerAndLogin(page);
}

/**
 * Time the first placement of `count` fresh games. A single game enters
 * movement/capture after placement and would require measuring a different
 * interaction contract on later iterations.
 */
async function collectMoveRtts(page: Page, count: number): Promise<number[]> {
  const samples: number[] = [];
  for (let i = 0; i < count; i++) {
    const gameId = await createGame(page, { boardType: 'square8', vsAI: true, isRated: false });
    expect(gameId).toBeTruthy();

    const gamePage = new GamePage(page);
    await gamePage.waitForReady(30_000);
    samples.push(await measureMoveRtt(page, gamePage));
    await gamePage.goToLobby();
  }
  return samples;
}

/**
 * Measure a single human move round-trip time (RTT) from the browser's
 * perspective.
 *
 * The RTT is defined as:
 *
 *   performance.now() at placement confirmation → first higher move count
 *   corresponding to that move's game_state update.
 *
 * The implementation uses a DOM-based detector that:
 * - Resolves a visible empty placement target before timing begins
 * - Pins that target by board coordinates before selection changes its styling
 * - Confirms the pending one-ring placement on that exact cell
 * - Waits (in the browser context) until the authoritative move number advances
 *   and returns the elapsed performance.now() delta in milliseconds
 */
async function measureMoveRtt(page: Page, gamePage: GamePage): Promise<number> {
  // Resolve a deterministic legal placement before timing begins. Pin its
  // coordinates because selecting the cell changes the class-based valid-target
  // styling used by the discovery locator.
  const placementTarget = gamePage.boardView
    .locator('.valid-move-cell[aria-label*="Empty cell"]')
    .first();
  await expect(placementTarget).toBeVisible({ timeout: 25_000 });
  const targetCoordinates = await placementTarget.evaluate((element) => ({
    x: (element as HTMLElement).dataset.x,
    y: (element as HTMLElement).dataset.y,
  }));
  expect(targetCoordinates.x).toBeDefined();
  expect(targetCoordinates.y).toBeDefined();

  const exactPlacementTarget = gamePage.boardView.locator(
    `button[data-x="${targetCoordinates.x}"][data-y="${targetCoordinates.y}"]`
  );
  await exactPlacementTarget.click();
  // Allow the pending-placement state and its latest double-click handler to
  // commit before beginning the measured interval.
  await page.waitForTimeout(50);

  // Keep a separate diagnostic for time spent crossing the test driver. The
  // SLO runs entirely in the page, from dispatch to the first authoritative
  // counter update. The first move of the first game is still measured.
  const beforeDriver = await page.evaluate(() => performance.now());
  const sample = await exactPlacementTarget.evaluate((cell) => {
    const moveNumber = (): number => {
      const table = document.querySelector<HTMLElement>('[data-testid="game-hud"]');
      return Number(table?.dataset.moves ?? 0);
    };
    const previous = moveNumber();
    const confirmation = new MouseEvent('dblclick', {
      bubbles: true,
      cancelable: true,
      composed: true,
      detail: 2,
      view: window,
    });
    if (!cell.isConnected) throw new Error('Selected cell detached before confirmation');
    return new Promise<{ start: number; end: number }>((resolve, reject) => {
      const observer = new MutationObserver(() => {
        if (moveNumber() <= previous) return;
        const end = performance.now();
        cleanup();
        resolve({ start, end });
      });
      const timeout = window.setTimeout(() => {
        cleanup();
        reject(new Error('No authoritative move counter advance within 10 seconds'));
      }, 10_000);
      function cleanup(): void {
        observer.disconnect();
        window.clearTimeout(timeout);
      }
      observer.observe(document.body, { attributeFilter: ['data-moves'], subtree: true });
      const start = performance.now();
      cell.dispatchEvent(confirmation);
    });
  });
  const afterDriver = await page.evaluate(() => performance.now());
  // eslint-disable-next-line no-console
  console.log('Confirmation timing (ms)', {
    beforeDispatch: sample.start - beforeDriver,
    throughCounter: sample.end - sample.start,
    afterCounter: afterDriver - sample.end,
  });
  return sample.end - sample.start;
}
