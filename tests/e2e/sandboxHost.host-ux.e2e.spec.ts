import { test, expect } from '@playwright/test';
import {
  goToSandbox,
  assertNoErrors,
  openGameTools,
  rememberDeveloperMode,
  waitForMoveLog,
  startSharedDeviceGame,
  startComputerGame,
} from './helpers/test-utils';

/**
 * E2E Test Suite: Sandbox Host UX (@host-ux)
 * ============================================================================
 *
 * Focuses on sandbox host behaviours that go beyond generic game-flow tests:
 *
 * - Backend creation attempt + local sandbox fallback.
 * - Human vs AI sandbox flow (local engine) with AI response.
 * - Switching the marked spaces and guide lines on and off.
 * - Stall warning and "Copy AI trace" diagnostics banner.
 *
 * These tests intentionally run mostly unauthenticated, since /sandbox is
 * public and designed for local experimentation.
 */

test.describe('sandbox host @host-ux', () => {
  test.setTimeout(120_000);

  test('falls back to local sandbox when backend /api/games creation fails', async ({ page }) => {
    // Force the backend /api/games route to fail so that the sandbox host must
    // initialise a ClientSandboxEngine-backed local game.
    await page.route('**/api/games', (route) => {
      if (route.request().method() === 'POST') {
        return route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'E2E forced backend failure' }),
        });
      }
      return route.continue();
    });

    await goToSandbox(page);

    await startSharedDeviceGame(page);

    // We should remain on /sandbox and see a local sandbox game view.
    await expect(page).toHaveURL(/\/sandbox/);

    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });

    await assertNoErrors(page);

    await page.unroute('**/api/games');
  });

  test('supports preset deep links and ring placement count dialog', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');

    const board = page.getByTestId('board-view');
    await expect(board).toBeVisible({ timeout: 30_000 });

    const cell = board.locator('button[data-x=\"0\"][data-y=\"0\"]').first();
    await cell.click({ button: 'right' });

    const overlay = page.getByTestId('ring-placement-count-overlay');
    await expect(overlay).toBeVisible({ timeout: 10_000 });

    await overlay.getByRole('button', { name: /Cancel/i }).click();
    await expect(overlay).toHaveCount(0);

    await cell.click({ button: 'right' });
    await overlay.getByRole('spinbutton').fill('3');
    await overlay.getByRole('spinbutton').press('Enter');
    await expect(cell).toHaveAttribute('aria-label', /Stack height 3/);
    await assertNoErrors(page);
  });

  for (const width of [375, 1024, 1280]) {
    test(`fits a ${width}px viewport and stays responsive while idle`, async ({ page }) => {
      const loops: string[] = [];
      page.on('console', (msg) => {
        if (msg.type() === 'error' && msg.text().includes('Maximum update depth'))
          loops.push(msg.text());
      });
      await page.setViewportSize({ width, height: 800 });
      await goToSandbox(page, '/sandbox?preset=sq8-2h');
      const board = page.getByTestId('board-view');
      await expect(board).toBeVisible();
      await expect
        .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
        .toBeLessThanOrEqual(width);
      await board.locator('[data-x="0"][data-y="0"]').first().click();
      await expect(board.locator('[data-x="0"][data-y="0"]').first()).toHaveAttribute(
        'aria-label',
        /Stack height 1/
      );
      expect(loops).toEqual([]);
    });
  }

  test('runs a short human vs AI sandbox game where AI responds after a human move', async ({
    page,
  }) => {
    // Ensure we always exercise the local sandbox path for determinism.
    await page.route('**/api/games', (route) => {
      if (route.request().method() === 'POST') {
        return route.fulfill({
          status: 502,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'E2E forcing local sandbox fallback' }),
        });
      }
      return route.continue();
    });

    await goToSandbox(page);

    // Player 1 is a person and Player 2 is the computer.
    await startComputerGame(page, 2);

    // Local sandbox game should start on /sandbox with the board and what to do next.
    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });

    const boardView = page.getByTestId('board-view');

    // Human makes a simple move by tapping any central cell then a highlighted target.
    const sourceCell = boardView.locator('button[data-x="3"][data-y="3"]').first();
    await sourceCell.click();
    await expect(sourceCell).toHaveAttribute('aria-pressed', 'true');

    const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';
    await page.waitForSelector(validTargetSelector, {
      state: 'visible',
      timeout: 25_000,
    });

    const firstTarget = page.locator(validTargetSelector).first();
    await firstTarget.click();

    // After the human move, the game log should show activity.
    await openGameTools(page);
    await waitForMoveLog(page, 30_000);

    // Allow time for the local AI (Player 2) to respond, then look for a P2
    // entry in the log, mirroring the backend AI E2E tests.
    await expect(async () => {
      const aiMoveEntry = page.locator('li').filter({ hasText: /P2/i });
      await expect(aiMoveEntry.first()).toBeVisible({ timeout: 5_000 });
    }).toPass({ timeout: 60_000 });

    await page.unroute('**/api/games');
  });

  test('More switches the marked spaces and the guide lines on and off', async ({ page }) => {
    // Force local sandbox path for deterministic overlays.
    await page.route('**/api/games', (route) => {
      if (route.request().method() === 'POST') {
        return route.fulfill({
          status: 500,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'E2E forced backend failure for overlays test' }),
        });
      }
      return route.continue();
    });

    await goToSandbox(page);
    await startSharedDeviceGame(page);

    const board = page.getByTestId('board-view');

    await expect(board).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });

    // Click a cell to create a selection and valid targets.
    const sourceCell = board.locator('button[data-x="0"][data-y="0"]').first();
    await sourceCell.click();
    await expect(sourceCell).toHaveAttribute('aria-pressed', 'true');

    const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';
    await page.waitForSelector(validTargetSelector, {
      state: 'visible',
      timeout: 25_000,
    });

    await openGameTools(page);
    const validTargetsToggle = page.getByLabel('Mark the spaces I can use');
    const movementGridToggle = page.getByLabel('Draw the lines stacks move along');

    await expect(validTargetsToggle).toBeChecked();
    // The guide lines start off, so the board shows only what can be played.
    await expect(movementGridToggle).not.toBeChecked();
    await expect(page.getByTestId('movement-grid')).toHaveCount(0);

    // Hide valid targets: highlight class should disappear but board remains.
    await validTargetsToggle.click();
    await expect(page.locator(validTargetSelector)).toHaveCount(0);

    // Show the guide lines, then hide them again.
    await movementGridToggle.click();
    await expect(page.getByTestId('movement-grid')).toBeVisible();
    await movementGridToggle.click();
    await expect(page.getByTestId('movement-grid')).toHaveCount(0);

    await page.unroute('**/api/games');
  });

  test('shows stall warning banner and AI trace diagnostics via test-only helper', async ({
    page,
  }) => {
    await rememberDeveloperMode(page);
    // Ensure we are running against a local sandbox host.
    await page.route('**/api/games', (route) => {
      if (route.request().method() === 'POST') {
        return route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'E2E forced fallback for stall diagnostics' }),
        });
      }
      return route.continue();
    });

    await goToSandbox(page);
    await startSharedDeviceGame(page);

    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });

    // AI trace controls are an explicit developer diagnostic surface.
    await openGameTools(page);
    await page.getByLabel('Show developer tools').check();

    // Use the test-only helper exposed by SandboxContext in non-production
    // builds to seed a stall warning and AI trace payload.
    await page.evaluate(() => {
      const anyWindow = window as any;
      if (typeof anyWindow.__RINGRIFT_E2E_SET_SANDBOX_STALL__ !== 'function') {
        throw new Error('Sandbox stall E2E helper not available on window');
      }
      anyWindow.__RINGRIFT_E2E_SET_SANDBOX_STALL__('E2E sandbox stall banner', [
        { kind: 'stall', timestamp: Date.now(), details: 'e2e-stall' },
      ]);
    });

    const banner = page.getByText('E2E sandbox stall banner');
    await expect(banner).toBeVisible({ timeout: 10_000 });

    // The diagnostics banner should expose a "Copy AI trace" button.
    const copyButton = page.getByRole('button', { name: /Copy AI trace/i });
    await expect(copyButton).toBeVisible();
    await copyButton.click();

    // Dismiss the banner and ensure it disappears.
    const dismissButton = page.getByRole('button', { name: /Dismiss/i });
    await dismissButton.click();
    await expect(page.getByText('E2E sandbox stall banner')).toHaveCount(0);

    await page.unroute('**/api/games');
  });
});
