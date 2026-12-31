import { test, expect } from '@playwright/test';
import {
  goToSandbox,
  openGameTools,
  rememberDeveloperMode,
  registerAndLogin,
  startSharedDeviceGame,
  startComputerGame,
} from './helpers/test-utils';
import { GamePage } from './pages';

/**
 * E2E Test Suite: Sandbox Host Flow
 * ============================================================================
 *
 * Verifies that the `/sandbox` route can launch a playable game by:
 * - Rendering the pre-game sandbox setup view.
 * - Navigating to a backend game when "Launch Game" is clicked.
 * - Showing a fully ready game view (board + HUD connection + turn indicator).
 *
 * RUN COMMAND: npm run test:e2e -- sandbox.e2e.spec.ts
 */

test.describe('Sandbox host E2E', () => {
  test.setTimeout(120_000);

  test('keeps all three ring counts in the guide at double text size', async ({ page }) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    const board = page.getByTestId('board-view');
    await board.locator('button[data-x="3"][data-y="3"]').click();

    const guide = page.getByTestId('turn-guide');
    const counts = guide.getByRole('group', { name: 'Rings to place' });
    const three = counts.getByRole('button', { name: '3', exact: true });
    await expect(three).toBeVisible();
    // A keyboard press can scroll the page sideways and hide the overflow.
    expect(await guide.evaluate((el) => el.scrollWidth - el.clientWidth)).toBe(0);
    await three.press('Enter');
    await expect(three).toHaveAttribute('aria-pressed', 'true');
  });

  test('Launch Game from sandbox uses backend when available, otherwise falls back to local sandbox', async ({
    page,
  }) => {
    // Navigate to the sandbox pre-game setup.
    await goToSandbox(page);

    await startSharedDeviceGame(page);

    // Prefer the happy path where the sandbox host creates a real backend game
    // and navigates to /game/:gameId on success, but tolerate environments
    // where the backend /api/games route is unavailable and the host falls
    // back to a purely local sandbox game.
    let navigatedToBackend = false;
    try {
      await page.waitForURL('**/game/**', { timeout: 20_000 });
      navigatedToBackend = true;
    } catch {
      // If we did not reach /game/:gameId within the timeout, treat this as a
      // backend creation failure and expect the local sandbox fallback path.
    }

    if (navigatedToBackend) {
      const gamePage = new GamePage(page);
      await gamePage.waitForReady(30_000);

      // Sanity-check core backend game UI elements.
      await expect(gamePage.boardView).toBeVisible();
      await gamePage.assertConnected();
      await expect(gamePage.turnGuide).toBeVisible();
    } else {
      // Fallback: remain on /sandbox with a local ClientSandboxEngine-backed
      // game. We should still see a playable board and what to do next.
      await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
      await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });
    }
  });

  test('Launch Game from sandbox creates a real backend game when API is healthy', async ({
    page,
  }) => {
    // This test is stricter than the fallback-tolerant variant above: in CI and
    // healthy dev environments we expect the sandbox host to create a backend
    // game and navigate to /game/:gameId. If the backend /api/games route is
    // unavailable, this test should fail rather than silently exercising the
    // local ClientSandboxEngine fallback.

    // Backend game creation requires an authenticated player.
    await registerAndLogin(page);

    // Navigate to the sandbox pre-game setup.
    await goToSandbox(page);

    // A hosted game requires a human, a service opponent and a running clock.
    await expect(page.getByRole('checkbox', { name: 'Use a clock' })).toBeChecked();
    await startComputerGame(page, 2);

    // Require navigation to /game/:gameId.
    await page.waitForURL('**/game/**', { timeout: 30_000 });

    // Once on a backend game, assert that the game page is fully ready under
    // the standard backend host (board + connected HUD + turn indicator).
    const gamePage = new GamePage(page);
    await gamePage.waitForReady(30_000);

    await expect(gamePage.boardView).toBeVisible();
    await gamePage.assertConnected();
    await expect(gamePage.turnGuide).toBeVisible();
  });

  test('sandbox rules lab loads a curated territory scenario with developer tools on', async ({
    page,
  }) => {
    await rememberDeveloperMode(page);
    // Navigate to the sandbox pre-game setup.
    await goToSandbox(page);

    // Launch a local sandbox game (fallback is acceptable here).
    await startSharedDeviceGame(page);

    // Either we navigated to /game/:id (backend) or remained on /sandbox.
    // For the rules-lab overlays we specifically want the local sandbox host.
    if (page.url().includes('/game/')) {
      // Go back to sandbox explicitly.
      await goToSandbox(page);
      await startSharedDeviceGame(page);
    }

    // Wait for a sandbox board to be visible.
    const board = page.getByTestId('board-view');
    await expect(board).toBeVisible({ timeout: 30_000 });

    // Overlay diagnostics are only shown with developer tools on.
    await openGameTools(page);
    await page.getByLabel('Show developer tools').check();

    // Open the Scenario Picker and load a curated scenario with stored
    // territory-region data so BoardView's diagnostic overlay has real input.
    await page.getByRole('button', { name: 'Load a position' }).click();
    const dialog = page.getByRole('dialog', { name: /Load Scenario/i });
    await expect(dialog).toBeVisible({
      timeout: 10_000,
    });

    const territoryScenarioCard = dialog.getByRole('group').filter({
      has: page.getByRole('heading', { name: 'Territory Victory Setup', exact: true }),
    });
    await territoryScenarioCard.getByRole('button', { name: 'Load', exact: true }).click();

    // The preceding board remains visible while the new scenario awaits consent.
    const choice = page.getByRole('dialog', { name: 'Choose your opponent' });
    const loaded = page.getByRole('heading', { name: 'Scenario: Territory Victory Setup' });
    await expect(choice.or(loaded)).toBeVisible();
    if (await choice.isVisible()) {
      await choice.getByRole('button', { name: 'Play a weaker opponent' }).click();
    }
    await expect(board).toBeVisible({ timeout: 30_000 });

    await expect(loaded).toBeVisible();

    // The stored pending region should be surfaced by the BoardView overlay.
    const regionOverlayCell = board.locator('[data-region-overlay="true"]').first();
    await expect(regionOverlayCell).toBeVisible({ timeout: 10_000 });
  });
});
