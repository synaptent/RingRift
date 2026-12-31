import { test, expect } from '@playwright/test';
import { goToSandbox, assertNoErrors, startSharedDeviceGame } from './helpers/test-utils';

/**
 * E2E Test Suite: Sandbox Touch-First Flows (Mobile)
 * ============================================================================
 *
 * Exercises the /sandbox local sandbox host using tap-first interactions:
 * - Starts from the sandbox setup view.
 * - Launches a local sandbox game (fallback when backend /games creation fails).
 * - Uses tap-only interactions to:
 *   - Place a ring during ring_placement.
 *   - Complete a simple movement/capture step by tapping a highlighted target.
 *
 * The test is intended to run under a mobile Playwright project, e.g.:
 *   npm run test:e2e -- --project="Mobile Chrome" sandbox.touch.e2e.spec.ts
 */

test.describe('Sandbox touch-first flows (mobile)', () => {
  test.setTimeout(120_000);

  test('tap to place and move in a local game', async ({ page }) => {
    // Navigate to sandbox pre-game setup (unauthenticated guest).
    await goToSandbox(page);

    // Launch Game: for unauthenticated runs this typically fails backend
    // /games creation and falls back to local ClientSandboxEngine on /sandbox.
    await startSharedDeviceGame(page);

    // We expect to remain on /sandbox with a local board; tolerate environments
    // where routing may briefly change but ensure the sandbox layout is present.
    await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 10_000 });

    // Tap a central cell to attempt a placement (ring_placement phase).
    const boardView = page.getByTestId('board-view');
    const sourceCell = boardView.locator('button[data-x="3"][data-y="3"]');
    await sourceCell.click();
    await expect(sourceCell).toHaveAttribute('aria-pressed', 'true');

    // After placement, valid movement targets should be highlighted on the board.
    const validTargetSelector = '[data-testid="board-view"] .valid-move-cell';
    await page.waitForSelector(validTargetSelector, {
      state: 'visible',
      timeout: 25_000,
    });

    // Tap one highlighted target to complete a simple move or capture segment.
    const targetCell = page.locator(validTargetSelector).first();
    await targetCell.click();

    // There should be no visible error banners after the interaction.
    await assertNoErrors(page);

    // Verify that at least one stack is on the board, and that the space it left now
    // holds a marker: a ring was placed and a follow-up move completed.
    await expect(
      boardView.getByRole('button', { name: /Stack height [1-9][0-9]*, cap [1-9]/ }).first()
    ).toBeVisible({ timeout: 15_000 });
    await expect(sourceCell).toHaveAccessibleName(/marker/i);

    // The page should now tell the other player what to do.
    await expect(page.getByTestId('turn-guide')).toContainText('Player 2');
  });
});

test.describe('First turn on a landscape phone', () => {
  test.use({ hasTouch: true, viewport: { width: 568, height: 320 } });

  test('choose two rings and move without scrolling the board', async ({ page }) => {
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const board = page.getByTestId('board-view');
    await expect(board).toBeInViewport({ ratio: 1 });
    const start = await board.boundingBox();

    const source = board.locator('button[data-x="3"][data-y="3"]');
    await source.tap();
    // Check before tapping a count. Playwright scrolls its tap target into view.
    const counts = page.getByRole('group', { name: 'Rings to place' });
    await expect(counts).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('turn-guide').getByRole('heading')).toBeInViewport({ ratio: 1 });
    const two = counts.getByRole('button', { name: '2', exact: true });
    await two.tap();
    await expect(two).toHaveAttribute('aria-pressed', 'true');
    expect(await board.boundingBox()).toEqual(start);

    await board.locator('.valid-move-cell').first().tap();
    await expect(source).toHaveAccessibleName(/marker/i);
    await expect(board.getByRole('button', { name: /Stack height 2, cap 2/ })).toBeVisible();
  });
});
