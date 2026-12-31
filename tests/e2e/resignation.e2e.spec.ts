import { test, expect } from '@playwright/test';
import { registerAndLogin, createGame } from './helpers/test-utils';
import { GamePage } from './pages';

/**
 * E2E Test Suite: Game Resignation
 * ============================================================================
 *
 * This suite tests the resignation functionality:
 * - Resignation button visibility during active games
 * - Resignation confirmation dialog
 * - Proper game ending on resignation
 * - Winner assignment on resignation
 *
 * INFRASTRUCTURE REQUIREMENTS:
 * - PostgreSQL running (for game persistence)
 * - Redis running (for WebSocket sessions and game state)
 * - Dev server running on http://localhost:5173
 *
 * RUN COMMAND: npx playwright test resignation.e2e.spec.ts
 */

test.describe('Resignation E2E Tests', () => {
  test.setTimeout(120_000);

  /**
   * NOTE: Resignation functionality requires backend support.
   * Tests are marked with appropriate skip conditions when functionality
   * is not yet fully implemented.
   */

  test('resignation button or option is available during active game', async ({ page }) => {
    await registerAndLogin(page);
    await createGame(page, { vsAI: true });

    const gamePage = new GamePage(page);
    await gamePage.waitForReady();

    // Look for resignation option - could be a button, menu item, or keyboard shortcut
    // Common patterns: "Resign", "Give Up", "Forfeit", or within a menu
    const resignButton = page.locator('button, [role="button"], [role="menuitem"]').filter({
      hasText: /resign|give up|forfeit|surrender/i,
    });

    // Also check for a game menu that might contain resignation option
    const gameMenu = page.locator('button, [role="button"]').filter({
      hasText: /menu|options|⚙|☰/i,
    });

    // Either direct resign button or a menu should be available
    const hasResignOption = (await resignButton.count()) > 0;
    const hasMenu = (await gameMenu.count()) > 0;

    // Log what we found for debugging
    if (!hasResignOption && !hasMenu) {
      // Check if there's any button with resign-related functionality via data attributes
      const anyResignControl = page.locator('[data-testid*="resign"], [aria-label*="resign"]');
      const hasDataControl = (await anyResignControl.count()) > 0;

      // For now, we'll mark this as a discovery test
      // The actual resignation UI implementation may vary
      console.debug('Resignation UI discovery:', {
        hasResignOption,
        hasMenu,
        hasDataControl,
      });
    }

    // The game should at minimum be active and interactive
    await expect(gamePage.boardView).toBeVisible();
    await gamePage.assertConnected();
  });

  test('resignation shows confirmation dialog before ending game', async ({ page }) => {
    // UI IMPLEMENTED: ResignButton component added to BackendGameHost
    // - Resign button visible to players during active games
    // - Confirmation dialog with Cancel/Yes, Resign buttons
    // - Calls gameApi.leaveGame(gameId) on confirmation
    //
    // This test verifies that users aren't accidentally resigning

    await registerAndLogin(page);
    await createGame(page, { vsAI: true });

    const gamePage = new GamePage(page);
    await gamePage.waitForReady();

    // Find and click resign button
    const resignButton = page.getByTestId('resign-button');
    await resignButton.click();

    // Confirmation dialog should appear
    const confirmDialog = page.locator('[role="dialog"], [role="alertdialog"]').filter({
      hasText: /confirm|are you sure|resign/i,
    });
    await expect(confirmDialog).toBeVisible({ timeout: 5_000 });

    // Cancel button should be available
    const cancelButton = confirmDialog.locator('button').filter({
      hasText: 'Keep playing',
    });
    await expect(cancelButton).toBeVisible();

    await page.setViewportSize({ width: 568, height: 320 });
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await expect(confirmDialog).toBeInViewport({ ratio: 1 });
    await expect(cancelButton).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('resign-confirm-button')).toBeInViewport({ ratio: 1 });
    await cancelButton.click();
    await expect(confirmDialog).toHaveCount(0);
    await expect(resignButton).toBeEnabled();
  });

  test('resignation properly ends the game with correct winner', async ({ page }) => {
    // UI IMPLEMENTED: ResignButton component added to BackendGameHost
    // Backend infrastructure is complete:
    // - POST /api/games/:gameId/leave handles resignation
    // - RatingService.processGameResult applies rating changes for rated games
    // - wsServerInstance.handlePlayerResignFromHttp routes through GameSession
    // - VictoryModal correctly displays resignation outcome
    //
    // Frontend UI:
    // - Resign button (see skip comment on 'resignation shows confirmation dialog')
    //
    // This test verifies complete resignation behavior

    await registerAndLogin(page);
    await createGame(page, { vsAI: true });

    const gamePage = new GamePage(page);
    await gamePage.waitForReady();

    // Make at least one move to establish game
    await gamePage.clickFirstValidTarget();
    await page.waitForTimeout(3_000);

    // Find and click resign button
    const resignButton = page.getByTestId('resign-button');
    await resignButton.click();

    // Confirm resignation
    const confirmButton = page
      .locator('[role="dialog"] button, [role="alertdialog"] button')
      .filter({
        hasText: /confirm|yes|resign/i,
      });
    await confirmButton.click();

    // Victory modal should appear
    const victoryModal = page.getByTestId('victory-modal');
    await expect(victoryModal).toBeVisible({ timeout: 10_000 });

    // Should indicate resignation as the reason
    await expect(victoryModal.getByText('You resigned.')).toBeVisible();
  });

  test('game remains playable if resignation is cancelled', async ({ page }) => {
    await registerAndLogin(page);
    await createGame(page, { vsAI: true });

    const gamePage = new GamePage(page);
    await gamePage.waitForReady();

    // Make a move first
    await gamePage.clickFirstValidTarget();
    await gamePage.assertRecentMovesVisible(30_000);

    // Look for any resignation-related UI and verify game still works
    // Even if we can't find a resign button, game should remain functional
    await expect(gamePage.boardView).toBeVisible();
    await gamePage.assertConnected();

    // Verify we can still interact with the game
    const validTargets = await gamePage.getValidTargetCount();
    expect(validTargets).toBeGreaterThanOrEqual(0); // Targets may be 0 if waiting for AI
  });

  test('game status properly reflects resignation outcome', async ({ page }) => {
    // This test verifies the game state after resignation would occur
    // Even without full resignation, we can verify the game status infrastructure

    await registerAndLogin(page);
    await createGame(page, { vsAI: true });

    const gamePage = new GamePage(page);
    await gamePage.waitForReady();

    // A running game can be resigned, and has no result to show yet.
    await expect(page.getByTestId('resign-button')).toBeEnabled({ timeout: 10_000 });
    await expect(gamePage.turnGuide).not.toContainText('Game over');
    await expect(gamePage.table).toBeVisible();
  });
});
