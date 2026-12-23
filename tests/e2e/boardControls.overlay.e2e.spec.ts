import { test, expect } from '@playwright/test';
import { createBackendGameFromLobby, goToSandbox } from './helpers/test-utils';
import { GamePage } from './pages';

/**
 * E2E Test Suite: Board Controls & Shortcuts Overlay
 * ============================================================================
 *
 * Verifies the in-UI help/shortcuts overlay behaviour for:
 * - Backend host games (desktop).
 * - Sandbox host games (mobile-friendly touch UX).
 *
 * SELECTORS:
 * - data-testid="board-controls-button" – help entry point in HUD/header.
 * - data-testid="board-controls-overlay" – root of the overlay.
 * - data-testid="board-controls-basic-section" – basic mouse/touch controls.
 * - data-testid="board-controls-keyboard-section" – keyboard shortcuts (backend).
 * - data-testid="board-controls-sandbox-section" – sandbox touch controls copy.
 * - data-testid="board-controls-close-button" – close affordance in overlay.
 */

test.describe('Board controls & shortcuts overlay', () => {
  test.setTimeout(120_000);

  test.describe('Backend game (desktop)', () => {
    test('shows help overlay via HUD button and documents click + "?" shortcut', async ({
      page,
    }) => {
      await createBackendGameFromLobby(page);

      const gamePage = new GamePage(page);
      await gamePage.waitForReady(30_000);

      // HUD help button should be present. Scope to the HUD container to
      // avoid strict mode conflicts with other test IDs.
      const helpButton = page.getByTestId('game-hud').getByTestId('board-controls-button');
      await expect(helpButton).toBeVisible();

      // Clicking the button opens the overlay.
      await helpButton.click();

      const overlay = page.getByTestId('board-controls-overlay');
      await expect(overlay).toBeVisible();

      // Basic mouse/touch controls section should mention click/tap semantics.
      await expect(
        page.getByTestId('board-controls-basic-section').getByText(/click or tap a cell/i)
      ).toBeVisible();

      // Keyboard shortcuts section should mention the "?" toggle shortcut.
      await expect(
        page.getByTestId('board-controls-keyboard-section').getByText(/keyboard shortcuts/i)
      ).toBeVisible();
      await expect(
        page.getByTestId('board-controls-keyboard-section').getByText(/\?/i)
      ).toBeVisible();

      // Pressing Escape should close the overlay.
      await page.keyboard.press('Escape');
      await expect(page.getByTestId('board-controls-overlay')).toBeHidden();
    });

    test('toggles overlay with "?" keyboard shortcut', async ({ page }) => {
      await createBackendGameFromLobby(page);

      const gamePage = new GamePage(page);
      await gamePage.waitForReady(30_000);

      // Ensure overlay is initially closed.
      await expect(page.getByTestId('board-controls-overlay')).toHaveCount(0);

      // Press Shift + "/" (rendered in UI as "?") to open overlay.
      await page.keyboard.press('?');

      await expect(page.getByTestId('board-controls-overlay')).toBeVisible();

      // Press Shift + "/" again to toggle closed.
      await page.keyboard.press('?');

      await expect(page.getByTestId('board-controls-overlay')).toHaveCount(0);
    });
  });

  test.describe('Sandbox game (mobile / touch-first)', () => {
    test('shows sandbox touch controls overlay and allows dismissal via close button', async ({
      page,
    }) => {
      // Navigate to sandbox setup.
      await goToSandbox(page);

      // Launch Game: this may fall back to local sandbox engine.
      await page.getByRole('button', { name: /Launch(?: Local)? Game/i }).click();

      // Wait for sandbox board + touch controls to appear.
      await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
      await expect(page.getByTestId('sandbox-touch-controls')).toBeVisible({ timeout: 15_000 });

      // Sandbox host should render the help button in its header.
      const helpButton = page.getByTestId('board-controls-button');
      await expect(helpButton).toBeVisible();

      // Open the overlay.
      await helpButton.click();

      const overlay = page.getByTestId('board-controls-overlay');
      await expect(overlay).toBeVisible();

      // Overlay should mention sandbox touch controls and key sandbox panel actions.
      await expect(
        page.getByRole('heading', { name: 'Sandbox touch controls', exact: true })
      ).toBeVisible();

      const sandboxControlsSection = page.getByTestId('board-controls-sandbox-section');
      await expect(sandboxControlsSection.getByText(/Clear selection/i)).toBeVisible();
      await expect(sandboxControlsSection.getByText(/Finish move/i)).toBeVisible();
      await expect(sandboxControlsSection.getByText(/Show valid targets/i)).toBeVisible();
      await expect(sandboxControlsSection.getByText(/Show movement grid/i)).toBeVisible();

      // Dismiss via close button (touch-friendly).
      const closeButton = page.getByTestId('board-controls-close-button');
      await expect(closeButton).toBeVisible();
      await closeButton.click();

      await expect(page.getByTestId('board-controls-overlay')).toHaveCount(0);
    });
  });
});

// A centred, unbounded dialog can have a visible middle while both ends are unreachable.
test.describe('Board help on short or narrow screens', () => {
  test.use({ hasTouch: true });

  for (const viewport of [
    { width: 393, height: 851 },
    { width: 568, height: 320 },
  ]) {
    test(`can read to the end and dismiss at ${viewport.width}×${viewport.height}`, async ({
      page,
    }) => {
      await page.setViewportSize(viewport);
      await goToSandbox(page, '/sandbox?preset=hex8-2h');
      await page.getByTestId('board-controls-button').tap();

      const overlay = page.getByTestId('board-controls-overlay');
      const close = page.getByTestId('board-controls-close-button');
      await expect(close).toBeInViewport({ ratio: 1 });
      await expect(overlay.getByText('Basic mouse / touch controls')).toBeInViewport();
      // The focused close button stays in the panel while the instructions scroll.
      await expect(close).toBeFocused();
      await page.keyboard.press('End');
      await expect(overlay.getByText(/This overlay is informational only/)).toBeInViewport({
        ratio: 1,
      });
      await expect(close).toBeInViewport({ ratio: 1 });
      await close.tap();
      await expect(overlay).toHaveCount(0);
    });
  }
});
