import { test, expect } from '@playwright/test';
import {
  createBackendGameFromLobby,
  goToSandbox,
  openGameTools,
  startSharedDeviceGame,
} from './helpers/test-utils';
import { GamePage } from './pages';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { addStack, createTestGameState } from '../utils/fixtures';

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
    test('shows help overlay via its button and documents click + "?" shortcut', async ({
      page,
    }) => {
      await createBackendGameFromLobby(page);

      const gamePage = new GamePage(page);
      await gamePage.waitForReady(30_000);

      const helpButton = page.getByTestId('board-controls-button');
      await expect(helpButton).toBeVisible();

      // Clicking the button opens the overlay.
      await helpButton.click();

      const overlay = page.getByTestId('board-controls-overlay');
      await expect(overlay).toBeVisible();

      await expect(page.getByTestId('board-controls-basic-section')).toContainText(
        'Press a marked space'
      );
      await expect(page.getByTestId('board-controls-keyboard-section')).toContainText(
        'Open or close this list'
      );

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
    test('shows the controls for a local game and closes from its button', async ({ page }) => {
      // Navigate to sandbox setup.
      await goToSandbox(page);

      // Launch Game: this may fall back to local sandbox engine.
      await startSharedDeviceGame(page);

      // Wait for the board and what to do next to appear.
      await expect(page.getByTestId('board-view')).toBeVisible({ timeout: 30_000 });
      await expect(page.getByTestId('turn-guide')).toBeVisible({ timeout: 15_000 });

      // Sandbox host should render the help button in its header.
      const helpButton = page.getByTestId('board-controls-button');
      await expect(helpButton).toBeVisible();

      // Open the overlay.
      await helpButton.click();

      const overlay = page.getByTestId('board-controls-overlay');
      await expect(overlay).toBeVisible();

      await expect(overlay.getByRole('dialog', { name: 'Controls' })).toBeVisible();
      await expect(page.getByTestId('board-controls-basic-section')).toContainText(
        'Press a marked space'
      );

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

  test('keeps the board name and controls in view when Reset appears on a phone', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    const header = page.getByRole('banner');
    const name = header.getByRole('heading', { name: 'Small square' });
    const checkHeader = async () => {
      await expect(name).toBeVisible();
      expect(await name.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
      for (const control of await header.getByRole('button').all()) {
        await expect(control).toBeInViewport({ ratio: 1 });
        const box = await control.boundingBox();
        expect(box?.width).toBeGreaterThanOrEqual(44);
        expect(box?.height).toBeGreaterThanOrEqual(44);
      }
    };
    await checkHeader();

    const state = createTestGameState({
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      rulesOptions: rulesForNewGame('square8', 2),
      totalRingsInPlay: 48,
    });
    addStack(state.board, { x: 0, y: 0 }, 1);
    state.players[0].ringsInHand = 23;
    state.players[1].ringsInHand = 24;
    const saved = {
      id: 'phone-header',
      name: 'Opening',
      createdAt: new Date().toISOString(),
      description: 'A saved opening',
      boardType: state.boardType,
      playerCount: 2,
      source: 'custom',
      category: 'custom',
      tags: [],
      keepSeats: true,
      state: serializeGameState(state),
    };
    await page.evaluate(
      ([key, value]) => localStorage.setItem(key, value),
      [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
    );
    await openGameTools(page);
    await page.getByRole('button', { name: 'Load a position' }).tap();
    await page.getByRole('button', { name: /My Scenarios/ }).tap();
    await page.getByRole('button', { name: 'Load', exact: true }).tap();
    await expect(header.getByRole('button', { name: 'Reset', exact: true })).toBeVisible();
    for (const width of [320, 375, 430]) {
      await page.setViewportSize({ width, height: 667 });
      await page.evaluate(() => window.scrollTo(0, 0));
      await checkHeader();
      await header.getByRole('button', { name: 'Show board controls' }).tap();
      await page.getByTestId('board-controls-close-button').tap();
    }
  });

  test('keeps Controls and its close button inside a narrow phone at double text size', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 568 });
    await goToSandbox(page, '/sandbox?preset=sq8-2h');
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await page.getByTestId('board-controls-button').tap();
    const overlay = page.getByTestId('board-controls-overlay');
    const dialog = overlay.getByRole('dialog');
    const close = page.getByTestId('board-controls-close-button');
    await expect(close).toBeInViewport({ ratio: 1 });
    expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
    await page.keyboard.press('End');
    await expect(overlay.getByText('Open or close this list')).toBeInViewport({ ratio: 1 });
    await expect(close).toBeInViewport({ ratio: 1 });
    await close.tap();
    await expect(overlay).toHaveCount(0);
  });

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
      await expect(overlay.getByText('Mouse or touch')).toBeInViewport();
      // The focused close button stays in the panel while the instructions scroll.
      await expect(close).toBeFocused();
      await page.keyboard.press('End');
      await expect(overlay.getByText('Open or close this list')).toBeInViewport({
        ratio: 1,
      });
      await expect(close).toBeInViewport({ ratio: 1 });
      await close.tap();
      await expect(overlay).toHaveCount(0);
    });
  }
});
