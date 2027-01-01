import { expect, test } from '@playwright/test';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../src/client/sandbox/scenarioTypes';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { createTestGameState } from '../utils/fixtures';
import { goToSandbox, openGameTools } from './helpers/test-utils';

test.use({ hasTouch: true, viewport: { width: 375, height: 667 } });

for (const [boardType, preset, n] of [
  ['square8', 'sq8-2h', 3],
  ['hex8', 'hex8-2h', 0],
] as const) {
  test(`${boardType}: show the optional swap beside the board before the second player places`, async ({
    page,
  }) => {
    // Standard games leave the swap off. Load a shared-device game that offers it.
    const state = createTestGameState({
      boardType,
      currentPlayer: 1,
      rulesOptions: { ...rulesForNewGame(boardType, 2), swapRuleEnabled: true },
      turnPoints: { points: [0, 0], ringsAtTurnStart: 0 },
      totalRingsInPlay: 48,
    });
    for (const player of state.players) player.ringsInHand = 24;
    const saved = {
      id: 'swap-opening',
      name: 'Swap opening',
      keepSeats: true,
      createdAt: new Date().toISOString(),
      description: 'Play with swapping enabled.',
      boardType,
      playerCount: 2,
      source: 'custom',
      category: 'movement',
      tags: [],
      state: serializeGameState(state),
    };
    await goToSandbox(page, `/sandbox?preset=${preset}`);
    await page.evaluate(
      ([key, value]) => localStorage.setItem(key, value),
      [CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([saved])]
    );
    await openGameTools(page);
    await page.getByRole('button', { name: 'Load a position' }).tap();
    await page.getByRole('button', { name: /My Scenarios/ }).tap();
    await page.getByRole('button', { name: 'Load', exact: true }).tap();

    const board = page.getByTestId('board-view');
    const cell = (x: number, y: number) => board.locator(`button[data-x="${x}"][data-y="${y}"]`);
    const swap = page.getByRole('button', { name: 'Swap colours' });
    await expect(board).toBeVisible();
    await page.setViewportSize({ width: 320, height: 480 });
    await page.evaluate(() => {
      document.documentElement.style.fontSize = '200%';
    });
    await page.evaluate(() => document.fonts.ready.then(() => true));
    await cell(n, n).tap();
    await expect(cell(n, n + 2)).toHaveClass(/valid-move-cell/);
    await cell(n, n + 2).tap();
    await expect(page.getByTestId('turn-guide').getByRole('heading')).toContainText('Player 2');
    await expect(cell(n + 1, n)).toHaveClass(/valid-move-cell/);

    // A tap would scroll the offer into view and conceal the missing choice.
    await expect(swap).toBeInViewport({ ratio: 1 });
    await expect(page.getByText(/Take Player 1’s position/)).toBeInViewport({ ratio: 1 });
    await expect(board).toBeInViewport({ ratio: 1 });
    await swap.tap();
    await expect(swap).toHaveCount(0);
    await expect(board).toBeInViewport({ ratio: 1 });
    await cell(n + 1, n).tap();
    await expect(page.getByRole('group', { name: 'Rings to place' })).toBeVisible();
  });
}
