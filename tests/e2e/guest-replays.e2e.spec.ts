import { test, expect } from '@playwright/test';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { GameState } from '../../src/shared/types/game';

test('guest can reopen an offline save without uploading or exposing the sync queue', async ({
  page,
}) => {
  const game = new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: {
      requestChoice: async () => {
        throw new Error('unexpected choice');
      },
    },
  });
  const initial = game.getGameState();
  expect(await game.tryPlaceRings({ x: 1, y: 1 }, 1)).toBe(true);
  const placed = game.getGameState();
  expect(placed.moveHistory.length).toBe(1);
  expect(game.forfeitOnTime(1)).toBe(true);
  const final = game.getGameState();
  const data = (s: GameState) => ({
    ...s,
    history: [],
    board: {
      ...s.board,
      stacks: [...s.board.stacks],
      markers: [...s.board.markers],
      collapsedSpaces: [...s.board.collapsedSpaces],
      territories: [...s.board.territories],
    },
  });
  const requests: string[] = [];
  await page.route('**/api/replay/**', (r) => {
    requests.push(r.request().url());
    return r.abort();
  });
  await page.addInitScript(() =>
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    )
  );
  await page.goto('/sandbox');
  await page.evaluate(
    async ([before, after]) => {
      const restore = (s: typeof before) => ({
        ...s,
        board: {
          ...s.board,
          stacks: new Map(s.board.stacks),
          markers: new Map(s.board.markers),
          collapsedSpaces: new Map(s.board.collapsedSpaces),
          territories: new Map(s.board.territories),
        },
      });
      const db = await new Promise<IDBDatabase>((resolve, reject) => {
        const req = indexedDB.open('RingRiftGameStorage', 1);
        req.onupgradeneeded = () => {
          const store = req.result.createObjectStore('pendingGames', { keyPath: 'id' });
          store.createIndex('createdAt', 'createdAt');
          store.createIndex('synced', 'synced');
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction('pendingGames', 'readwrite');
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error);
        const store = tx.objectStore('pendingGames');
        const metadata = {
          source: 'sandbox',
          boardType: 'square8',
          numPlayers: 2,
          playerTypes: ['human', 'human'],
          victoryReason: 'timeout',
          winnerPlayerNumber: 2,
        };
        const record = {
          initialState: restore(before),
          finalState: restore(after),
          moves: after.moveHistory,
          createdAt: '2026-01-01T12:00:00Z',
          synced: false,
        };
        store.add({
          ...record,
          id: 'guest',
          synced: true,
          metadata: { ...metadata, localOnly: true },
        });
        store.add({ ...record, id: 'pending', metadata });
        store.add({
          ...record,
          id: 'damaged',
          moves: [],
          metadata: { ...metadata, syncPolicy: 'local_only' },
          createdAt: '2025-01-01T12:00:00Z',
        });
      });
      db.close();
    },
    [data(initial), data(final)]
  );
  await page.setViewportSize({ width: 375, height: 812 });
  await page.reload();
  await page.getByRole('button', { name: 'Saved on this device' }).click({ timeout: 5000 });
  const saved = page.getByRole('button', { name: /^Small square/ });
  await expect(saved).toHaveCount(2);
  await saved.first().click();
  await expect(page.getByText('The board before the first move.')).toBeVisible();
  await page.getByRole('button', { name: 'Step forward' }).click();
  await expect(page.getByText('Move 1 of 1')).toBeVisible();

  // The collapsed score chart is the last tab stop. Moving back from it
  // must leave the focused playback control visible below the review title.
  await page.setViewportSize({ width: 640, height: 320 });
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  const review = page.getByRole('dialog', { name: 'Game review' });
  const notation = review.getByRole('button', { name: 'Export notation' });
  await notation.focus();
  await page.keyboard.press('Shift+Tab');
  await expect(review.locator('summary').filter({ hasText: 'over time' })).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  const speed = review.getByRole('button', { name: '5x', exact: true });
  await expect(speed).toBeFocused();
  expect(
    await speed.evaluate(async (button) => {
      // Chrome can still be scrolling to the control. Judge where it comes to rest.
      let box = button.getBoundingClientRect();
      for (let still = 0; still < 10;) {
        await new Promise((next) => requestAnimationFrame(next));
        const now = button.getBoundingClientRect();
        still = now.top === box.top ? still + 1 : 0;
        box = now;
      }
      return button.contains(
        document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2)
      );
    })
  ).toBe(true);
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  await expect(notation).toBeFocused();

  // Enlarging text used to put Back to saves beyond the right edge of the dialog.
  await page.setViewportSize({ width: 320, height: 568 });
  const back = review.getByRole('button', { name: 'Back to saves' });
  await expect(back).toBeInViewport({ ratio: 1 });
  expect(await review.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  await notation.click();
  await expect(review.getByRole('button', { name: 'Download .rgn' })).toBeVisible();
  expect(await review.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  await back.click();
  await expect(saved.first()).toBeFocused();
  await page.evaluate(() => {
    document.documentElement.style.removeProperty('font-size');
  });
  await page.setViewportSize({ width: 375, height: 812 });
  await saved.last().click();
  await expect(page.getByRole('alert').filter({ hasText: /recorded|incomplete/i })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(saved).toHaveCount(2);
  expect(requests).toEqual([]);
});

for (const [preset, x, y] of [
  ['learn-basics', 3, 4],
  ['learn-basics-hex8', 0, 0],
] as const) {
  test(`${preset} can be saved again from the result after a failed write`, async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 667 });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.addInitScript(() => {
      const add = IDBObjectStore.prototype.add;
      let failed = false;
      IDBObjectStore.prototype.add = function (...record) {
        if (this.name === 'pendingGames' && !failed) {
          failed = true;
          throw new DOMException('full', 'QuotaExceededError');
        }
        return add.apply(this, record);
      };
    });
    await page.clock.install();
    await page.goto(`/sandbox?preset=${preset}`);
    const guide = page.getByTestId('turn-guide');
    await expect(guide).toContainText('Your turn');
    await page.getByTestId('board-view').locator(`button[data-x="${x}"][data-y="${y}"]`).click();
    await expect(guide).toContainText('Now move');
    await page.clock.fastForward('16:00');

    const result = page.getByTestId('victory-modal');
    const retry = result.getByRole('button', { name: 'Try saving this game again' });
    await expect(result).toContainText('This game was not saved on this device.');
    await expect(retry).toBeInViewport({ ratio: 1 });
    await retry.click();
    await expect(retry).toHaveCount(0);
    await expect(result.getByRole('heading', { level: 1 })).toBeFocused();

    await result.getByRole('button', { name: 'Change the game' }).click();
    await page.getByRole('button', { name: 'Saved on this device' }).click();
    const saved = page.getByRole('dialog', { name: 'Saved on this device' });
    await saved.getByRole('listitem').getByRole('button').click();
    const review = page.getByRole('dialog', { name: 'Game review', exact: true });
    await review.getByRole('button', { name: 'Jump to end' }).click();
    await expect(review.getByTestId('review-step')).toContainText('ran out of time');
  });
}
