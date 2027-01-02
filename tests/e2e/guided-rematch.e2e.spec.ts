import { expect, test, type Locator } from '@playwright/test';

for (const [preset, width, cells, goal] of [
  ['learn-basics', 375, 64, 48],
  ['learn-basics-hex8', 1280, 61, 60],
] as const) {
  const touch = width === 375;
  test.describe(`Guided rematch at ${width}px`, () => {
    test.describe.configure({ retries: 0 });
    test.use({ hasTouch: touch, viewport: { width, height: touch ? 667 : 800 } });

    test('a guest can understand a clock loss, review it and play again', async ({
      page,
    }, info) => {
      const errors: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const press = (target: Locator) => (touch ? target.tap() : target.click());
      const start = new Date('2026-01-01T12:00:00Z');
      await page.clock.setFixedTime(start);
      await page.goto(`/sandbox?preset=${preset}`);
      const board = page.getByTestId('board-view');
      const guide = page.getByTestId('turn-guide');
      const player = page.getByTestId('player-panel-1');
      const computer = page.getByTestId('player-panel-2');
      const opening = async () => {
        await expect(guide).toContainText('Your turn: place a ring', { timeout: 30_000 });
        await expect(board.locator('button')).toHaveCount(cells);
        await expect(page.getByTestId('player-clock-1')).toHaveText('15:00');
        await expect(computer).toContainText('Best of two');
        for (const panel of [player, computer]) {
          await expect(panel).toContainText('24 rings to place');
          await expect(panel).toContainText(`0 of ${goal}`);
        }
      };
      await opening();
      const source = board.locator('button[data-x="0"][data-y="0"]');
      await press(source);
      await expect(player).toContainText('23 rings to place');
      await expect(guide).toContainText('Now move 1 or more spaces');

      // Only jump the browser clock. Let the normal sandbox timeout finish the game.
      await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));
      const result = page.getByTestId('victory-modal');
      await expect(result).toContainText('You ran out of time.');
      // The save notice opens over the result's title where there is no room above it.
      const notice = page.locator('.sandbox-save-success');
      await expect(notice).toHaveText('Game saved on this device');
      await expect(notice).toHaveCSS('clip-path', touch ? 'inset(50%)' : 'none');
      if (!touch) {
        // Four players' scores would raise the title to the notice at this height.
        await page.setViewportSize({ width: 1024, height: 760 });
        await expect(notice).toHaveCSS('clip-path', 'inset(50%)');
        await page.setViewportSize({ width, height: 800 });
      }
      await info.attach(`clock-result-${width}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });
      const openReview = result.getByRole('button', { name: 'Review game' });
      const review = page.getByRole('dialog', { name: 'Game review', exact: true });
      const back = review.getByRole('button', { name: 'Back to result' });
      if (touch) {
        await press(openReview);
        // A tap can wait for the save notice to expire. Check the header immediately.
        const title = review.getByRole('heading', { name: 'Game review' });
        const notation = review.getByRole('button', { name: 'Export notation' });
        await expect(notation).toBeVisible();
        await expect(notice).toHaveCSS('clip-path', 'inset(50%)');
        for (const target of [title, notation, back]) {
          const clear = await target.evaluate((el) => {
            const { left, top, width, height } = el.getBoundingClientRect();
            return el.contains(document.elementFromPoint(left + width / 2, top + height / 3));
          });
          expect(clear).toBe(true);
        }
        await info.attach('review-header-phone', {
          body: await page.screenshot({ animations: 'disabled' }),
          contentType: 'image/png',
        });
        await press(back);
      }
      await press(result.getByRole('button', { name: 'See the board' }));
      await expect(result).toBeHidden();
      await expect(guide).toContainText('You ran out of time.');
      const reopen = guide.getByRole('button', { name: 'See the result' });
      if (touch) {
        // The player can reopen the result from below the board on a short phone.
        await page.setViewportSize({ width, height: 480 });
        await reopen.evaluate((button) => button.scrollIntoView({ block: 'center' }));
      }
      await press(reopen);
      if (touch) {
        await press(result.getByRole('button', { name: 'See the board' }));
        await expect(board).toBeInViewport({ ratio: 1 });
        await page.setViewportSize({ width, height: 667 });
        await press(guide.getByRole('button', { name: 'See the result' }));
      }
      await press(openReview);
      await press(review.getByRole('button', { name: 'Step forward', exact: true }));
      await expect(review.getByTestId('review-step')).toContainText(
        'Player 1 ran out of time. Player 2 won.'
      );
      await press(back);
      // The setup page reads the list of levels. From here on nothing may ask the service.
      const asked: string[] = [];
      page.on('request', (request) => {
        if (request.url().includes('/sandbox/ai/')) asked.push(request.url());
      });
      await press(result.getByRole('button', { name: 'Play again' }));
      await expect(result).toBeHidden();
      await opening();
      // Check immediately: waiting for a toast to time out would hide the obstruction.
      const first = touch ? board.locator('button[data-x="3"][data-y="0"]') : source;
      if (touch) {
        await expect(board).toBeInViewport({ ratio: 1 });
        const covered = await board.locator('button').evaluateAll((cells) =>
          cells.flatMap((cell) => {
            const { left, top, width, height } = cell.getBoundingClientRect();
            const hit = document.elementFromPoint(left + width / 2, top + height / 2);
            return cell.contains(hit) ? [] : [cell.getAttribute('aria-label')];
          })
        );
        expect(covered).toEqual([]);
        await info.attach('fresh-board-phone', {
          body: await page.screenshot({ animations: 'disabled' }),
          contentType: 'image/png',
        });
      }
      await press(first);
      await expect(guide).toContainText('Now move 1 or more spaces');

      // The guided opponent answers on this device: no service, no stand-in warning.
      await press(board.getByRole('button', { name: /Valid move target/ }).first());
      // It may place up to three rings at once.
      await expect(computer).toContainText(/2[1-3] rings to place/, { timeout: 15_000 });
      await expect(guide).toContainText('Your turn', { timeout: 15_000 });
      await expect(page.getByText(/weaker/i)).toHaveCount(0);
      expect(asked).toEqual([]);
      expect(errors).toEqual([]);
    });
  });
}

test.describe('Reading the result on a short phone', () => {
  test.describe.configure({ retries: 0 });
  test.use({ hasTouch: true });

  for (const preset of ['learn-basics', 'learn-basics-hex8']) {
    test(`${preset} returns to the final board and guide from the scores`, async ({ page }) => {
      await page.setViewportSize({ width: 568, height: 320 });
      const start = new Date('2026-01-01T12:00:00Z');
      await page.clock.setFixedTime(start);
      await page.goto(`/sandbox?preset=${preset}`);
      const board = page.getByTestId('board-view');
      const guide = page.getByTestId('turn-guide');
      await expect(guide).toContainText('Your turn: place a ring');
      await page.evaluate(() => (document.documentElement.style.fontSize = '200%'));
      await board.locator('button[data-x="0"][data-y="0"]').tap();
      await expect(guide).toContainText('Now move');

      // In landscape the board stays beside the scores as the guide scrolls away.
      await page.evaluate(() =>
        window.scrollTo({ top: document.body.scrollHeight, behavior: 'instant' })
      );
      await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));
      const result = page.getByTestId('victory-modal');
      await expect(result).toContainText('You ran out of time.');
      const notice = page.locator('.sandbox-save-success');
      await expect(notice).toHaveText('Game saved on this device');
      await result.getByRole('button', { name: 'See the board' }).tap();
      await expect(result).toBeHidden();

      await expect(notice).toHaveCSS('clip-path', 'inset(50%)');
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(guide.getByText('You ran out of time.')).toBeInViewport({ ratio: 1 });
      await expect(guide.getByRole('button', { name: 'Play again' })).toBeInViewport({ ratio: 1 });

      // The browser can pin the rematch choices to the top edge when
      // turning upright, hiding the entire final board above them.
      await page.setViewportSize({ width: 390, height: 844 });
      await expect(board).toBeInViewport({ ratio: 1 });
      await expect(guide.getByText('You ran out of time.')).toBeInViewport({ ratio: 1 });
      await expect(guide.getByRole('button', { name: 'Play again' })).toBeInViewport({ ratio: 1 });
    });

    test(`${preset} keeps the clock loss clear of the save notice on rotation`, async ({
      page,
    }, info) => {
      await page.setViewportSize({ width: 375, height: 667 });
      await page.emulateMedia({ reducedMotion: 'reduce' });
      const start = new Date('2026-01-01T12:00:00Z');
      await page.clock.setFixedTime(start);
      await page.goto(`/sandbox?preset=${preset}`);
      await page.getByTestId('board-view').locator('button[data-x="0"][data-y="0"]').tap();
      await expect(page.getByTestId('turn-guide')).toContainText('Now move');
      await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));

      const result = page.getByTestId('victory-modal');
      const title = result.getByRole('heading', { name: 'You lost' });
      const reason = result.getByText('You ran out of time.');
      const notice = page.locator('.sandbox-save-success');
      await expect(notice).toHaveText('Game saved on this device');
      await page.setViewportSize({ width: 640, height: 320 });
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
      await expect(notice).toHaveCSS('clip-path', 'inset(50%)');
      await info.attach(`clock-notice-${preset}`, {
        body: await page.screenshot({ animations: 'disabled' }),
        contentType: 'image/png',
      });

      // Check both scrollable halves as opened. Scrolling to each line or
      // tapping a button first can hide clipping behind the action rows.
      const actions = ['Play again', 'Review game', 'See the board', 'Change the game'];
      const buttons = actions.map((name) => result.getByRole('button', { name, exact: true }));
      for (const target of [title, reason, ...buttons]) {
        await expect(target).toBeInViewport({ ratio: 1 });
        const clear = await target.evaluate((el) => {
          const range = document.createRange();
          range.selectNodeContents(el);
          const rects = Array.from(range.getClientRects());
          return (
            rects.length > 0 &&
            rects.every(({ x, y, width, height }) =>
              el.contains(document.elementFromPoint(x + width / 2, y + height / 2))
            )
          );
        });
        expect(clear, `Obstructed result: ${await target.textContent()}`).toBe(true);
      }
      await expect(notice).toHaveText('Game saved on this device');

      await result.getByRole('button', { name: 'See the board' }).tap();
      await expect(result).toBeHidden();
      const guide = page.getByTestId('turn-guide');
      const again = guide.getByRole('button', { name: 'Play again' });
      // A tap can scroll its target into view and conceal a missing rematch.
      for (const viewport of [
        { width: 320, height: 568 },
        { width: 568, height: 320 },
        { width: 844, height: 390 },
      ]) {
        await page.setViewportSize(viewport);
        await expect(page.getByTestId('board-view')).toBeInViewport({ ratio: 1 });
        await expect(guide.getByText('You ran out of time.')).toBeInViewport({ ratio: 1 });
        await expect(again).toBeInViewport({ ratio: 1 });
      }
      await again.tap();
      await expect(guide).toContainText('Your turn: place a ring');
    });
  }

  for (const [width, height, text] of [
    [568, 320, 125],
    [667, 329, 150],
    [320, 430, 150],
  ] as const) {
    test(`the reason and Play again are in sight at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height });
      await page.emulateMedia({ reducedMotion: 'reduce' });
      const start = new Date('2026-01-01T12:00:00Z');
      await page.clock.setFixedTime(start);
      await page.goto('/sandbox?preset=learn-basics');
      await page.evaluate((size) => (document.documentElement.style.fontSize = size + '%'), text);
      const board = page.getByTestId('board-view');
      await board.locator('button[data-x="0"][data-y="0"]').tap();
      await expect(page.getByTestId('turn-guide')).toContainText('Now move');
      await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));

      const result = page.getByTestId('victory-modal');
      await expect(result.getByRole('heading', { name: 'You lost' })).toBeInViewport({ ratio: 1 });
      await expect(result.getByText('You ran out of time.')).toBeInViewport({ ratio: 1 });
      const again = result.getByRole('button', { name: 'Play again' });
      await expect(again).toBeInViewport({ ratio: 1 });
      await again.tap();
      await expect(result).toBeHidden();
      await expect(page.getByTestId('player-clock-1')).toHaveText('15:00');
      await expect(page.getByTestId('turn-guide')).toContainText('Your turn: place a ring');
    });
  }
});

test.describe('Jumping to the last move on a short phone', () => {
  test.use({ hasTouch: true, viewport: { width: 320, height: 480 } });
  test('shows the ring on the top row after Jump to end', async ({ page }) => {
    const start = new Date('2026-01-01T12:00:00Z');
    await page.clock.setFixedTime(start);
    await page.goto('/sandbox?preset=learn-basics');
    const cell = 'button[data-x="0"][data-y="0"]';
    await page.getByTestId('board-view').locator(cell).tap();
    await expect(page.getByTestId('turn-guide')).toContainText('Now move');
    await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));
    await page.getByTestId('victory-modal').getByRole('button', { name: 'Review game' }).tap();
    const review = page.getByRole('dialog', { name: 'Game review', exact: true });
    await page.evaluate(() => document.fonts.ready);
    for (const [width, height, scale] of [
      [320, 480, 100],
      [568, 320, 100],
      [320, 480, 200],
    ] as const) {
      await page.setViewportSize({ width, height });
      await page.evaluate((size) => {
        document.documentElement.style.fontSize = size + '%';
      }, scale);
      await review.getByRole('button', { name: 'Jump to end' }).tap();
      await expect(review.getByTestId('review-step')).toContainText('ran out of time');
      // Intersection alone misses the sticky title covering the played ring.
      const ring = review.locator(cell);
      await expect(ring).toHaveAttribute('aria-label', /Stack height 1/);
      await expect
        .poll(
          () =>
            ring.evaluate((el) => {
              const r = el.getBoundingClientRect();
              return el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
            }),
          { timeout: 2000 }
        )
        .toBe(true);
      await review.getByRole('button', { name: 'Jump to start' }).tap();
      await expect(review.getByTestId('review-step')).toContainText('before the first move');
    }
  });
});
