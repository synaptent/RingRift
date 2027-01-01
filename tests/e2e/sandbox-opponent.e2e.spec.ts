import { expect, test, type Route } from '@playwright/test';

/** The setup also asks once for the whole list of levels; only a question about one level is a check. */
const isCheck = (route: Route) => new URL(route.request().url()).searchParams.has('difficulty');

test('teaching scenarios ask before starting with a weaker opponent', async ({ page }) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    )
  );
  const probes: URL[] = [];
  const moves: string[] = [];
  await page.route('**/sandbox/ai/ladder/health*', (route) => {
    if (isCheck(route)) probes.push(new URL(route.request().url()));
    return route.fulfill({ status: 503, json: { error: 'Unavailable' } });
  });
  await page.route('**/sandbox/ai/move*', (route) => {
    moves.push(route.request().url());
    return route.fulfill({ status: 503, json: { error: 'Unavailable' } });
  });
  await page.goto('/sandbox');
  await page.getByRole('button', { name: 'More options' }).click();
  const setup = page.getByRole('button', { name: 'Browse saved positions' });
  const choose = page.getByRole('dialog', { name: 'Choose your opponent' });
  const load = async () => {
    await setup.click();
    await page.getByRole('button', { name: 'Load', exact: true }).first().click();
    await expect(choose).toBeVisible({ timeout: 5000 });
    await expect(choose).toContainText('weaker opponent');
  };
  await load();
  await page.keyboard.press('Escape');
  await expect(choose).toHaveCount(0);
  await expect(setup).toBeVisible();
  await load();
  await choose.getByRole('button', { name: /Play a weaker opponent/ }).click();
  await expect(page.getByRole('button', { name: 'Reset', exact: true })).toBeVisible();
  await expect(page.getByText('Weaker opponent', { exact: true }).first()).toBeVisible();
  expect(probes.map((url) => url.searchParams.get('numPlayers'))).toEqual(['2', '2']);
  expect(moves).toEqual([]);
});

test('slow opponent check can be cancelled with the keyboard before a game starts', async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 780 });
  await page.addInitScript(() =>
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    )
  );
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let requests = 0;
  await page.route('**/sandbox/ai/ladder/health*', async (route) => {
    if (isCheck(route)) {
      requests++;
      if (requests === 1) await gate;
    }
    await route.fulfill({ status: 503, json: { error: 'Unavailable' } });
  });
  await page.goto('/sandbox');
  const start = page.getByRole('button', { name: 'Start game' });
  await start.click();
  try {
    await expect.poll(() => requests).toBe(1);
    await expect(start).toBeDisabled();
    const cancel = page.getByRole('button', { name: 'Cancel check' });
    await expect(cancel).toBeInViewport();
    await cancel.press('Enter');
    await expect(start).toBeEnabled();
  } finally {
    release();
  }
  await start.click();
  const dialog = page.getByRole('dialog', { name: 'Choose your opponent' });
  await expect(dialog).toHaveCount(1);
  expect(requests).toBe(2);
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(start).toBeEnabled();
  await expect(page.getByTestId('board-view')).toHaveCount(0);
});

test('a direct AI preset asks exactly once and starts only after consent', async ({ page }) => {
  await page.addInitScript(() =>
    localStorage.setItem('ringrift_onboarding', JSON.stringify({ hasSeenWelcome: true }))
  );
  await page.setViewportSize({ width: 568, height: 320 });
  let checks = 0;
  await page.route('**/sandbox/ai/ladder/health*', async (route) => {
    if (isCheck(route)) {
      checks++;
      // Enlarge text before the failed check opens the prompt.
      await page.evaluate(() => {
        document.documentElement.style.fontSize = '200%';
      });
    }
    return route.fulfill({ status: 503, json: { error: 'Unavailable' } });
  });
  await page.goto('/sandbox?preset=sq8-1h-1ai');
  const choose = page.getByRole('dialog', { name: 'Choose your opponent' });
  await expect(choose).toBeVisible();
  await expect(choose.getByRole('heading')).toBeInViewport({ ratio: 1 });
  for (const button of await choose.getByRole('button').all()) {
    expect(await button.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  }
  // Returning to normal text keeps the original title and one row of choices.
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '100%';
  });
  await expect(choose.getByRole('heading')).toHaveCSS('font-size', '24px');
  const tops = await choose
    .getByRole('button')
    .evaluateAll((buttons) => buttons.map((button) => button.getBoundingClientRect().top));
  expect(new Set(tops).size).toBe(1);
  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%';
  });
  await expect(page.getByTestId('board-view')).toHaveCount(0);
  await choose.getByRole('button', { name: 'Play a weaker opponent' }).click();
  await expect(page.getByTestId('board-view')).toBeVisible();
  await expect(choose).toHaveCount(0);
  expect(checks).toBe(1);
});

test('accepting a weaker rematch from the final board keeps keyboard control', async ({ page }) => {
  const start = new Date('2026-01-01T12:00:00Z');
  await page.clock.setFixedTime(start);
  await page.addInitScript(() =>
    localStorage.setItem('ringrift_onboarding', JSON.stringify({ hasSeenWelcome: true }))
  );
  await page.route('**/sandbox/ai/ladder/health*', (route) =>
    route.fulfill({ status: 503, json: { error: 'Unavailable' } })
  );
  await page.goto('/sandbox?preset=sq8-1h-1ai');
  const choose = page.getByRole('dialog', { name: 'Choose your opponent' });
  const weaker = choose.getByRole('button', { name: 'Play a weaker opponent' });
  await weaker.click();
  const board = page.getByTestId('board-view');
  await board.locator('button[data-x="0"][data-y="0"]').click();
  await expect(page.getByTestId('turn-guide')).toContainText('move 1 or more spaces');
  await page.clock.setFixedTime(new Date(start.getTime() + 16 * 60_000));
  const result = page.getByTestId('victory-modal');
  await result.getByRole('button', { name: 'See the board' }).click();
  await expect(result).toBeHidden();
  await page.getByRole('button', { name: 'Play again' }).press('Enter');
  await weaker.press('Enter');
  await expect(choose).toBeHidden();
  await expect(page.getByTestId('player-clock-1')).toHaveText('15:00');
  await expect(board).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(board.locator('button:focus')).toHaveCount(1);
});
