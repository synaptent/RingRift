import { expect, test } from '@playwright/test';

for (const board of ['sq8', 'hex8']) {
  test(`${board} stays in view when a player accepts a weaker opponent during play`, async ({
    page,
  }) => {
    await page.setViewportSize({ width: 320, height: 480 });
    await page.addInitScript(() =>
      localStorage.setItem('ringrift_onboarding', JSON.stringify({ hasSeenWelcome: true }))
    );
    await page.route('**/sandbox/ai/ladder/health*', (route) => {
      const params = new URL(route.request().url()).searchParams;
      return route.fulfill({
        json: {
          tiers: [
            {
              board_type: params.get('boardType'),
              num_players: 2,
              difficulty: Number(params.get('difficulty') || 2),
              availability: 'available',
            },
          ],
        },
      });
    });
    let attempts = 0;
    await page.route('**/sandbox/ai/move', (route) => {
      attempts++;
      return route.fulfill({ status: 503, json: {} });
    });
    await page.goto('/sandbox?preset=' + board + '-1h-1ai');
    const field = page.getByTestId('board-view');
    await expect(field).toBeVisible();
    await page.addStyleTag({ content: 'html { font-size: 200% !important }' });
    await field.locator('button[data-x="0"][data-y="0"]').click();
    await field.locator('button[data-x="1"][data-y="0"]').click();
    const prompt = page.getByRole('dialog', { name: 'Choose your opponent' });
    await prompt.getByRole('button', { name: /Try level/ }).click();
    await expect.poll(() => attempts).toBe(2);
    await prompt.getByRole('button', { name: 'Play a weaker opponent' }).click();

    // The delayed diagnostic must still be readable and dismissible, without
    // moving the board out from under the next tap.
    const notice = page
      .getByRole('status')
      .filter({ hasText: 'You chose a simpler computer player' });
    await expect(notice).toBeVisible();
    await expect(field).toBeInViewport({ ratio: 1 });
    await expect(page.getByTestId('player-panel-2')).toContainText('Weaker opponent');
    await notice.getByRole('button', { name: 'Dismiss' }).click();
    await expect(notice).toHaveCount(0);
    expect(attempts).toBe(2);
  });
}
