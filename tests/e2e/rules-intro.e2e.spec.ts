import { expect, test } from '@playwright/test';
import { goToSandbox } from './helpers/test-utils';

test.describe.configure({ retries: 0 });
test.use({ hasTouch: true });

test('changing lessons keeps the keyboard in the introduction', async ({ page }) => {
  await page.setViewportSize({ width: 568, height: 320 });
  await goToSandbox(page);
  await page.getByRole('button', { name: 'See the rules first' }).click();
  const intro = page.getByRole('dialog', { name: 'RingRift onboarding' });
  const lesson = intro.getByRole('region');
  const next = intro.getByRole('button', { name: 'Next' });
  const back = intro.getByRole('button', { name: 'Back' });
  const scrollTop = () => lesson.evaluate((el) => el.scrollTop);
  // The hint is visible before End finishes scrolling. Heights round to CSS pixels.
  const atBottom = () =>
    lesson.evaluate(async (el) => {
      const top = el.scrollTop;
      await new Promise((resolve) => requestAnimationFrame(resolve));
      return el.scrollTop === top && Math.abs(el.scrollHeight - el.clientHeight - top) <= 1;
    });
  const holdEnter = async () => {
    await page.keyboard.down('Enter');
    for (let i = 0; i < 4; i++) await page.keyboard.down('Enter');
    await page.keyboard.up('Enter');
  };

  await expect(next).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(lesson).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(lesson.getByText('How a turn goes')).toBeInViewport({ ratio: 1 });
  await expect(lesson).toBeFocused();
  await page.keyboard.press('PageDown');
  await expect.poll(scrollTop).toBeGreaterThan(0);
  await page.keyboard.press('End');
  await expect.poll(atBottom).toBe(true);
  await expect(lesson.getByText(/Use arrow keys to navigate/)).toBeInViewport({ ratio: 1 });
  await holdEnter();
  await expect(lesson.getByText('Three ways to win')).toBeInViewport({ ratio: 1 });
  await expect(lesson).toBeFocused();
  await expect.poll(scrollTop).toBe(0);

  await page.keyboard.press('Tab');
  await expect(lesson.getByRole('button', { name: /^Points/ })).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(lesson).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(back).toBeFocused();
  await holdEnter();
  await expect(back).toBeDisabled();
  await expect(next).toBeFocused();
  await expect(lesson.getByText('Welcome to RingRift!')).toBeInViewport({ ratio: 1 });

  await page.keyboard.press('Enter');
  await expect(lesson.getByText('How a turn goes')).toBeInViewport({ ratio: 1 });
  await page.keyboard.press('Enter');
  await holdEnter();
  await expect(intro.getByRole('button', { name: 'Start the guided game' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.getByTestId('turn-guide')).toContainText('Your turn: place a ring');
});

for (const [width, height, size] of [
  [568, 320, '100%'],
  [568, 320, '200%'],
  [320, 568, '200%'],
] as const) {
  test(`setup rules to guided game at ${width}×${height}, ${size} text`, async ({ page }, info) => {
    await page.setViewportSize({ width, height });
    await goToSandbox(page);
    await page.evaluate((value) => {
      document.documentElement.style.fontSize = value;
    }, size);
    await page.getByRole('button', { name: 'See the rules first' }).tap();
    const intro = page.getByRole('dialog', { name: 'RingRift onboarding' });
    const lesson = intro.getByRole('region');
    const button = (name: string) => intro.getByRole('button', { name, exact: true });

    for (const [title, action] of [
      ['Welcome to RingRift!', 'Next'],
      ['How a turn goes', 'Next'],
      ['Three ways to win', 'Back'],
      ['How a turn goes', 'Next'],
      ['Three ways to win', 'Next'],
      ['Ready to play', 'Start the guided game'],
    ] as const) {
      // A tap can scroll its target into view. Check the layout before any such help.
      await expect(intro.getByRole('heading', { name: title })).toBeInViewport({ ratio: 1 });
      await expect(button('Skip introduction')).toBeInViewport({ ratio: 1 });
      await expect(button(action)).toBeInViewport({ ratio: 1 });
      expect(await lesson.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
      if (action !== 'Next') {
        await info.attach(`intro-${width}-${size}-${action}`, {
          body: await page.screenshot({ animations: 'disabled' }),
          contentType: 'image/png',
        });
      }
      await lesson.evaluate((el) => el.scrollTo({ top: el.scrollHeight, behavior: 'instant' }));
      await expect(lesson.getByText(/Use arrow keys to navigate/)).toBeInViewport({ ratio: 1 });
      await expect(button(action)).toBeInViewport({ ratio: 1 });
      await button(action).tap();
    }
    await expect(intro).toBeHidden();
    await expect(page.getByTestId('turn-guide')).toContainText('Your turn: place a ring');
  });
}
