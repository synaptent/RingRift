/**
 * Run against the local, compiled, production-mode application only.
 * node --import tsx scripts/verify-packaged-client.ts http://127.0.0.1:3000
 * Set CHROME_CHANNEL=chrome to use an existing local Chrome install.
 */
import assert from 'node:assert/strict';
import { chromium, expect } from '@playwright/test';

async function main() {
  const arg = process.argv[2] ?? '';
  assert(
    /^http:\/\/127\.0\.0\.1:\d+$/.test(arg),
    'Requires an explicit local IPv4 loopback URL and port.'
  );
  const origin = new URL(arg).origin;
  const errors: string[] = [];
  const browser = await chromium.launch(
    process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {}
  );
  try {
    const context = await browser.newContext();
    await context.route('**/*', (route) =>
      new URL(route.request().url()).origin === origin ? route.continue() : route.abort()
    );
    const page = await context.newPage();
    page.on('pageerror', (err) => errors.push(err.message));
    await page.addInitScript(() =>
      localStorage.setItem(
        'ringrift_onboarding',
        JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
      )
    );
    await page.goto(origin + '/sandbox');
    const start = page.getByRole('button', { name: /Human vs AI/i }).first();
    await expect(start).toBeVisible();
    await page.waitForFunction(
      () =>
        !!(navigator as Navigator & { serviceWorker?: { controller?: unknown } }).serviceWorker
          ?.controller,
      null,
      {
        timeout: 12000,
      }
    );
    await context.setOffline(true);
    await page.reload();
    await expect(start).toBeVisible();
    await start.click();
    const choose = page.getByRole('dialog', { name: 'Choose AI opponent' });
    await expect(choose).toContainText('weaker local AI');
    await choose.getByRole('button', { name: /Play with weaker local AI/ }).click();
    await expect(page.getByText('Weaker local AI', { exact: true }).first()).toBeVisible();
    assert.deepEqual(errors, []);
    process.stdout.write('Offline sandbox and explicit local opponent consent passed\n');
    await page.goto(origin + '/puzzles/hex8_2p_9aad35fe-868_56');
    const hint = page.getByRole('button', { name: 'Hint', exact: true });
    await hint.click({ timeout: 8000 });
    await expect(page.locator('section [role="status"]').first()).toContainText('h4 to h9');
    await page.getByRole('button', { name: 'Next puzzle' }).click();
    await page.reload();
    await expect(
      page.getByRole('heading', { name: /Chain capture, puzzle 2 of 60/i })
    ).toBeVisible();
    await expect(hint).toBeEnabled();
    assert.deepEqual(errors, []);
    process.stdout.write('Offline puzzle hint, navigation and deep-link reload passed\n');
    await context.setOffline(false);
    await context.close();
  } finally {
    await browser.close();
  }

  const read = (path: string, caller = origin) =>
    fetch(origin + path, { redirect: 'error', headers: { Origin: caller } });
  const failures: string[] = [];
  for (const [path, expected] of [
    ['/health', 200],
    ['/ready', 200],
    ['/sandbox', 200],
    ['/puzzles', 200],
    ['/puzzles/hex8_2p_9aad35fe-868_56', 200],
    ['/puzzles/missing.json', 404],
    ['/puzzles/hex8_2p_chain_capture.json', 200],
    ['/lobby', 200],
    ['/game/offline', 200],
    ['/manifest.webmanifest', 200],
    ['/sw.js', 200],
    ['/api/no-such-endpoint', 404],
    ['/assets/stale-chunk.js', 404],
    ['/scenarios/vectors/no-such-file.json', 404],
    ['/stats.html', 404],
  ] as const) {
    const response = await read(path);
    if (response.status !== expected)
      failures.push(path + ' returned ' + response.status + ', expected ' + expected);
    await response.body?.cancel();
  }
  const denied = await read('/sandbox', 'https://unlisted.invalid');
  if (denied.status !== 403 || denied.headers.has('access-control-allow-origin'))
    failures.push('Unlisted origin returned ' + denied.status);
  await denied.body?.cancel();
  assert.deepEqual(failures, []);
  process.stdout.write(
    'Health, deep links, missing assets, origin denial and PWA resources passed\n'
  );
}
void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
