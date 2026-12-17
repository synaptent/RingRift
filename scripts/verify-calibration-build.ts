/**
 * Exercise a real Vite output with a simulated lobby and no external service.
 * node --import tsx scripts/verify-calibration-build.ts dist/client on
 * Append --split for a build with VITE_API_URL=http://127.0.0.1:51662/rr/api/
 * Optional --inventory <file> checks the mobile level list against captured ladder
 * health (tiers) or check_playable_ladder.py (selections) before calibration.
 * Rebuild with VITE_DIFFICULTY_CALIBRATION_TELEMETRY_ENABLED=false for "off".
 */
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { resolve, join } from 'node:path';
import { chromium, expect } from '@playwright/test';

async function main() {
  const [directory, flag] = process.argv.slice(2);
  assert(
    directory && (flag === 'off' || flag === 'on'),
    'Supply the built client directory and on/off'
  );
  const root = resolve(directory);
  const origin = 'http://127.0.0.1:51661';
  const split = process.argv.includes('--split');
  const index = process.argv.indexOf('--inventory');
  const report = index === -1 ? null : JSON.parse(readFileSync(process.argv[index + 1]!, 'utf8'));
  const rows: {
    board_type: string;
    num_players: number;
    difficulty: number;
    availability: string;
    ai_type?: string;
    engine?: string;
    use_neural_net: boolean;
    think_time_ms?: number;
  }[] = report?.tiers ?? report?.selections ?? [];
  if (index !== -1) assert.equal(rows.length, 120);
  const inventory = rows.map((row) => ({ ...row, ai_type: row.ai_type ?? row.engine }));
  const queries: string[] = [];
  const apiOrigin = split ? 'http://127.0.0.1:51662' : origin;
  const apiPrefix = split ? '/rr/api' : '/api';
  const headers = {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Credentials': 'true',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Request-ID',
  };
  const browser = await chromium.launch(
    process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {}
  );
  try {
    const page = await browser.newPage({ serviceWorkers: 'block' });
    const events: unknown[] = [];
    const games: Record<string, unknown>[] = [];
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    const sockets: string[] = [];
    await page.routeWebSocket('**/*', (socket) => {
      sockets.push(new URL(socket.url()).host);
    });
    await page.route('**/*', async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      if (url.origin !== origin && url.origin !== apiOrigin) return route.abort();
      if (req.method() === 'OPTIONS') return route.fulfill({ status: 204, headers });
      const configured = url.origin === apiOrigin && url.pathname.startsWith(apiPrefix + '/');
      if (!configured && url.pathname.startsWith('/api/'))
        errors.push('wrong API host or path: ' + url.pathname);
      const path = configured ? '/api' + url.pathname.slice(apiPrefix.length) : url.pathname;
      if (path === '/lobby') return route.fulfill({ path: join(root, 'index.html') });
      if (/^\/assets\/[\w.-]+\.(?:js|css)$/.test(path))
        return route.fulfill({ path: join(root, path) });
      if (path === '/api/games/sandbox/ai/ladder/health' && !url.searchParams.has('difficulty')) {
        queries.push(url.search);
        const tiers = inventory.filter(
          (row) =>
            row.board_type === url.searchParams.get('boardType') &&
            row.num_players === Number(url.searchParams.get('numPlayers'))
        );
        return route.fulfill({ headers, json: { tiers } });
      }
      if (path === '/api/games/sandbox/ai/ladder/health')
        return route.fulfill({
          headers,
          json: {
            tiers: [
              { board_type: 'square8', num_players: 2, difficulty: 2, availability: 'available' },
            ],
          },
        });
      if (path === '/api/telemetry/difficulty-calibration') {
        events.push(req.postDataJSON());
        return route.fulfill({ status: 204, headers });
      }
      if (path === '/api/games' && req.method() === 'POST') games.push(req.postDataJSON());
      if (!path.startsWith('/api/')) return route.fulfill({ status: 404 });
      return route.fulfill({
        headers,
        json: {
          success: true,
          data: {
            user: { id: 'demo', username: 'Demo', rating: 1200 },
            game: { id: 'trial', boardType: 'square8', maxPlayers: 2 },
            games: [],
            pagination: { offset: 0, limit: 10, total: 0 },
          },
        },
      });
    });
    await page.addInitScript(() => {
      localStorage.setItem('token', 'demo');
      localStorage.setItem(
        'ringrift_onboarding',
        JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
      );
    });
    if (inventory.length) await page.setViewportSize({ width: 320, height: 760 });
    await page.goto(origin + '/lobby');
    const open = page.getByRole('button', { name: 'Check AI levels' });
    const table = page.getByRole('table', { name: /AI levels for/ });
    const close = page.getByRole('button', { name: 'Hide AI levels' });
    if (inventory.length) {
      const methods: Record<string, string> = {
        random: 'Random',
        heuristic: 'Heuristic',
        minimax: 'Minimax',
        descent: 'Descent',
        mcts: 'MCTS',
        gumbel_mcts: 'Gumbel MCTS',
      };
      const status: Record<string, string> = {
        available: 'Available',
        missing_checkpoint: 'Model missing',
        unverified: 'Check at start',
        unconfigured: 'Not configured',
        missing_profile: 'Unavailable',
        quarantined: 'Unavailable',
        checksum_mismatch: 'Unavailable',
        load_failed: 'Unavailable',
      };
      let checked = 0;
      for (const [board, label] of Object.entries({
        square8: 'Sq 8×8',
        hex8: 'Hex 8',
        square19: 'Sq 19×19',
        hexagonal: 'Hex 24',
      })) {
        await page
          .getByRole('button', { name: new RegExp(label) })
          .first()
          .click();
        for (let n = 2; n <= 4; n++) {
          await page.getByRole('button', { name: '1v' + (n - 1) + ' AI' }).click();
          await open.click();
          await expect(table).toBeVisible();
          const lines = await table.locator('tbody tr').allInnerTexts();
          assert.equal(lines.length, 10);
          for (const [i, line] of lines.entries()) {
            const row = inventory.find(
              (t) => t.board_type === board && t.num_players === n && t.difficulty === i + 1
            );
            assert(row && row.ai_type && methods[row.ai_type] && status[row.availability]);
            const expected = [
              'D' + row.difficulty,
              methods[row.ai_type] + (row.use_neural_net ? ' + network' : ''),
              status[row.availability],
            ];
            if (row.think_time_ms) expected[1] += ' ' + row.think_time_ms / 1000 + ' s';
            assert.equal(
              line.replace(/\s+/g, ' '),
              expected.join(' '),
              board + ' ' + n + 'p D' + row.difficulty
            );
            checked++;
          }
          const box = await table.boundingBox();
          assert(box && box.x >= 0 && box.x + box.width <= 321, JSON.stringify(box));
          assert.equal(queries.at(-1), '?boardType=' + board + '&numPlayers=' + n);
          await close.click();
        }
      }
      assert.equal(queries.length, 12);
      assert.equal(games.length, 0);
      process.stdout.write(JSON.stringify({ checked, requests: queries.length }) + '\n');
      await page.setViewportSize({ width: 1260, height: 800 });
    }
    await page
      .getByRole('button', { name: /\+ Create Game/ })
      .first()
      .click({ timeout: 5000 });
    await page.getByLabel('Play vs AI', { exact: true }).check({ timeout: 5000 });
    await page.getByLabel(/Contribute to AI difficulty calibration/).check({ timeout: 5000 });
    if (inventory.length) {
      await open.first().click();
      await expect(table.locator('tbody th')).toHaveText(['D2', 'D4', 'D6', 'D8']);
      await close.click();
    }
    await page.locator('#create-aiDifficulty').selectOption('2');
    await page.getByRole('button', { name: 'Create Game', exact: true }).press('Enter');
    await page.waitForURL('**/game/trial', { timeout: 5000 });
    assert.equal(games.length, 1);
    assert.equal(games[0].isCalibrationGame, true);
    assert.equal(games[0].calibrationDifficulty, 2);
    assert.equal(
      await page.evaluate(
        () =>
          JSON.parse(sessionStorage.getItem('rr_difficulty_calibration_game:trial') ?? '{}')
            .isCalibrationOptIn
      ),
      true
    );
    if (flag === 'on') await expect.poll(() => events.length).toBe(1);
    // All requests, including the simulated game screen, stay in this page.
    await page.waitForLoadState('networkidle', { timeout: 5000 });
    process.stdout.write(
      JSON.stringify({
        flag,
        split,
        sockets: sockets.length,
        games: games.length,
        events: events.length,
        errors: errors.length,
      }) + '\n'
    );
    assert.deepEqual(
      events,
      flag === 'on'
        ? [
            {
              type: 'difficulty_calibration_game_started',
              boardType: 'square8',
              numPlayers: 2,
              difficulty: 2,
              isCalibrationOptIn: true,
            },
          ]
        : []
    );
    assert.deepEqual(errors, []);
    assert(
      sockets.length > 0 && sockets.every((host) => host === new URL(apiOrigin).host),
      'Wrong socket origin'
    );
  } finally {
    await browser.close();
  }
}
void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
