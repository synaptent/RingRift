/**
 * npm run build, then node --import tsx scripts/verify-hosted-outage.ts
 * NODE_ENV=test. Requires an isolated migrated loopback ringrift_test_* DB,
 * dedicated loopback Redis and a local CPU AI service. Leaves synthetic rows.
 * Only restarts its own Node child. The AI outage is injected in its private
 * loopback connection, without stopping or reconfiguring the upstream service.
 * With --full-games instead, play hex8 D3 and square8 D2 through completion,
 * restarting the private host in each game. Add --square8-d7 for the slow search.
 * Use only a dedicated local test service. These games are unrated.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer, request, type Server } from 'node:http';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { chromium, expect, type Page } from '@playwright/test';
import type { GameStateUpdateMessage } from '../src/shared/types/websocket';

const ip = '127.0.0.1';
const random = () => randomBytes(32).toString('hex');
async function listen(server: Server) {
  server.listen(0, ip);
  await once(server, 'listening');
  const address = server.address();
  assert(address && typeof address !== 'string');
  return 'http://' + ip + ':' + address.port;
}
async function close(server: Server) {
  const closed = once(server, 'close');
  server.close();
  server.closeAllConnections();
  await closed;
}
function services() {
  assert.equal(process.env.NODE_ENV, 'test');
  const { DATABASE_URL, REDIS_URL, AI_SERVICE_URL } = process.env;
  assert(DATABASE_URL && REDIS_URL && AI_SERVICE_URL);
  const db = new URL(DATABASE_URL);
  assert(db.protocol === 'postgresql:' || db.protocol === 'postgres:');
  assert(db.hostname === ip && /^\/ringrift_test_\w+$/.test(db.pathname) && !db.search && !db.hash);
  const redis = new URL(REDIS_URL);
  assert(
    redis.protocol === 'redis:' &&
      redis.hostname === ip &&
      redis.port &&
      (redis.pathname === '' || redis.pathname === '/') &&
      !redis.search &&
      !redis.hash,
    'Dedicated loopback Redis required'
  );
  assert(/^http:\/\/127\.0\.0\.1:\d+\/?$/.test(AI_SERVICE_URL));
  const upstream = new URL(AI_SERVICE_URL);
  let blocked = false,
    attempts = 0,
    completed = 0,
    choiceCalls = 0,
    failedCalls = 0;
  let inspectMove: ((move: Record<string, unknown>) => void) | undefined;
  const proxy = createServer((req, res) => {
    const path = req.url ?? '/';
    const move = path === '/ai/move';
    const choice = path.startsWith('/ai/choice/');
    if (choice) choiceCalls++;
    if (blocked || !/^\/(?:ai\/|internal\/ladder\/health|health)/.test(path)) {
      if (move) attempts++;
      req.resume();
      res.writeHead(503).end();
      return;
    }
    const forward = request(
      {
        hostname: ip,
        port: upstream.port,
        path,
        method: req.method,
        headers: { 'Content-Type': 'application/json' },
      },
      (response) => {
        if (move && response.statusCode === 200) completed++;
        if ((move || choice) && response.statusCode !== 200) failedCalls++;
        if (move && inspectMove && response.statusCode === 200) {
          // Observe the same bytes received by the host. Never retain bodies or
          // credentials in the diagnostic output.
          const inspect = inspectMove;
          let json = '';
          response.on('data', (chunk: Buffer) => {
            if (json.length <= 1_048_576) json += chunk.toString();
          });
          response.once('end', () => {
            try {
              inspect(JSON.parse(json));
            } catch {
              failedCalls++;
            }
          });
        }
        res.writeHead(response.statusCode ?? 502, { 'content-type': 'application/json' });
        response.on('error', () => res.destroy()).pipe(res);
      }
    );
    forward.on('error', () => {
      if (move || choice) failedCalls++;
      res.destroy();
    });
    res.on('close', () => forward.destroy());
    req.pipe(forward);
  });
  return {
    DATABASE_URL,
    REDIS_URL,
    proxy,
    outage: (value: boolean) => {
      blocked = value;
    },
    attempts: () => attempts,
    completed: () => completed,
    observeMoves: (check: (reply: Record<string, unknown>) => void) => {
      inspectMove = check;
    },
    choiceCalls: () => choiceCalls,
    failedCalls: () => failedCalls,
  };
}

async function application(svc: ReturnType<typeof services>, cwd: string) {
  const spare = createServer();
  const origin = await listen(spare);
  await close(spare);
  const env = {
    NODE_ENV: 'production',
    HOST: ip,
    PORT: new URL(origin).port,
    ENABLE_METRICS: 'false',
    EMAIL_PROVIDER: 'mock',
    // Repeated checks share the test Redis and loopback address.
    RATE_LIMIT_AUTH_REGISTER_POINTS: '24',
    CLIENT_URL: origin,
    ALLOWED_ORIGINS: origin,
    CORS_ORIGIN: origin,
    JWT_SECRET: random(),
    JWT_REFRESH_SECRET: random(),
    DATABASE_URL: svc.DATABASE_URL,
    REDIS_URL: svc.REDIS_URL,
    AI_SERVICE_URL: await listen(svc.proxy),
  };
  let child: ReturnType<typeof spawn> | undefined;
  async function start() {
    assert(!child);
    child = spawn(process.execPath, [resolve('dist/server/server/index.js')], {
      env,
      cwd,
      stdio: 'ignore',
    });
    await expect
      .poll(
        async () => {
          if (child?.exitCode !== null) throw Error('Compiled test server exited during startup');
          return fetch(origin + '/health', { signal: AbortSignal.timeout(1000) }).then(
            (r) => r.ok,
            () => false
          );
        },
        { timeout: 20000 }
      )
      .toBe(true);
  }
  async function stop() {
    const proc = child;
    if (!proc) return;
    child = undefined;
    assert.equal(proc.exitCode, null, 'Compiled test server exited early');
    const exit = once(proc, 'exit');
    proc.kill('SIGINT');
    const timer = setTimeout(() => proc.kill('SIGKILL'), 12000);
    try {
      assert.deepEqual(await exit, [0, null], 'Server did not shut down cleanly');
    } finally {
      clearTimeout(timer);
    }
  }
  return { origin, start, stop };
}

async function exercise(
  page: Page,
  svc: ReturnType<typeof services>,
  app: Awaited<ReturnType<typeof application>>,
  local: boolean
) {
  const board = local ? 'hex8' : 'square8';
  const slug = random().slice(0, 10),
    password = 'Rr1!' + random().slice(0, 20);
  const user = await page.request.post(app.origin + '/api/auth/register', {
    data: {
      username: 'user' + slug,
      email: slug + '@example.invalid',
      password,
      confirmPassword: password,
    },
  });
  assert(user.ok(), 'Disposable account registration failed (' + user.status() + ')');
  assert.equal((await page.goto(app.origin + '/login'))?.status(), 200, 'Login page unavailable');
  await page.evaluate(
    (token: string) => {
      localStorage.setItem('token', token);
      localStorage.setItem(
        'ringrift_onboarding',
        JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
      );
    },
    (await user.json()).data.accessToken
  );
  const frames: GameStateUpdateMessage['data'][] = [];
  page.on('websocket', (socket) =>
    socket.on('framereceived', ({ payload }) => {
      if (typeof payload === 'string' && payload.startsWith('42["game_state",')) {
        frames.push((JSON.parse(payload.slice(2))[1] as GameStateUpdateMessage).data);
      }
    })
  );
  const current = () => frames.at(-1);
  const offer = () => current()?.meta?.aiFallback;
  const clocks = () => current()?.gameState.players.map((p) => p.timeRemaining);
  const moves = () => current()?.gameState.moveHistory ?? [];
  const button = (name: RegExp) => page.getByRole('button', { name }).first();
  const retry = button(/Retry level 2/);
  const field = page.getByTestId('board-view');
  assert.equal((await page.goto(app.origin + '/lobby'))?.status(), 200, 'Lobby page unavailable');
  await button(/\+ Create Game/).click();
  await page.getByLabel('Play vs AI', { exact: true }).check();
  await page.locator('#create-boardType').selectOption(board);
  await page.locator('#create-aiDifficulty').selectOption('2');
  await page.getByLabel(/Private \(not/).check();
  await button(/^Create Game$/).press('Enter');
  await expect(field).toBeVisible({ timeout: 20000 });
  await expect.poll(() => current()?.validMoves.length).toBeGreaterThan(0);
  const cell = (x: number, y: number) =>
    field.locator('button[data-x="' + x + '"][data-y="' + y + '"]').first();
  const center = local ? 0 : 3;
  await cell(center, center).click();
  await expect(page.getByTestId('placement-preview')).toBeVisible();
  const attempts = svc.attempts(),
    completed = svc.completed();
  svc.outage(true);
  await cell(center + 1, center).click();
  await expect(retry).toBeVisible({ timeout: 42000 });
  assert(svc.attempts() > attempts, 'No failed service move observed');
  const saved = offer(),
    prefix = moves(),
    time = clocks();
  assert(saved?.offerId && saved.aiTier === 2 && saved.playerNumber === 2);
  assert.equal(prefix.length, 4);
  assert.equal(time?.[1], 600000);
  await expect(page.getByTestId('ai-think-time-progress')).toHaveCount(0);
  async function recover(from: number) {
    await expect.poll(() => frames.length, { timeout: 25000 }).toBeGreaterThan(from);
    await expect(retry).toBeVisible({ timeout: 20000 });
    assert.equal(offer()?.offerId, saved?.offerId);
    assert.deepEqual(moves(), prefix);
    assert.deepEqual(clocks(), time);
  }
  const n = frames.length;
  await app.stop();
  await app.start();
  await recover(n);
  const m = frames.length;
  await page.reload();
  await recover(m);
  // A second failure must issue a new choice without replaying any move or
  // implicitly authorizing the substitute. A second host tab observes both.
  const other = await page.context().newPage();
  await other.goto(page.url());
  const otherRetry = other.getByRole('button', { name: /Retry level 2/ }).first();
  await expect(otherRetry).toBeVisible({ timeout: 10000 });
  await otherRetry.press('Enter');
  await expect
    .poll(() => Boolean(offer()?.offerId && offer()?.offerId !== saved?.offerId), {
      timeout: 42000,
    })
    .toBe(true);
  assert.deepEqual(moves(), prefix);
  assert.deepEqual(clocks(), time);
  assert.equal(offer()?.aiTier, 2);
  await expect(retry).toBeEnabled();
  await expect(otherRetry).toBeEnabled();
  svc.outage(false);
  await (local ? button(/Switch to weaker/) : retry).press('Enter');
  await expect.poll(() => current()?.gameState.currentPlayer, { timeout: 30000 }).toBe(1);
  for (const tab of [page, other]) {
    await expect(tab.getByTestId('hosted-turn-owner')).toHaveText('Your turn');
    await expect(tab.getByRole('button', { name: /Retry level 2/ })).toHaveCount(0);
  }
  await other.close();
  assert.equal(offer()?.offerId, undefined);
  assert.equal(moves().filter((mv) => mv.player === 2 && mv.type === 'place_ring').length, 1);
  const player = current()?.gameState.players[1];
  assert(player && player.username.toLowerCase().includes('weaker') === local);
  assert.equal(player.aiProfile?.mode === 'local_heuristic', local);
  assert.equal(svc.completed() > completed, !local);
  assert.equal(clocks()?.[1], 600000);
  process.stdout.write(
    JSON.stringify({
      board,
      reconnected: true,
      reloaded: true,
      secondOffer: true,
      tabs: 2,
      consent: local ? 'local' : 'retry',
      prefix: prefix.length,
      after: moves().length,
      serviceMoves: svc.completed() - completed,
    }) + '\n'
  );
}

async function main() {
  const svc = services();
  const cwd = await mkdtemp(join(tmpdir(), 'rr-outage-'));
  try {
    const app = await application(svc, cwd);
    try {
      await app.start();
      if (process.argv.includes('--full-games')) {
        const { verifyHostedPlay } = await import('./hostedGameProbe');
        await verifyHostedPlay(app, svc, 'hex8', 3);
        await verifyHostedPlay(app, svc, 'square8', process.argv.includes('--square8-d7') ? 7 : 2);
        return;
      }
      const browser = await chromium.launch(
        process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {}
      );
      try {
        for (const local of [false, true]) {
          const context = await browser.newContext({
            viewport: { width: local ? 375 : 1280, height: 820 },
          });
          try {
            const page = await context.newPage();
            await exercise(page, svc, app, local);
          } finally {
            await context.close();
          }
        }
      } finally {
        await browser.close();
      }
    } finally {
      await app.stop();
    }
  } finally {
    if (svc.proxy.listening) await close(svc.proxy);
    await rm(cwd, { recursive: true, force: true });
  }
}
void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
