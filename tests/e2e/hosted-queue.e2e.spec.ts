import { expect, test, type Page } from '@playwright/test';
import { generateTestUser } from './helpers/test-utils';

async function enterLobby(page: Page) {
  const user = generateTestUser();
  const result = await page.request.post('/api/auth/register', {
    data: { ...user, confirmPassword: user.password },
  });
  expect(result.ok(), 'register a disposable player').toBeTruthy();
  const { data } = await result.json();
  await page.goto('/login');
  await page.evaluate((token: string) => {
    localStorage.setItem('token', token);
    localStorage.setItem(
      'ringrift_onboarding',
      JSON.stringify({ hasSeenWelcome: true, hasCompletedFirstGame: true, gamesPlayed: 1 })
    );
  }, data.accessToken);
  await page.goto('/lobby');
  await expect(page.getByRole('heading', { name: /Game Lobby/ })).toBeVisible();
  return { username: user.username, headers: { Authorization: 'Bearer ' + data.accessToken } };
}

async function find(page: Page, board: string) {
  await page.getByRole('button', { name: 'Find Match', exact: true }).press('Enter');
  await expect(page.getByText(/similar skill for a rated game/)).toBeVisible();
  await page.locator('#matchmaking-board').selectOption(board);
  await page.getByRole('button', { name: 'Start Searching' }).press('Enter');
}

async function checkWidth(page: Page) {
  await expect
    .poll(() =>
      page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth
      )
    )
    .toBeLessThanOrEqual(0);
}

async function checkCells(page: Page, count: number) {
  const board = page.getByTestId('board-view');
  await expect(board).toBeVisible();
  const cells = board.locator('button[data-x][data-y]');
  await expect(cells).toHaveCount(count);
  await checkWidth(page);
  // A hidden overflow can pass the page width check while concealing the last ranks.
  await expect
    .poll(() =>
      cells.evaluateAll((items) => {
        const clip = items[0]
          .closest('[data-testid="board-view"]')!
          .parentElement!.parentElement!.getBoundingClientRect();
        return items.every((item) => {
          const r = item.getBoundingClientRect();
          return (
            r.width > 0 &&
            r.left >= clip.left - 1 &&
            r.right <= clip.right + 1 &&
            r.top >= clip.top - 1 &&
            r.bottom <= clip.bottom + 1
          );
        });
      })
    )
    .toBe(true);
}

async function checkPlacementPreview(a: Page, b: Page, boardName: string) {
  for (const seat of [1, 2]) await expect(a.getByTestId(`player-clock-${seat}`)).toBeVisible();
  const guideOf = (page: Page) => page.getByTestId('turn-guide');
  const actor = (await guideOf(a).textContent())?.startsWith('Your turn') ? a : b;
  const guide = guideOf(actor);
  await expect(guide).toContainText('Your turn');
  await expect(guideOf(actor === a ? b : a)).toContainText('Waiting for');
  const board = actor.getByTestId('board-view');
  const cell =
    boardName === 'hex8'
      ? board.locator('[data-x="0"][data-y="0"]')
      : board.locator('[data-x="3"][data-y="3"]');
  const takeBack = guide.getByRole('button', { name: 'Take it back' });
  const startCount = await board.locator('button[aria-label*="valid move" i]').count();
  await cell.click();
  await expect(guide).toContainText('Now move 1 or more spaces');
  await cell.press('Escape');
  await expect(takeBack).toBeHidden();
  await expect(board.locator('button[aria-label*="valid move" i]')).toHaveCount(startCount);
  await cell.click();
  await actor.getByTestId('board-controls-button').press('Enter');
  await expect(actor.getByTestId('board-controls-basic-section')).toBeVisible();
  await actor.keyboard.press('Escape');
  await expect(takeBack).toBeVisible();
  await takeBack.press('Enter');
  await expect(takeBack).toBeHidden();
  for (const page of [a, b])
    await expect(page.getByTestId('game-hud')).toHaveAttribute('data-moves', '0');
  await cell.click();
  await guide.getByRole('button', { name: '2', exact: true }).press('Enter');
  await expect(guide).toContainText('Now move 2 or more spaces');
  await board.locator('.valid-move-cell').first().click();
  await expect(guide).toContainText('Waiting for');
  for (const page of [a, b])
    await expect(page.getByTestId('game-hud')).not.toHaveAttribute('data-moves', '0');
}

test('keyboard search survives closing a second tab and pairs two players on a usable board', async ({
  browser,
  baseURL,
}) => {
  test.setTimeout(120_000);
  test.skip(
    !baseURL || !['localhost', '127.0.0.1', '[::1]'].includes(new URL(baseURL).hostname),
    'Requires an isolated local matchmaking queue'
  );
  if (!baseURL) return;
  const a = await (
    await browser.newContext({ baseURL, viewport: { width: 375, height: 810 } })
  ).newPage();
  const b = await browser.newPage({ baseURL, viewport: { width: 1240, height: 810 } });
  try {
    await enterLobby(a);
    await enterLobby(b);
    await checkWidth(a);
    const waiting = a.getByRole('status').filter({ hasText: 'Finding Opponent' });
    await find(a, 'hex8');
    await expect(waiting).toBeVisible();
    await checkWidth(a);
    await waiting.getByRole('button', { name: 'Cancel' }).press('Enter');
    await expect(waiting).toBeHidden();

    for (const [board, count] of [
      ['hex8', 61],
      ['square8', 64],
      ['square19', 361],
      ['hexagonal', 469],
    ] as const) {
      await find(a, board);
      await expect(waiting).toBeVisible();
      const otherTab = await a.context().newPage();
      await otherTab.goto('/lobby');
      await expect(otherTab.getByRole('button', { name: 'Find Match', exact: true })).toBeVisible();
      await otherTab.close();
      await find(b, board);
      await a.waitForURL('**/game/*', { timeout: 20000 });
      await b.waitForURL('**/game/*', { timeout: 20000 });
      expect(a.url()).toEqual(b.url());
      await checkCells(b, count);
      for (const width of [375, 320, 640, 768, 1024]) {
        await a.setViewportSize({ width, height: 810 });
        await checkCells(a, count);
      }
      await a.setViewportSize({ width: 375, height: 810 });
      if (board === 'square8' || board === 'hex8') await checkPlacementPreview(a, b, board);
      const token = await a.evaluate(() => localStorage.getItem('token'));
      const leave = await a.request.post(
        '/api/games/' + new URL(a.url()).pathname.split('/').pop() + '/leave',
        { headers: { Authorization: 'Bearer ' + token } }
      );
      expect(leave.ok()).toBeTruthy();
      for (const page of [a, b]) await page.goto('/lobby');
    }
  } finally {
    await a.context().close();
    await b.context().close();
  }
});

test('delayed lobby cancellation never resigns a game that just started', async ({
  browser,
  baseURL,
}) => {
  test.skip(
    !baseURL || !['localhost', '127.0.0.1', '[::1]'].includes(new URL(baseURL).hostname),
    'Requires isolated local accounts and games'
  );
  if (!baseURL) return;
  const host = await browser.newPage({ baseURL, viewport: { width: 375, height: 810 } });
  const guest = await browser.newPage({ baseURL });
  let release!: () => void;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  try {
    const subscribed = new Promise<void>((resolve) => {
      host.on('websocket', (socket) =>
        socket.on('framesent', ({ payload }) => {
          if (String(payload).includes('lobby:subscribe')) resolve();
        })
      );
    });
    const a = await enterLobby(host);
    const b = await enterLobby(guest);
    await subscribed;
    const created = await host.request.post('/api/games', {
      headers: a.headers,
      data: {
        boardType: 'hex8',
        maxPlayers: 2,
        isRated: false,
        isPrivate: false,
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      },
    });
    expect(created.ok()).toBeTruthy();
    const {
      data: { game },
    } = await created.json();
    expect(game.isRated).toBe(false);
    const path = '/api/games/' + game.id;
    await expect(
      host.getByRole('heading', { name: a.username + "'s Game", exact: true })
    ).toBeVisible();
    await host.route('**' + path + '/leave', async (route) => {
      await held;
      await route.continue();
    });
    const intent = host.waitForRequest((req) => req.url().endsWith(path + '/leave'));
    const response = host.waitForResponse((res) => res.url().endsWith(path + '/leave'));
    await host.getByRole('button', { name: 'Cancel', exact: true }).press('Enter');
    expect((await intent).postDataJSON()).toEqual({ expectedStatus: 'waiting' });
    expect((await guest.request.post(path + '/join', { headers: b.headers })).ok()).toBeTruthy();
    await guest.goto('/game/' + game.id);
    await expect(guest.getByTestId('board-view')).toBeVisible();
    release();
    expect((await response).status()).toBe(409);
    await expect(host.getByText('This game has started. You are still playing.')).toBeVisible();
    const live = await host.request.get(path, { headers: a.headers });
    expect((await live.json()).data.game).toMatchObject({ status: 'active', winnerId: null });
    await expect(host.getByRole('button', { name: 'Resume game' })).toBeVisible();
    // Only a subsequent, explicitly active request can resign.
    await host.unroute('**' + path + '/leave');
    const resignation = await host.request.post(path + '/leave', {
      headers: a.headers,
      data: { expectedStatus: 'active' },
    });
    expect(resignation.ok()).toBeTruthy();
    const finished = await host.request.get(path, { headers: a.headers });
    expect((await finished.json()).data.game).toMatchObject({
      status: 'completed',
      outcome: 'resignation',
    });
    await expect(host.getByRole('button', { name: 'Resume game' })).toHaveCount(0);
  } finally {
    release();
    await host.context().close();
    await guest.context().close();
  }
});

test('a private invitation survives host transfer and only offers moves when full', async ({
  browser,
  baseURL,
}) => {
  test.skip(
    !baseURL || !['localhost', '127.0.0.1', '[::1]'].includes(new URL(baseURL).hostname),
    'Requires isolated local accounts and games'
  );
  if (!baseURL) return;
  const host = await browser.newPage({ baseURL, viewport: { width: 375, height: 810 } });
  const guest = await (
    await browser.newContext({ baseURL, viewport: { width: 320, height: 810 } })
  ).newPage();
  const last = await browser.newPage({ baseURL });
  try {
    const a = await enterLobby(host);
    const b = await enterLobby(guest);
    const created = await host.request.post('/api/games', {
      headers: a.headers,
      data: {
        boardType: 'hex8',
        maxPlayers: 3,
        isPrivate: true,
        isRated: false,
        timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      },
    });
    expect(created.ok()).toBeTruthy();
    const {
      data: { game },
    } = await created.json();
    const invite = '/join/' + game.inviteCode;
    const waitingMoves: number[] = [];
    for (const page of [host, guest]) {
      page.on('websocket', (socket) =>
        socket.on('framereceived', ({ payload }) => {
          const message = String(payload);
          if (!message.startsWith('42["game_state",')) return;
          const [, update] = JSON.parse(message.slice(2));
          if (update.data.gameId === game.id && update.data.gameState.gameStatus === 'waiting') {
            waitingMoves.push(update.data.validMoves.length);
          }
        })
      );
    }
    const room = host.getByTestId('waiting-room');
    const guestRoom = guest.getByTestId('waiting-room');
    await host.goto('/game/' + game.id);
    await expect(room).toContainText('1 of 3 seats filled');
    await expect(room).toContainText(invite);
    await expect(host.getByTestId('board-view')).toHaveCount(0);
    await expect(host.getByText(/your turn/i)).toHaveCount(0);
    await checkWidth(host);
    await guest.goto(invite);
    await expect(guestRoom).toContainText('2 of 3 seats filled');
    await expect(guestRoom).not.toContainText(invite);
    await expect(room).toContainText(b.username);
    const roster = await guest.context().newPage();
    await roster.goto('/lobby');
    const copy = roster.getByRole('button', { name: 'Copy the invite link' });
    await expect(roster.getByRole('button', { name: 'Return to game' })).toBeVisible();
    await expect(copy).toHaveCount(0);
    await room.getByRole('button', { name: 'Leave game' }).press('Enter');
    await expect(host).toHaveURL(/\/lobby$/);
    await expect(guestRoom).toContainText(invite);
    await expect(copy).toBeVisible();
    await guest.reload();
    await expect(guestRoom).toContainText(invite);
    await expect(guestRoom).not.toContainText(a.username);
    await checkWidth(guest);
    await guestRoom.getByRole('link', { name: 'Back to lobby' }).click();
    await guest.getByRole('button', { name: 'Return to game' }).click();
    await expect(guestRoom).toContainText(invite);
    await host.goto(invite);
    await expect(room).toContainText('2 of 3 seats filled');
    // A new player follows the same invitation without an account.
    await last.goto(invite);
    const newUser = generateTestUser();
    await last.getByRole('link', { name: 'Create an account', exact: true }).click();
    // The URL can change before React replaces the login form. Both forms
    // have #email, so target the one containing the registration controls.
    const registration = last.locator('form').filter({ has: last.locator('#confirmPassword') });
    await registration.locator('#email').fill(newUser.email);
    await registration.locator('#username').fill(newUser.username);
    await registration.locator('#password').fill(newUser.password);
    await registration.locator('#confirmPassword').fill(newUser.password);
    await registration.getByRole('button', { name: 'Create account', exact: true }).click();
    await expect(last).toHaveURL(new URL('/game/' + game.id, baseURL).href);
    await expect(last.getByTestId('board-view')).toBeVisible();
    await expect(guestRoom).toHaveCount(0);
    await expect(guest.getByTestId('board-view')).toBeVisible();
    await expect(guest.getByTestId('turn-guide')).toContainText('Your turn');
    await expect(
      guest.getByTestId('board-view').locator('button[aria-label*="valid move" i]').first()
    ).toBeVisible();
    await expect(copy).toHaveCount(0);
    await checkWidth(roster);
    await roster.getByRole('button', { name: 'Resume game' }).click();
    await expect(roster).toHaveURL(new URL('/game/' + game.id, baseURL).href);
    await expect(roster.getByTestId('board-view')).toBeVisible();
    expect(waitingMoves.length).toBeGreaterThanOrEqual(5);
    expect(new Set(waitingMoves)).toEqual(new Set([0]));
  } finally {
    await host.context().close();
    await guest.context().close();
    await last.context().close();
  }
});
