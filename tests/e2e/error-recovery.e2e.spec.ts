import { test, expect, type Page, type WebSocketRoute } from '@playwright/test';
import {
  generateTestUser,
  registerUser,
  loginUser,
  registerAndLogin,
  createGame,
  createFixtureGame,
  waitForGameReady,
} from './helpers/test-utils';
import { LoginPage, RegisterPage, GamePage } from './pages';

/**
 * E2E Test Suite: Error Recovery
 * ============================================================================
 *
 * This suite tests error recovery scenarios:
 * - Network disconnection and reconnection
 * - WebSocket disconnection during gameplay
 * - API error responses (4xx/5xx)
 * - Session expiry and auth token invalidation
 * - Rate limiting responses
 * - Form validation errors
 *
 * INFRASTRUCTURE REQUIREMENTS:
 * - PostgreSQL running (for user persistence)
 * - Redis running (for session management)
 * - Dev server running on http://localhost:5173
 *
 * These tests use Playwright's network interception capabilities to simulate
 * various error conditions without requiring backend modifications.
 *
 * RUN COMMAND: npm run test:e2e -- error-recovery.e2e.spec.ts
 */

test.describe('Error Recovery - Network Failures', () => {
  test.setTimeout(120_000);

  test('handles temporary network disconnection gracefully', async ({ page, context }) => {
    // Register and login a user
    await registerAndLogin(page);

    // Navigate to lobby
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();
    await page.waitForURL('**/lobby', { timeout: 15_000 });
    await expect(page.getByRole('heading', { name: /Game Lobby/i })).toBeVisible({
      timeout: 10_000,
    });

    // Simulate network failure
    await context.setOffline(true);

    // Attempt to refresh games list (should fail gracefully)
    const refreshButton = page.locator('button').filter({ hasText: /refresh/i });
    if (await refreshButton.isVisible()) {
      await refreshButton.click();
    }

    // Wait a moment for the error state to appear
    await page.waitForTimeout(2000);

    // Verify the page doesn't crash - should still show lobby structure
    await expect(page.getByRole('heading', { name: /Game Lobby/i })).toBeVisible();

    // Restore network
    await context.setOffline(false);

    // Wait for potential reconnection
    await page.waitForTimeout(3000);

    // Verify page is still functional after network restore
    await expect(page.getByRole('heading', { name: /Game Lobby/i })).toBeVisible();
  });

  test('recovers page functionality after network restore', async ({ page, context }) => {
    const loginPage = new LoginPage(page);
    await loginPage.goto();
    await loginPage.waitForReady();

    // Go offline before attempting login
    await context.setOffline(true);

    // Attempt login (should fail/hang)
    const user = generateTestUser();
    await loginPage.fillEmail(user.email);
    await loginPage.fillPassword(user.password);
    await loginPage.clickLogin();

    // Wait a moment
    await page.waitForTimeout(2000);

    // Restore network
    await context.setOffline(false);

    // Wait for potential error state
    await page.waitForTimeout(3000);

    // Page should still be usable after the transient failure. The login
    // heading is the stable recovery surface; an alert may also be present.
    await expect(page.getByRole('heading', { name: 'Sign in', exact: true })).toBeVisible({
      timeout: 10_000,
    });
  });
});

test.describe('Error Recovery - WebSocket Disconnection', () => {
  test.setTimeout(120_000);

  // Install before navigation so the test controls the actual Socket.IO
  // transport, including its HTTP fallback, without changing the app.
  async function interceptGameConnection(page: Page) {
    let offline = false;
    let socket: WebSocketRoute | undefined;
    await page.route('**/socket.io/**', (route) =>
      offline ? route.abort('connectionfailed') : route.continue()
    );
    await page.routeWebSocket(/\/socket\.io\//, (route) => {
      if (offline) return route.close({ code: 4000 });
      route.connectToServer();
      socket = route;
    });
    return {
      async disconnect() {
        if (!socket) throw new Error('No game socket was opened');
        offline = true;
        await socket.close({ code: 4000, reason: 'E2E connection loss' });
      },
      restore() {
        offline = false;
      },
    };
  }

  test('handles WebSocket connection loss during game view', async ({ page }) => {
    const network = await interceptGameConnection(page);
    await registerAndLogin(page);
    await createGame(page);
    await waitForGameReady(page);
    const gamePage = new GamePage(page);
    await gamePage.assertConnected();
    await network.disconnect();
    await expect(gamePage.connectionStatus).not.toContainText('Connection: Connected');
    await expect(gamePage.boardView).toBeVisible();
    network.restore();
    await gamePage.assertConnected();
    await expect(gamePage.boardView).toBeVisible();
  });

  test('shows reconnecting state on WebSocket disconnect', async ({ page }) => {
    const network = await interceptGameConnection(page);
    await registerAndLogin(page);
    await createGame(page);
    await waitForGameReady(page);
    const gamePage = new GamePage(page);
    await gamePage.assertConnected();
    await network.disconnect();
    await expect(gamePage.connectionStatus).toContainText(/reconnecting|disconnected/i);
    network.restore();
    await gamePage.assertConnected();
  });

  test('reconnects after decision timeout and shows auto-resolved outcome in HUD', async ({
    page,
    browser,
  }) => {
    const network = await interceptGameConnection(page);
    const shortTimeoutMs = 6_000;

    // 1) Register and obtain an authenticated session.
    await registerAndLogin(page);

    // 2) Register the required opponent and create a valid two-player backend
    //    fixture in line_processing via the authenticated test helper.
    const opponentContext = await browser.newContext();
    const opponentPage = await opponentContext.newPage();
    const opponent = generateTestUser();
    try {
      await registerUser(opponentPage, opponent.username, opponent.email, opponent.password);
    } finally {
      await opponentContext.close();
    }
    const { gameId } = await createFixtureGame(page, {
      shortTimeoutMs,
      shortWarningBeforeMs: 2_000,
      scenario: 'line_processing',
      isRated: true,
      secondPlayerUsername: opponent.username,
    });

    // 3) Navigate to the game and wait for WebSocket connection.
    const gamePage = new GamePage(page);
    await gamePage.goto(gameId);
    await gamePage.waitForReady(30_000);

    // The canonical phase indicator is present before the timeout is
    // scheduled; a separate PlayerChoice banner is not required here.
    await gamePage.assertPhase('Line Formed!');

    // Stay offline through the decision deadline, within the reconnect
    // window. The move can be published after a further 30s payment choice.
    await network.disconnect();
    await expect(gamePage.connectionStatus).toContainText(/reconnecting|disconnected/i);
    await page.waitForTimeout(shortTimeoutMs + 1_000);
    network.restore();
    await gamePage.reloadAndWait();
    await expect(gamePage.recentMovesSection).toBeAttached({ timeout: 45_000 });
    await gamePage.assertMoveLogged(/processed \d+ lines?|line processing/i);
    await expect(gamePage.phaseIndicator).not.toContainText('Line Formed!');
    await expect(gamePage.phaseIndicator).toBeVisible();
  });
});

test.describe('Error Recovery - API Error Responses', () => {
  test.setTimeout(120_000);

  test('handles API 500 error responses gracefully', async ({ page, context }) => {
    // First register a user normally
    await registerAndLogin(page);

    // Navigate to lobby
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();
    await page.waitForURL('**/lobby', { timeout: 15_000 });

    // Intercept game API calls and return 500 error
    await page.route('**/api/games', (route) => {
      route.fulfill({
        status: 500,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'Internal server error' }),
      });
    });

    // Attempt to create a game (should show error)
    await page.getByRole('button', { name: /\+ Create Game/i }).click();
    await expect(page.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible({
      timeout: 5_000,
    });
    // Isolate creation errors from the opponent readiness request.
    await page.getByRole('checkbox', { name: 'Play vs AI' }).uncheck();
    await page.getByRole('button', { name: /^Create Game$/i }).click();

    // Wait for error state
    await page.waitForTimeout(3000);

    // The form remains usable and reports the backend failure.
    await expect(page.getByRole('alert')).toBeVisible({ timeout: 10_000 });

    // Remove the route to restore normal behavior
    await page.unroute('**/api/games');
  });

  test('handles API 400 bad request gracefully', async ({ page }) => {
    await registerAndLogin(page);

    // Navigate to lobby
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();
    await page.waitForURL('**/lobby', { timeout: 15_000 });

    // Intercept and return 400 error
    await page.route('**/api/games', (route) => {
      if (route.request().method() === 'POST') {
        route.fulfill({
          status: 400,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'Invalid game configuration' }),
        });
      } else {
        route.continue();
      }
    });

    // Attempt to create a game
    await page.getByRole('button', { name: /\+ Create Game/i }).click();
    await expect(page.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible({
      timeout: 5_000,
    });
    // Isolate creation errors from the opponent readiness request.
    await page.getByRole('checkbox', { name: 'Play vs AI' }).uncheck();
    await page.getByRole('button', { name: /^Create Game$/i }).click();

    // Wait for error handling
    await page.waitForTimeout(3000);

    await expect(page.getByRole('alert')).toBeVisible();
    await expect(page.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible();

    await page.unroute('**/api/games');
  });

  test('handles API 404 not found gracefully', async ({ page }) => {
    await registerAndLogin(page);

    // Try to navigate to a non-existent game
    await page.goto('/game/non-existent-game-id-12345');

    // Wait for error state
    await page.waitForTimeout(3000);

    // Should show error or redirect (not crash)
    await expect
      .poll(
        async () => {
          const errorVisible = await page.locator('text=/not found|error/i').first().isVisible();
          const safeRedirectVisible = await page
            .getByRole('heading', { name: /lobby|welcome/i })
            .first()
            .isVisible();
          return errorVisible || safeRedirectVisible;
        },
        { timeout: 15_000 }
      )
      .toBe(true);
  });
});

test.describe('Error Recovery - Session Expiry', () => {
  test.setTimeout(120_000);

  test('redirects to login on session expiry', async ({ page, context }) => {
    // Register and login
    await registerAndLogin(page);

    // Verify we're authenticated
    await expect(page.getByRole('button', { name: /sign out/i })).toBeVisible();

    // Authentication is bearer-token based, so expiring only cookies leaves
    // the real session intact. Remove both browser credential stores and force
    // a fresh protected-route evaluation.
    await context.clearCookies();
    await page.evaluate(() => localStorage.removeItem('token'));

    await page.goto('/lobby');

    await expect(page).toHaveURL(/\/login(?:\?|$)/, { timeout: 15_000 });
    await expect(page.getByRole('heading', { name: 'Sign in', exact: true })).toBeVisible();
  });

  test('handles expired token on API request', async ({ page, context }) => {
    await registerAndLogin(page);

    // Navigate to lobby first
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();
    await page.waitForURL('**/lobby', { timeout: 15_000 });

    // Intercept API to return 401 unauthorized
    await page.route('**/api/**', (route) => {
      route.fulfill({
        status: 401,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'Token expired' }),
      });
    });

    // Trigger an API call by trying to refresh or navigate
    await page.reload();

    // Wait for error handling
    await page.waitForTimeout(3000);

    // Should show login page or auth error
    await expect
      .poll(
        async () =>
          (await page.getByRole('heading', { name: 'Sign in', exact: true }).isVisible()) ||
          (await page.getByRole('alert').isVisible()),
        { timeout: 15_000 }
      )
      .toBe(true);

    await page.unroute('**/api/**');
  });
});

test.describe('Error Recovery - Rate Limiting', () => {
  test.setTimeout(120_000);

  test('handles rate limiting gracefully', async ({ page }) => {
    const loginPage = new LoginPage(page);
    await loginPage.goto();
    await loginPage.waitForReady();

    // Intercept login API and return 429
    await page.route('**/api/auth/login', (route) => {
      route.fulfill({
        status: 429,
        contentType: 'application/json',
        body: JSON.stringify({
          error: 'Too many requests',
          retryAfter: 60,
        }),
        headers: {
          'Retry-After': '60',
        },
      });
    });

    // Attempt login
    const user = generateTestUser();
    await loginPage.login(user.email, user.password);

    // Wait for error state
    await page.waitForTimeout(2000);

    // Should show rate limit error or general error (page shouldn't crash)
    await expect(page.getByRole('alert')).toBeVisible({ timeout: 10_000 });

    await page.unroute('**/api/auth/login');
  });

  test('handles rate limiting on game API calls', async ({ page }) => {
    await registerAndLogin(page);

    // Navigate to lobby
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();
    await page.waitForURL('**/lobby', { timeout: 15_000 });

    // Intercept games API with rate limit
    await page.route('**/api/games', (route) => {
      route.fulfill({
        status: 429,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'Rate limit exceeded. Please try again later.' }),
      });
    });

    // Try to create a game
    await page.getByRole('button', { name: /\+ Create Game/i }).click();
    await expect(page.getByRole('heading', { name: /Create Backend Game/i })).toBeVisible({
      timeout: 5_000,
    });
    // Isolate creation errors from the opponent readiness request.
    await page.getByRole('checkbox', { name: 'Play vs AI' }).uncheck();
    await page.getByRole('button', { name: /^Create Game$/i }).click();

    // Wait for error handling
    await page.waitForTimeout(3000);

    // Form should still be visible or error shown
    await expect(page.getByRole('alert')).toBeVisible({ timeout: 10_000 });

    await page.unroute('**/api/games');
  });
});

test.describe('Error Recovery - Form Validation', () => {
  test.setTimeout(90_000);

  test('shows validation errors for empty registration form', async ({ page }) => {
    const registerPage = new RegisterPage(page);
    await registerPage.goto();
    await registerPage.waitForReady();

    // Submit empty form
    await registerPage.clickCreateAccount();

    // Wait for validation
    await page.waitForTimeout(1000);

    // Should show validation errors or prevent submission
    // The form should still be visible (not navigated away)
    await expect(registerPage.heading).toBeVisible();
  });

  test('shows error for invalid email format during registration', async ({ page }) => {
    const registerPage = new RegisterPage(page);
    await registerPage.goto();
    await registerPage.waitForReady();

    // Fill with invalid email
    await registerPage.fillEmail('not-a-valid-email');
    await registerPage.fillUsername('testuser123');
    await registerPage.fillPassword('ValidPassword123!');
    await registerPage.fillConfirmPassword('ValidPassword123!');
    await registerPage.clickCreateAccount();

    // Wait for validation
    await page.waitForTimeout(2000);

    // Should show validation error or stay on form
    const formStillVisible = await registerPage.heading.isVisible();
    expect(formStillVisible).toBeTruthy();
  });

  test('shows error for password mismatch during registration', async ({ page }) => {
    const registerPage = new RegisterPage(page);
    await registerPage.goto();
    await registerPage.waitForReady();

    const user = generateTestUser();
    await registerPage.fillEmail(user.email);
    await registerPage.fillUsername(user.username);
    await registerPage.fillPassword('Password123!');
    await registerPage.fillConfirmPassword('DifferentPassword456!');
    await registerPage.clickCreateAccount();

    // Wait for validation
    await page.waitForTimeout(2000);

    // Should show error or stay on form
    await expect(registerPage.heading).toBeVisible({ timeout: 10_000 });
  });

  test('preserves form state after validation error', async ({ page }) => {
    const registerPage = new RegisterPage(page);
    await registerPage.goto();
    await registerPage.waitForReady();

    const user = generateTestUser();
    const invalidEmail = 'not-valid-email';

    // Fill form with invalid email
    await registerPage.fillEmail(invalidEmail);
    await registerPage.fillUsername(user.username);
    await registerPage.fillPassword(user.password);
    await registerPage.fillConfirmPassword(user.password);

    // Submit
    await registerPage.clickCreateAccount();

    // Wait for validation
    await page.waitForTimeout(2000);

    // Form should preserve username (email might be cleared based on HTML5 validation)
    const usernameValue = await page.getByLabel('Username').inputValue();
    expect(usernameValue).toBe(user.username);
  });

  test('shows error for short password during registration', async ({ page }) => {
    const registerPage = new RegisterPage(page);
    await registerPage.goto();
    await registerPage.waitForReady();

    const user = generateTestUser();
    await registerPage.fillEmail(user.email);
    await registerPage.fillUsername(user.username);
    await registerPage.fillPassword('short'); // Too short
    await registerPage.fillConfirmPassword('short');
    await registerPage.clickCreateAccount();

    // Wait for validation
    await page.waitForTimeout(2000);

    // Should show error or stay on form
    const formStillVisible = await registerPage.heading.isVisible();
    expect(formStillVisible).toBeTruthy();
  });
});

test.describe('Error Recovery - Page Reload', () => {
  test.setTimeout(120_000);

  test('game state persists after page reload', async ({ page }) => {
    await registerAndLogin(page);
    await createGame(page);
    await waitForGameReady(page);

    const gamePage = new GamePage(page);
    const gameId = gamePage.getGameId();
    expect(gameId).toBeTruthy();

    // Reload the page
    await page.reload();

    // Wait for game to reload
    await gamePage.waitForReady();

    // Verify we're still on the same game
    expect(gamePage.getGameId()).toBe(gameId);
    await expect(gamePage.boardView).toBeVisible();
  });

  test('handles reload during loading state', async ({ page }) => {
    await registerAndLogin(page);

    // Start navigating to lobby
    await page.getByRole('link', { name: 'Lobby', exact: true }).click();

    // Immediately reload (during potential loading state)
    await page.reload();

    // Wait for page to stabilize
    await page.waitForTimeout(3000);

    // Should end up on a valid page (not crashed)
    await expect
      .poll(
        async () =>
          (await page.getByRole('heading', { name: /Game Lobby/i }).isVisible()) ||
          (await page.getByRole('heading', { name: /Welcome/i }).isVisible()) ||
          (await page.getByRole('heading', { name: /Login/i }).isVisible()),
        { timeout: 15_000 }
      )
      .toBe(true);
  });
});
