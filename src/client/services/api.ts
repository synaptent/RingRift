import type { PlayerRecordInfo } from '../../shared/types/gameRecord';
import axios from 'axios';
import { UpdateProfileRequest, User } from '../../shared/types/user';
import {
  Game,
  CreateGameRequest,
  BoardType,
  GameStatus,
  GameResult,
  RulesOptions,
  Move,
} from '../../shared/types/game';
import { isUnconfirmed } from '../utils/errorReporting';
import { configuredApiBase } from '../utils/apiBase';
import { AUTH_UNAUTHORIZED_EVENT } from '../utils/authEvents';
import { tokenAccount } from '../utils/tokenAccount';
import { isTerminalReplayStatus, readWithDeadline } from '../utils/replayRead';
import { hasMatchingJoinSeat, matchesCreatedGame } from '../utils/roomSeats';

/**
 * Response format for game history endpoint
 */
export interface GameHistoryMove {
  moveNumber: number;
  playerId: string;
  playerName: string;
  moveType: string;
  moveData: Record<string, unknown>;
  timestamp: string;
  /**
   * Present when the move was auto-resolved by the server (for example due to
   * decision-phase timeout). This is a compact projection of the
   * decisionAutoResolved metadata persisted in moveData.decisionAutoResolved.
   */
  autoResolved?: {
    reason: 'timeout' | 'disconnected' | 'fallback';
    choiceKind?: string;
    choiceType?: string;
  };
}

export interface GameHistoryResponse {
  aiPlayers?: PlayerRecordInfo[];
  rngSeed?: number;
  rulesOptions?: RulesOptions;
  gameId: string;
  moves: GameHistoryMove[];
  totalMoves: number;
  /**
   * Optional terminal GameResult projection when a finished game's history
   * is requested. This allows history consumers to distinguish timeout,
   * resignation, abandonment, and other victory conditions without making
   * a separate call to the game-details endpoint.
   */
  result?: {
    reason: GameResult['reason'];
    finalScore?: GameResult['finalScore'];
    /**
     * Winner seat index (1-based) when known. May be null for draws or
     * abandonment without a winner, and omitted entirely when the game has
     * not yet finished.
     */
    winner?: number | null;
  };
}

/**
 * Response format for game details endpoint
 */
export interface GameDetailsResponse {
  id: string;
  status: string;
  boardType: string;
  maxPlayers: number;
  isRated: boolean;
  allowSpectators: boolean;
  players: {
    playerNumber?: number;
    id: string;
    username: string;
    rating: number;
  }[];
  winner?: {
    id: string;
    username: string;
  } | null;
  createdAt: string;
  updatedAt: string;
  startedAt?: string | null;
  endedAt?: string | null;
  moveCount: number;
}

/**
 * Summary of a game for listing purposes
 *
 * This shape is used by:
 * - Profile/recent-games views
 * - User games API (gameApi.getUserGames)
 * - Backend replay browser as the source of per-game metadata.
 *
 * New optional fields should be added conservatively and only when they can be
 * derived from existing columns on the Game row so that the backend route
 * remains cheap.
 */
export interface GameSummary {
  id: string;
  boardType: BoardType;
  status: GameStatus;
  /** Number of seated players (historical name kept for compatibility). */
  playerCount: number;
  maxPlayers: number;
  winnerId?: string | null;
  /** Explicit false distinguishes a missing result from a winnerless draw. */
  outcomeAvailable?: boolean;
  /** A winning AI has a seat but no human account. */
  winnerSeat?: number;
  winnerName?: string | null;
  createdAt: string;
  endedAt?: string | null;
  moveCount: number;

  /**
   * Alias for playerCount used by replay tooling. When present, this should
   * always equal playerCount.
   */
  numPlayers?: number;

  /** Whether the game was rated. */
  isRated?: boolean;

  /**
   * High-level source of the record, when available:
   * - 'online_game'  – standard backend game
   * - 'self_play'    – imported self-play record
   * - other strings for future extensions (tournament, soak tests, etc.)
   */
  source?: string;
  /** False when the user-games route supplied its legacy online_game fallback. */
  sourceAvailable?: boolean;

  /**
   * Canonical outcome for the game when available (timeout, resignation,
   * ring_elimination, etc.). Mirrors GameResult['reason'] on the backend.
   */
  outcome?: GameResult['reason'] | string;

  /**
   * Lightweight terminal result reason projected from finalState.gameResult for
   * compatibility with older callers. Prefer `outcome` when present.
   */
  resultReason?: GameResult['reason'] | string;
}

/**
 * Response format for user games endpoint
 */
export interface UserGamesResponse {
  games: GameSummary[];
  pagination: {
    total: number;
    limit: number;
    offset: number;
    hasMore: boolean;
  };
}

/**
 * API base URL:
 * - In typical dev/prod setups, we rely on same-origin `/api` (Vite dev proxy or nginx).
 * - VITE_API_URL is available for advanced setups (e.g. pointing the client at a remote API).
 *   For browser builds, this is injected into the client bundle via the public allowlist
 *   in vite.config.ts.
 */
export function getApiBaseUrl(): string {
  const explicit = configuredApiBase();
  if (explicit !== undefined) return explicit;

  // In the browser, prefer same-origin `/api` when no explicit base URL is configured.
  if (typeof window !== 'undefined' && window.location?.origin) {
    const origin = window.location.origin.replace(/\/$/, '');
    return `${origin}/api`;
  }

  // Jest / Node or other non-browser environments fall back to relative `/api`.
  return '/api';
}

const API_BASE_URL = getApiBaseUrl();

// Create axios instance with default config
const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  // Include cookies in requests (for refresh token httpOnly cookie)
  withCredentials: true,
});

function safeGetToken(): string | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage.getItem('token') : null;
  } catch {
    return null;
  }
}

function safeSetToken(token: string): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem('token', token);
    }
  } catch {
    // Storage unavailable (private browsing / sandboxed iframe / SSR)
  }
}

function safeRemoveToken(): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem('token');
    }
  } catch {
    // Storage unavailable
  }
}

// A request may outlive logout or another sign-in. Store only a generation
// on the Axios config, so even a queued retry can check its original owner.
let session = { id: 0, token: null as string | null };

function readSession() {
  const token = safeGetToken();
  if (session.token !== token) {
    const account = token && tokenAccount(token);
    // Another tab renews the sign-in for all of them. That is the same session.
    if (account && session.token && account === tokenAccount(session.token)) session.token = token;
    else session = { id: session.id + 1, token };
  }
  return session;
}

function checkOwner(owner: number | undefined) {
  const active = readSession();
  if (owner !== undefined && owner !== active.id) {
    // A stale 401 must not tell callers to sign the new user out.
    throw new axios.CanceledError('Session changed');
  }
  return active;
}

// All tabs share one refresh cookie, and the server takes a second use of it for
// theft: it then signs the account out everywhere. So one tab at a time renews
// or ends the session. A closed tab gives up its turn, but a frozen one may not,
// so no tab waits longer than `patience`. If a browser lacks or blocks the Web
// Locks API, each tab is on its own.
const RENEWAL_PATIENCE_MS = 15_000; // One slow renewal and one slow sign-out.
const SIGN_OUT_PATIENCE_MS = 4_000;
async function inTurn<T>(patience: number, work: (haveTurn: boolean) => Promise<T>): Promise<T> {
  if (typeof navigator === 'undefined' || !navigator.locks) return work(false);
  const wait = new AbortController();
  const timer = setTimeout(() => wait.abort(), patience);
  let started = false;
  let result!: T;
  try {
    await navigator.locks.request('ringrift-session', { signal: wait.signal }, async () => {
      started = true;
      clearTimeout(timer);
      result = await work(true);
    });
    return result;
  } catch (error) {
    if (started) throw error;
    return work(false);
  } finally {
    clearTimeout(timer);
  }
}

/** The server cannot renew the sign-in just now. The sign-in itself is still good. */
export class RenewalUnavailableError extends Error {
  constructor(readonly original?: unknown) {
    super('The server is having a problem. You are still signed in. Please try again in a moment.');
    this.name = 'RenewalUnavailableError';
  }
}

// Only a clear answer from RingRift's own server shows that the session was not
// renewed. After a lost reply, a timeout or a proxy's error page it may have
// been. Sending the same cookie again would then look like theft.
function isTemporaryRefusal(error: unknown): boolean {
  if (!axios.isAxiosError<{ error?: { code?: unknown } } | null>(error) || !error.response)
    return false;
  const { status, data } = error.response;
  return (status === 429 || status >= 500) && typeof data?.error?.code === 'string';
}

// After a temporary refusal, no tab tries again before a pause is over. Each
// further refusal doubles it. The tabs share it through the storage.
const FIRST_PAUSE_MS = 1_000;
const LONGEST_PAUSE_MS = 8_000;
const RENEWAL_LIMIT_MS = 20_000;
const PAUSE_KEY = 'renewalPause';

// Used only while the storage is full.
let ownPause = { until: 0, length: 0 };

function readPause(): { until: number; length: number } {
  let shared = ownPause;
  try {
    shared = JSON.parse(localStorage.getItem(PAUSE_KEY) ?? 'null') ?? ownPause;
  } catch {
    // Storage unavailable
  }
  const pause = shared.until > ownPause.until ? shared : ownPause;
  // An end far in the future means that the clock was set back.
  return pause.until - Date.now() <= LONGEST_PAUSE_MS ? pause : { until: 0, length: 0 };
}

function startPause() {
  const last = readPause();
  const recent = Date.now() - last.until < LONGEST_PAUSE_MS;
  const length = recent ? Math.min(last.length * 2, LONGEST_PAUSE_MS) : FIRST_PAUSE_MS;
  const pause = { until: Date.now() + length, length };
  ownPause = { until: 0, length: 0 };
  try {
    localStorage.setItem(PAUSE_KEY, JSON.stringify(pause));
  } catch {
    ownPause = pause;
  }
}

// The refresh cookie rotates. Share a single request across the HTTP client
// and all open sockets. A late response must never restore a signed-out user.
let refreshOwner: number | undefined;
let pendingRefresh: Promise<string | null> | undefined;
let refreshRequest: Promise<unknown> | undefined;
// The last session that a failed renewal ended.
let endedSession: number | undefined;
/**
 * The new token, or null if the sign-in is over. Rejects with a
 * RenewalUnavailableError if the server could not say.
 */
export function refreshAccessToken(): Promise<string | null> {
  if (!pendingRefresh) {
    const owner = readSession();
    const old = owner.token;
    // The cookie can outlive a sign-out. It must not sign that account back in.
    if (!old) return Promise.resolve(null);
    refreshOwner = owner.id;
    pendingRefresh = renew(owner, old)
      .catch((error: unknown) => {
        if (error instanceof RenewalUnavailableError) throw error;
        return null;
      })
      .finally(() => {
        pendingRefresh = undefined;
        refreshOwner = undefined;
      });
  }
  return pendingRefresh;
}

async function renew(owner: typeof session, old: string): Promise<string | null> {
  const giveUpAt = Date.now() + RENEWAL_LIMIT_MS;
  let refusal: unknown;
  // Another tab may end or renew the session while this one waits.
  const settled = () => {
    if (readSession() !== owner) return null;
    return owner.token === old ? undefined : owner.token;
  };
  for (;;) {
    const next = await inTurn(RENEWAL_PATIENCE_MS, async (haveTurn) => {
      let result = settled();
      if (result !== undefined) return result;
      if (readPause().until <= Date.now()) {
        try {
          result = await sendRenewal(owner, old);
          if (result) return result;
        } catch (error) {
          if (isTemporaryRefusal(error)) refusal = error;
          else result = null;
        }
        if (result === null) {
          result = settled();
          if (result !== undefined) return result;
          // The server may have used up the cookie, even if no answer came. End the
          // sign-in before another tab gets its turn, so that nothing sends it again.
          endedSession = owner.id;
          safeRemoveToken();
          announceSignOut();
          return null;
        }
        startPause();
      }
      // Tabs without turns would all wake after the pause and send the same
      // cookie together. Leave the next try to the next request.
      if (!haveTurn) throw new RenewalUnavailableError(refusal);
      return undefined;
    });
    if (next !== undefined) return next;

    const resumeAt = Math.max(Date.now(), readPause().until) + Math.random() * 500;
    if (resumeAt > giveUpAt) throw new RenewalUnavailableError(refusal);
    while (Date.now() < resumeAt) {
      await new Promise((resolve) => setTimeout(resolve, Math.min(500, resumeAt - Date.now())));
      const result = settled();
      if (result !== undefined) return result;
    }
  }
}

async function sendRenewal(owner: typeof session, old: string): Promise<string | null> {
  const request = axios.post(
    `${API_BASE_URL}/auth/refresh`,
    {},
    { withCredentials: true, timeout: 10000 }
  );
  refreshRequest = request.catch(() => undefined);
  const response = await request.finally(() => (refreshRequest = undefined));
  const next = response.data?.data?.accessToken;
  if (typeof next !== 'string' || !next || readSession() !== owner) return null;
  // A sign-in that lost a race can leave its cookie behind. Never go on
  // as another account than the one this session belongs to.
  const account = tokenAccount(old);
  const renewed = tokenAccount(next);
  if (account && renewed && account !== renewed) return null;
  safeSetToken(next);
  if (safeGetToken() !== next) return null;
  // Only a renewal of the same sign-in preserves the request's owner.
  owner.token = next;
  return next;
}

/** Tells the page that its sign-in is over. */
function announceSignOut(url?: string) {
  if (typeof window === 'undefined') return;
  try {
    window.dispatchEvent(new CustomEvent(AUTH_UNAUTHORIZED_EVENT, { detail: { url } }));
  } catch {
    window.location.href = '/login';
  }
}

// The sign-out reply clears the refresh cookie by name. A new sign-in waits for
// it, or a late reply would clear the new account's cookie.
let pendingSignOut: Promise<void> = Promise.resolve();
function endServerSession(previous: Promise<void>) {
  // Queue at once, ahead of a sign-in that another tab starts after this.
  return inTurn(SIGN_OUT_PATIENCE_MS, async () => {
    await previous;
    // A refresh already sent still sets a new cookie. End that one too. One that
    // still waits for its turn finds the session gone and sends nothing.
    await refreshRequest;
    // The cookie alone names the session: the access token may have expired.
    // This bypasses `api`, whose requests belong to the stored session.
    await axios.post(`${API_BASE_URL}/auth/logout`, {}, { withCredentials: true, timeout: 5000 });
  }).catch(() => {
    // The page is signed out already, and refreshes need a stored token.
  });
}

async function signOutsFinished() {
  await pendingSignOut;
  await inTurn(SIGN_OUT_PATIENCE_MS, async () => {});
}

// Add auth token to requests
api.interceptors.request.use((config) => {
  const request = config as typeof config & { _sessionId?: number };
  const { id, token } = checkOwner(request._sessionId);
  request._sessionId = id;
  if (token) {
    config.headers = config.headers ?? ({} as typeof config.headers);
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// Handle auth errors with automatic token refresh
api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error?.config;
    const url: string = originalRequest?.url || '';

    // Don't try to refresh for auth endpoints (login, register, refresh itself)
    const isAuthEndpoint = url.startsWith('/auth');

    if (error?.response?.status === 401 && originalRequest) {
      const owner = checkOwner(originalRequest._sessionId);
      const rotated =
        originalRequest._sessionId !== undefined &&
        owner.token &&
        originalRequest.headers?.Authorization !== `Bearer ${owner.token}`;
      if (rotated && (originalRequest._retry || isAuthEndpoint)) {
        throw new axios.CanceledError('Credentials already refreshed');
      }
      if (!isAuthEndpoint && !originalRequest._retry) {
        originalRequest._retry = true;
        // A simultaneous request may already have refreshed this session.
        // Never join another session's refresh or consume its failure.
        if (refreshOwner !== undefined && refreshOwner !== owner.id) {
          throw new axios.CanceledError('Refresh belongs to another session');
        }
        const next = rotated ? owner.token : await refreshAccessToken();
        // The page knows by now. The caller still gets the refusal itself.
        if (endedSession === owner.id && !readSession().token) throw error;
        const current = checkOwner(owner.id);
        if (next && current.token === next) return api(originalRequest);
      }
    }

    // If we get here with a 401, refresh failed or wasn't attempted
    if (error?.response?.status === 401) {
      safeRemoveToken();

      // For most 401s (profile, protected game APIs, etc.) we redirect back
      // to /login so that expired/invalid tokens bounce the user cleanly
      // into the auth flow.
      //
      // However, there are a few important exceptions where the caller
      // needs to handle the 401 explicitly without a hard navigation:
      // - Auth endpoints (/auth/login, /auth/register, /auth/refresh):
      //   the login/register pages interpret INVALID_CREDENTIALS and other
      //   error codes to either show inline errors or redirect to the
      //   register flow. A global window.location redirect here would race
      //   with that logic and break E2E flows.
      // - Game creation endpoints under /games (used by the public /sandbox
      //   flow when no user is logged in): callers fall back to a pure
      //   local sandbox rather than being forced to /login.
      const isGameEndpoint = url.startsWith('/games');
      const isRulesUxTelemetryEndpoint = url.startsWith('/telemetry/rules-ux');

      if (!isGameEndpoint && !isAuthEndpoint && !isRulesUxTelemetryEndpoint) announceSignOut(url);
    }
    return Promise.reject(error);
  }
);

type AccountReply = {
  success?: unknown;
  error?: unknown;
  data?: { user?: User; accessToken?: unknown };
};

// A successful HTTP status alone cannot confirm an account read or change.
// A stale edit reply may even contain a valid profile with the old name.
function profileFromReply(
  body: AccountReply,
  edit?: UpdateProfileRequest,
  viewerId?: string
): User {
  const user = body?.data?.user;
  if (
    body?.success !== true ||
    body.error != null ||
    typeof user?.id !== 'string' ||
    !user.id.trim() ||
    typeof user.username !== 'string' ||
    !user.username.trim() ||
    (viewerId !== undefined && user.id !== viewerId) ||
    (edit?.username !== undefined && user.username !== edit.username)
  ) {
    throw new Error(
      edit
        ? 'Could not confirm the profile change. Reload the page to check your saved details.'
        : 'Could not load your profile. Please try again.'
    );
  }
  return user;
}

async function submitCredentials(
  path: '/auth/login' | '/auth/register',
  fields: Record<string, string | boolean | undefined>
): Promise<{ user: User; token: string }> {
  const message =
    path === '/auth/login'
      ? 'Sign-in timed out. Please try again.'
      : 'We couldn’t confirm account creation. Try signing in before registering again.';
  const response = await readWithDeadline(new AbortController(), message, async (signal) => {
    await signOutsFinished();
    // The wait for a previous logout can outlive the form's deadline.
    if (signal.aborted) throw new Error(message);
    return api.post<AccountReply>(path, fields, { signal });
  });
  const body = response.data;
  const { user, accessToken } = body?.data ?? {};
  // The server authenticates the token. Before storing it, make sure the
  // account shown in this tab is the one subsequent requests will use.
  if (
    body?.success !== true ||
    body.error != null ||
    typeof user?.id !== 'string' ||
    !user.id.trim() ||
    typeof accessToken !== 'string' ||
    !/^[^.\s]+\.[^.\s]+\.[^.\s]+$/.test(accessToken) ||
    tokenAccount(accessToken) !== user.id
  ) {
    throw new Error(
      path === '/auth/login' ? 'We couldn’t confirm sign-in. Please try again.' : message
    );
  }
  return { user, token: accessToken };
}

// Auth API
export const authApi = {
  login(email: string, password: string, rememberMe?: boolean) {
    return submitCredentials('/auth/login', { email, password, rememberMe });
  },

  register(email: string, username: string, password: string, confirmPassword: string) {
    return submitCredentials('/auth/register', { email, username, password, confirmPassword });
  },

  /** Ends the session on the server. Never rejects: the caller has signed the page out. */
  logout(): Promise<void> {
    pendingSignOut = endServerSession(pendingSignOut);
    return pendingSignOut;
  },

  async getProfile(signal?: AbortSignal, viewerId?: string): Promise<User> {
    // An open profile belongs to a known player. A read after a lost
    // response must not check a different account, even in the Axios queue.
    if (viewerId !== undefined) {
      const owner = gameViewerSession(viewerId);
      if (owner === null) throw new Error('Your sign-in changed. Reload the page.');
      const config = { _sessionId: owner, ...(signal && { signal }) };
      const response = await api.get<AccountReply>('/users/profile', config);
      // Check only on success. A deactivation refusal can clear the session
      // and still confirm a deletion to the caller.
      checkOwner(owner);
      return profileFromReply(response.data, undefined, viewerId);
    }

    // Backend exposes the authenticated user profile under /api/users/profile
    // and wraps it in the standard { success, data: { user } } envelope.
    const response = signal
      ? await api.get<AccountReply>('/users/profile', { signal })
      : await api.get<AccountReply>('/users/profile');
    return profileFromReply(response.data);
  },

  async updateProfile(userData: UpdateProfileRequest, viewerId?: string): Promise<User> {
    // Bind the edit before Axios attaches credentials. A storage event from
    // a different tab may still be waiting when the player presses Save.
    const response = await withGameViewer(
      viewerId,
      (sessionId) => {
        const config = { timeout: 30_000, _sessionId: sessionId };
        return api.put<AccountReply>('/users/profile', userData, config);
      },
      'Your sign-in changed. Reload the page to check your profile.'
    );
    return profileFromReply(response.data, userData, viewerId);
  },

  /** Deletes the signed-in account and ends its sessions on every device. */
  async deleteAccount(userId: string): Promise<void> {
    const owner = gameViewerSession(userId);
    if (owner === null) throw new Error('Your sign-in changed. Reload the page.');
    // Preserve deactivation errors even if the server has ended the session.
    const config = { timeout: 30_000, _sessionId: owner };
    const { data } = await api.delete<AccountReply>('/users/me', config);
    if (data?.success !== true || data.error != null) {
      throw new Error('Could not confirm the deletion. Reload the page to check your account.');
    }
  },
};

interface InvitedGame {
  id: string;
  inviteCode: string;
  boardType: string;
  maxPlayers: number;
  status: string;
  isRated: boolean;
  allowSpectators: boolean;
  playerCount: number;
  players: { id: string; username: string; rating: number }[];
  createdAt: string;
}

// Even failed requests can include plausible games or moves. Older hosts omit success.
type GameReadEnvelope = { success?: unknown; error?: unknown } | null | undefined;

function gameReadSucceeded(body: GameReadEnvelope) {
  return (
    body != null && (body.success === undefined || body.success === true) && body.error == null
  );
}

// The individual views validate cards. Let them distinguish a failed
// refresh from a confirmed empty list.
function requireGameList(body: GameReadEnvelope, games: unknown) {
  if (!gameReadSucceeded(body) || !Array.isArray(games)) {
    throw new Error('Could not load the game list. Please try again.');
  }
}

type GameReply<T> = GameReadEnvelope & { data?: { game?: T } };

// An unreadable acknowledgement can follow a committed seat change.
// Keep explicit refusals separate so a late refusal needs no second read.
export class UnconfirmedSeatChange extends Error {}

function seatChangeFailure(body: GameReadEnvelope, message: string): Error {
  if (body?.success === false || (body?.success === undefined && body?.error != null)) {
    return new Error(message);
  }
  return new UnconfirmedSeatChange(message);
}

// Launch and invitation callers use the returned id as a route segment.
// An invalid response to a POST cannot tell us whether it committed.
function confirmedGame<T extends { id: string }>(
  body: GameReply<T> | null | undefined,
  failure: string | Error
): T {
  const game = body?.data?.game;
  if (
    !gameReadSucceeded(body) ||
    typeof game?.id !== 'string' ||
    !/^[A-Za-z0-9._~-]{3,64}$/.test(game.id)
  ) {
    throw typeof failure === 'string' ? new Error(failure) : failure;
  }
  return game;
}

function confirmedJoin<T extends { id: string }>(
  body: GameReply<T>,
  viewerId: string | undefined,
  expectedId?: string
): T {
  const message = 'Could not confirm your seat. Check your games in the lobby.';
  const failure = expectedId === undefined ? new Error(message) : seatChangeFailure(body, message);
  const game = confirmedGame(body, failure);
  if (
    (expectedId !== undefined && game.id !== expectedId) ||
    !hasMatchingJoinSeat(game, viewerId)
  ) {
    throw failure;
  }
  return game;
}

// A renewed token keeps its session. Signing back into the same account
// after an observed switch starts a different one, even for a pending list.
export function gameViewerSession(viewerId: string): number | null {
  const { id, token } = readSession();
  return viewerId && token && tokenAccount(token) === viewerId ? id : null;
}

// A retired viewer must not trigger the offline fallback for a failed game request.
export class GameAccountChangedError extends Error {}

// Another tab can change accounts before React sees the storage event.
// Carry the session through the Axios queue, then check it again on both
// success and failure. A request already sent may have committed.
async function withGameViewer<T>(
  viewerId: string | undefined,
  send: (sessionId: number | undefined) => Promise<T>,
  changedMessage = 'Your sign-in changed. Check your games before trying again.'
): Promise<T> {
  if (viewerId === undefined) return send(undefined);

  const owner = gameViewerSession(viewerId);
  if (owner === null) throw new GameAccountChangedError(changedMessage);
  return send(owner).finally(() => {
    if (gameViewerSession(viewerId) !== owner) throw new GameAccountChangedError(changedMessage);
  });
}

export function postForGameViewer(url: string, data: unknown, viewerId?: string, timeout?: number) {
  if (viewerId === undefined) {
    if (timeout !== undefined) return api.post(url, data, { timeout });
    return data === undefined ? api.post(url) : api.post(url, data);
  }
  return withGameViewer(viewerId, (sessionId) => {
    const config = { _sessionId: sessionId, ...(timeout !== undefined && { timeout }) };
    return api.post(url, data, config);
  });
}

function inviteRequest(
  method: 'get' | 'post',
  url: string,
  signal: AbortSignal | undefined,
  viewerId: string | undefined
) {
  return withGameViewer(
    viewerId,
    (sessionId) => {
      const config = { ...(signal && { signal }), _sessionId: sessionId };
      const scoped = signal !== undefined || sessionId !== undefined;
      if (method === 'get') return scoped ? api.get(url, config) : api.get(url);
      return scoped ? api.post(url, undefined, config) : api.post(url);
    },
    'Your sign-in changed. Reopen the invitation with the account you want to use.'
  );
}

// A lobby refresh can start before React receives a cross-tab sign-in change.
// Bind it to the same session as game writes, including queued Axios retries.
function getForViewer(
  url: string,
  viewerId: string | undefined,
  config?: { signal?: AbortSignal; params?: object | undefined }
) {
  if (viewerId === undefined) return config ? api.get(url, config) : api.get(url);
  return withGameViewer(viewerId, (sessionId) => {
    const request = { ...config, _sessionId: sessionId };
    return api.get(url, request);
  });
}

// Game API
// A lost create reply is different from a refusal. Callers can offer
// recovery without depending on the wording of a server error.
export class UnconfirmedGameCreation extends Error {
  constructor() {
    super('Could not confirm the new game. Check your games before trying again.');
  }
}

export const gameApi = {
  /**
   * Create a new backend game using the shared CreateGameRequest
   * shape. The server responds with a standard envelope of the
   * form { success, data: { game }, message }.
   */
  async createGame(gameData: CreateGameRequest, viewerId?: string): Promise<Game> {
    const unconfirmed = new UnconfirmedGameCreation();
    let response;
    try {
      response = await postForGameViewer('/games', gameData, viewerId, 30_000);
    } catch (error) {
      // The server may have created the game before the connection failed.
      // Leave the decision to retry to the player.
      if (isUnconfirmed(error)) throw unconfirmed;
      throw error;
    }
    const game = confirmedGame<Game>(response.data, unconfirmed);
    if (!matchesCreatedGame(gameData, game, viewerId)) throw unconfirmed;
    return game;
  },

  async getGame(gameId: string, signal?: AbortSignal, viewerId?: string): Promise<Game> {
    const url = `/games/${encodeURIComponent(gameId)}`;
    const response = await getForViewer(url, viewerId, signal ? { signal } : undefined);
    const body = response.data;
    const game = body?.success === undefined && body?.data === undefined ? body : body?.data?.game;
    if (!gameReadSucceeded(body) || typeof game?.id !== 'string' || !game.id) {
      throw new Error('Could not load the game. Please try again.');
    }
    return game;
  },

  async getGames(
    params?: {
      signal?: AbortSignal;
      status?: string;
      boardType?: string;
      page?: number;
      limit?: number;
    },
    viewerId?: string
  ): Promise<{ games: Game[]; total: number; page: number; totalPages: number }> {
    const { signal, ...filters } = params ?? {};
    const query =
      filters.page && filters.page > 1
        ? { ...filters, offset: (filters.page - 1) * (filters.limit ?? 20) }
        : params && filters;
    const response = await getForViewer('/games', viewerId, {
      params: query,
      ...(signal && { signal }),
    });
    const body = response.data;
    const list = body?.success === undefined && body?.data === undefined ? body : body?.data;
    requireGameList(body, list?.games);
    if (!list.pagination) return list;
    const { offset, total, limit } = list.pagination;
    const safeTotal = Number.isFinite(total) && total > 0 ? total : 0;
    const safeOffset = Number.isFinite(offset) && offset > 0 ? offset : 0;
    const hasValidLimit = Number.isFinite(limit) && limit > 0;
    return {
      games: list.games,
      total: safeTotal,
      page: hasValidLimit ? Math.floor(safeOffset / limit) + 1 : 1,
      totalPages: hasValidLimit ? Math.ceil(safeTotal / limit) : safeTotal > 0 ? 1 : 0,
    };
  },

  async getAvailableGames(
    params?: {
      signal?: AbortSignal;
      limit?: number;
      boardType?: string;
      maxPlayers?: number;
    },
    viewerId?: string
  ): Promise<{ games: Game[] }> {
    const { signal, ...filters } = params ?? {};
    const response = await getForViewer('/games/lobby/available', viewerId, {
      params: params && filters,
      ...(signal && { signal }),
    });
    const body = response.data;
    // Keep the two supported empty forms for unflagged discovery responses.
    // A modern success envelope must actually contain an array.
    const legacyEmpty =
      body?.success === undefined &&
      (body?.data?.games === null ||
        (body?.data === undefined && Object.prototype.hasOwnProperty.call(body ?? {}, 'data')));
    const games = legacyEmpty ? [] : body?.data?.games;
    requireGameList(body, games);
    return { games };
  },

  async joinGame(gameId: string, viewerId?: string): Promise<Game> {
    const { data: body } = await postForGameViewer(
      `/games/${encodeURIComponent(gameId)}/join`,
      undefined,
      viewerId
    );
    // Older servers returned the game directly. Never reinterpret a failed envelope as a room.
    const envelope =
      body?.data === undefined && body?.success === undefined && body?.error == null
        ? { data: { game: body } }
        : body;
    return confirmedJoin<Game>(envelope, viewerId, gameId);
  },

  async getGameByInvite(
    inviteCode: string,
    signal?: AbortSignal,
    viewerId?: string
  ): Promise<InvitedGame> {
    const url = `/games/invite/${encodeURIComponent(inviteCode)}`;
    const response = await inviteRequest('get', url, signal, viewerId);
    return confirmedGame<InvitedGame>(
      response.data,
      'Could not verify the invitation. Please reopen the link.'
    );
  },

  async joinByInvite(
    inviteCode: string,
    signal?: AbortSignal,
    viewerId?: string
  ): Promise<{ id: string }> {
    const url = `/games/invite/${encodeURIComponent(inviteCode)}/join`;
    const response = await inviteRequest('post', url, signal, viewerId);
    return confirmedJoin(response.data, viewerId);
  },

  async leaveGame(
    gameId: string,
    expectedStatus?: 'waiting' | 'active',
    viewerId?: string
  ): Promise<void> {
    const url = `/games/${encodeURIComponent(gameId)}/leave`;
    const response = await postForGameViewer(
      url,
      expectedStatus === undefined ? undefined : { expectedStatus },
      viewerId
    );
    // Older hosts returned no body or {}. An error page can also arrive with HTTP 200.
    const body = response.data;
    if (body === undefined || body === '') return;
    if (body !== null && typeof body === 'object' && !Array.isArray(body)) {
      if ((body.success === true && body.error == null) || Object.keys(body).length === 0) return;
    }
    const message = 'Could not confirm you left the game. Check the game before trying again.';
    throw expectedStatus === 'waiting' ? seatChangeFailure(body, message) : new Error(message);
  },

  async makeMove(gameId: string, move: Move): Promise<void> {
    await api.post(`/games/${encodeURIComponent(gameId)}/moves`, { move });
  },

  /**
   * Get the complete move history for a game
   * @param gameId - The ID of the game
   * @returns GameHistoryResponse with all moves
   */
  async getGameHistory(
    gameId: string,
    signal?: AbortSignal,
    viewerId?: string
  ): Promise<GameHistoryResponse> {
    const url = `/games/${encodeURIComponent(gameId)}/history`;
    const response = await getForViewer(url, viewerId, signal ? { signal } : undefined);
    const history = response.data?.data as GameHistoryResponse | undefined;
    if (
      !gameReadSucceeded(response.data) ||
      !history ||
      history.gameId !== gameId ||
      !Array.isArray(history.moves) ||
      history.totalMoves !== history.moves.length
    ) {
      throw new Error('Could not load the move history. Please try again.');
    }
    return history;
  },

  /**
   * Get detailed information about a specific game
   * @param gameId - The ID of the game
   * @returns GameDetailsResponse with full game details
   */
  async getGameDetails(
    gameId: string,
    signal?: AbortSignal,
    viewerId?: string
  ): Promise<GameDetailsResponse> {
    const url = `/games/${encodeURIComponent(gameId)}`;
    const response = await getForViewer(url, viewerId, signal ? { signal } : undefined);
    const game = response.data?.data?.game;
    // Waiting rooms may have no moves field. A completed game needs an
    // explicit list, including [] for a genuine zero-move recording.
    if (
      !gameReadSucceeded(response.data) ||
      !game ||
      game.id !== gameId ||
      ((isTerminalReplayStatus(game.status) || game.moves != null) && !Array.isArray(game.moves))
    ) {
      throw new Error('Could not load the replay details. Please try again.');
    }

    // Transform the response to match our typed format
    const players = [game.player1, game.player2, game.player3, game.player4].flatMap((user, i) =>
      user ? [{ ...user, playerNumber: i + 1 }] : []
    );

    return {
      id: game.id,
      status: game.status,
      boardType: game.boardType,
      maxPlayers: game.maxPlayers,
      isRated: game.isRated,
      allowSpectators: game.allowSpectators,
      players,
      winner: game.winner || null,
      createdAt: game.createdAt,
      updatedAt: game.updatedAt,
      startedAt: game.startedAt || null,
      endedAt: game.endedAt || null,
      moveCount: game.moves?.length || 0,
    };
  },

  /**
   * Get list of games for a specific user
   * @param userId - The ID of the user
   * @param options - Optional pagination and filtering options
   * @returns UserGamesResponse with games list and pagination info
   */
  async getUserGames(
    userId: string,
    options?: {
      limit?: number;
      offset?: number;
      status?: string;
      signal?: AbortSignal;
    },
    viewerId?: string
  ): Promise<UserGamesResponse> {
    const params = new URLSearchParams();
    if (options?.limit) params.set('limit', options.limit.toString());
    if (options?.offset) params.set('offset', options.offset.toString());
    if (options?.status) params.set('status', options.status);

    const url = `/games/user/${encodeURIComponent(userId)}${params.toString() ? `?${params.toString()}` : ''}`;
    const response = await getForViewer(
      url,
      viewerId,
      options?.signal ? { signal: options.signal } : undefined
    );
    requireGameList(response.data, response.data?.data?.games);
    return response.data.data as UserGamesResponse;
  },
};

// User API

/** One row of `GET /users/leaderboard` (`src/server/routes/user.ts`, `/leaderboard` handler). */
export interface LeaderboardEntry {
  id: string;
  username: string;
  rating: number;
  gamesPlayed: number;
  gamesWon: number;
  /** Position in the full ranking: `offset + index + 1`. */
  rank: number;
  /** Percentage 0-100, rounded to two decimals. */
  winRate: number;
}

/** The `data` object of `GET /users/leaderboard`. */
export interface LeaderboardResponse {
  users: LeaderboardEntry[];
  filters: { boardType: string; timePeriod: string };
  pagination: { total: number; limit: number; offset: number; hasMore: boolean };
}

/** Query parameters read by `GET /users/leaderboard` (`LeaderboardQuerySchema`). */
export interface LeaderboardParams {
  limit?: number;
  offset?: number;
  boardType?: 'all' | 'square8' | 'square19' | 'hex8' | 'hexagonal';
  timePeriod?: 'all' | 'week' | 'month' | 'year';
}

/** The `data` object of `GET /users/stats`. */
export interface UserStatsResponse {
  stats: {
    rating: number;
    gamesPlayed: number;
    gamesWon: number;
    gamesLost: number;
    /** Percentage 0-100, rounded to two decimals. */
    winRate: number;
    recentGames: Array<{
      id: string;
      boardType: string;
      status: string;
      winnerId: string | null;
      endedAt: string | null;
      player1Id: string | null;
      player2Id: string | null;
      player3Id: string | null;
      player4Id: string | null;
    }>;
    /** Never empty: the server adds the current rating as a starting point. */
    ratingHistory: Array<{
      date: string;
      rating: number;
      change: number;
      gameId: string | null;
    }>;
  };
}

export const userApi = {
  async getLeaderboard(
    params?: LeaderboardParams,
    signal?: AbortSignal
  ): Promise<LeaderboardResponse> {
    const response = await api.get('/users/leaderboard', { params, ...(signal && { signal }) });
    return response.data.data as LeaderboardResponse;
  },

  async getStats(signal?: AbortSignal, viewerId?: string): Promise<UserStatsResponse> {
    // Stats are for the account in the request. The reply has no viewer ID
    // that the profile can use to detect a change of player.
    const response = await getForViewer('/users/stats', viewerId, signal ? { signal } : undefined);
    if (response.data?.success !== true || response.data.error != null) {
      throw new Error('Could not load rating history. Please try again.');
    }
    return response.data.data as UserStatsResponse;
  },

  async searchUsers(
    q: string,
    limit?: number,
    signal?: AbortSignal
  ): Promise<{
    users: Array<{
      id: string;
      username: string;
      rating: number;
      gamesPlayed: number;
      gamesWon: number;
    }>;
  }> {
    const params: Record<string, string | number> = { q };
    if (limit) params.limit = limit;
    const response = await api.get('/users/search', { params, ...(signal && { signal }) });
    return response.data.data;
  },

  async getPublicProfile(
    userId: string,
    signal?: AbortSignal
  ): Promise<{
    user: {
      id: string;
      username: string;
      rating: number;
      gamesPlayed: number;
      gamesWon: number;
      winRate: number;
      isProvisional: boolean;
      memberSince: string;
    };
    recentGamesAvailable?: boolean;
    recentGames: Array<{
      id: string;
      boardType: string;
      winnerId: string | null;
      outcomeAvailable?: boolean;
      winnerSeat?: number;
      /** Set only for a game abandoned without a winner. */
      resultReason?: string;
      endedAt: string | null;
      maxPlayers: number;
      player1: { id: string; username: string } | null;
      player2: { id: string; username: string } | null;
      player3: { id: string; username: string } | null;
      player4: { id: string; username: string } | null;
    }>;
    ratingHistory: Array<{
      date: string;
      rating: number;
      change: number;
    }>;
  }> {
    const url = `/users/${encodeURIComponent(userId)}/public-profile`;
    const response = signal ? await api.get(url, { signal }) : await api.get(url);
    return response.data.data;
  },
};

export default api;
