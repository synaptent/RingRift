import { createRef, useEffect, useMemo, useState } from 'react';
import { io, type Socket } from 'socket.io-client';
import { BOARD_CONFIGS, type Game } from '../../shared/types/game';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';
import {
  gameApi,
  gameViewerSession,
  type GameSummary,
  type UserGamesResponse,
} from '../services/api';
import { bindSocketSession } from '../services/socketSession';
import { extractErrorCode } from '../utils/errorReporting';
import { getSocketBaseUrl } from '../utils/socketBaseUrl';
import { roomSeatKey, roomSeats } from '../utils/roomSeats';
import { storedAccount, tokenAccount } from '../utils/tokenAccount';

const LOBBY_READ_TIMEOUT_MS = 15_000;
const CLOSED_ROOM_STATUSES = ['finished', 'paused', 'abandoned', 'cancelled', 'completed'];
// Public discovery returns the newest rooms with no offset or total. Use the
// route's full window once and keep creator and game ID searches local.
const PUBLIC_GAME_LIMIT = 100;

// Abort the transport and also settle the caller if the transport ignores cancellation.
function lobbyDeadline(controller: AbortController) {
  const timer = setTimeout(() => controller.abort(), LOBBY_READ_TIMEOUT_MS);
  let onAbort: (() => void) | undefined;
  const clear = () => {
    clearTimeout(timer);
    if (onAbort) {
      controller.signal.removeEventListener('abort', onAbort);
      onAbort = undefined;
    }
  };
  const stopped = new Promise<never>((_, reject) => {
    onAbort = () => {
      clear();
      reject(new Error('Lobby read stopped'));
    };
    if (controller.signal.aborted) {
      onAbort();
      return;
    }
    controller.signal.addEventListener('abort', onAbort, { once: true });
  });
  void stopped.catch(() => undefined);
  return {
    bounded: <T>(request: Promise<T>) => Promise.race([request, stopped]),
    clear,
  };
}

// A room ID is used as a single path segment for both reads and navigation.
function usableRoomId(id: unknown): id is string {
  return typeof id === 'string' && id !== '.' && id !== '..' && /^[A-Za-z0-9._~-]{1,64}$/.test(id);
}

function usableRoom(game: Game | GameSummary) {
  return (
    usableRoomId(game?.id) &&
    typeof game.boardType === 'string' &&
    Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, game.boardType)
  );
}

// HTTP rows, socket announcements and refreshed seats all reach the same
// card. Do not offer a seat with unreadable terms. A rating is display-only.
function readRoomCard(game: Game): Game | undefined {
  if (
    !usableRoom(game) ||
    !Number.isInteger(game.maxPlayers) ||
    game.maxPlayers < 2 ||
    game.maxPlayers > 4
  )
    return;
  const { timeControl: clock, player1: host, createdAt } = game;
  if (
    clock != null &&
    (!Number.isFinite(clock.initialTime) ||
      clock.initialTime < 0 ||
      !Number.isFinite(clock.increment) ||
      clock.increment < 0)
  )
    return;
  if (
    createdAt != null &&
    !(createdAt instanceof Date) &&
    typeof createdAt !== 'string' &&
    typeof createdAt !== 'number'
  )
    return;
  let card = game;
  if (host != null) {
    if (
      typeof host !== 'object' ||
      Array.isArray(host) ||
      (host.username != null && typeof host.username !== 'string')
    )
      return;
    if (host.rating != null && !Number.isFinite(host.rating)) {
      const player1 = { ...host };
      delete player1.rating;
      card = { ...game, player1 };
    }
  }
  // A bad link must not prevent the host from returning to their room.
  if (game.inviteCode != null && !InviteCodeSchema.safeParse(game.inviteCode).success) {
    card = { ...card };
    delete card.inviteCode;
  }
  return card;
}

// A page can shift between requests. An ID-only row and a profile
// can still confirm the same offer, but a different guest changes Cancel to Leave.
function sameWaitingSeat(first: Game, next: Game) {
  const a = readRoomCard(first);
  const b = readRoomCard(next);
  if (
    !a ||
    !b ||
    a.status !== b.status ||
    a.isRated !== b.isRated ||
    a.allowSpectators !== b.allowSpectators ||
    a.inviteCode !== b.inviteCode
  )
    return false;
  const left = roomSeats(a);
  const right = roomSeats(b);
  return left && right && roomSeatKey(a, left) === roomSeatKey(b, right);
}

// Compare rows before filtering out damaged cards. A third copy cannot
// resolve two different offers in the same response.
function waitingSeatIndex() {
  const rows = new Map<string, Game>();
  const disputed = new Set<string>();
  function remember(games: Game[]) {
    for (const game of games) {
      if (!usableRoomId(game?.id)) continue;
      const previous = rows.get(game.id);
      if (!previous) rows.set(game.id, game);
      else if (!sameWaitingSeat(previous, game)) disputed.add(game.id);
    }
  }
  return { rows, disputed, remember };
}

type ResumeCard = Omit<GameSummary, 'playerCount' | 'moveCount'> & {
  playerCount: number | '?';
  moveCount: number | '?';
};

// Counts are display-only. Keep the link even if an older response omitted
// a count. The card still needs a timestamp it can format without coercing objects.
function readResumeCard(game: GameSummary): ResumeCard | undefined {
  if (!usableRoom(game)) return;
  const createdAt: unknown = game.createdAt;
  if (
    !(
      createdAt instanceof Date ||
      typeof createdAt === 'string' ||
      typeof createdAt === 'number'
    ) ||
    !Number.isFinite(new Date(createdAt).getTime())
  )
    return;

  const { playerCount, moveCount, maxPlayers } = game;
  const seats = Number.isInteger(maxPlayers) && maxPlayers >= 2 && maxPlayers <= 4 ? maxPlayers : 4;
  return {
    ...game,
    playerCount:
      Number.isInteger(playerCount) && playerCount > 0 && playerCount <= seats ? playerCount : '?',
    moveCount: Number.isSafeInteger(moveCount) && moveCount >= 0 ? moveCount : '?',
  };
}

// A malformed list should not block its siblings. Distinguish an unreadable
// active list from a real empty one so it cannot erase a player's resume links.
function lobbyRows<T, Row>(
  list: { games: T[] } | undefined,
  source: 'public' | 'own' | 'active',
  read: (game: T) => Row | undefined
): { games: Row[]; incomplete: boolean } | undefined {
  const rows = list?.games;
  if (!Array.isArray(rows)) {
    console.error(`Invalid ${source} lobby list`);
    return;
  }
  const valid = rows.map(read).filter((game): game is Row => game !== undefined);
  if (valid.length !== rows.length) {
    console.error(`Invalid rows in ${source} lobby list`);
    if (!valid.length) return;
  }
  return { games: valid, incomplete: valid.length !== rows.length };
}

// The route uses offsets in newest-first order. If a concurrent change shifts
// a page, keep usable links and offer Refresh rather than chasing a moving end.
function activePageStatus(
  { games, pagination }: UserGamesResponse,
  offset: number,
  limit: number,
  expectedTotal: number | undefined,
  distinctGames: number
) {
  if (!pagination) return offset === 0 ? 'done' : 'incomplete';
  const { total, hasMore } = pagination;
  const end = offset + games.length;
  const more = end < total;
  if (
    pagination.offset !== offset ||
    pagination.limit !== limit ||
    !Number.isSafeInteger(total) ||
    (expectedTotal !== undefined && total !== expectedTotal) ||
    end !== Math.min(offset + limit, total) ||
    (hasMore ?? false) !== more ||
    ((offset > 0 || more) && distinctGames !== end)
  )
    return 'incomplete';
  return more ? 'more' : 'done';
}

type LobbyActions = {
  refreshActive: () => boolean;
  refresh: (uncertainRoomId?: string) => Promise<void>;
  remove: (id: string) => void;
};
type WaitingRooms = {
  publicLimit: number | null;
  availableGames: Game[];
  personalRoomIds: ReadonlySet<string>;
  checkingSeatIds: ReadonlySet<string>;
  missingSeatIds: ReadonlySet<string>;
};
function emptyWaitingRooms(): WaitingRooms {
  return {
    publicLimit: null,
    availableGames: [],
    personalRoomIds: new Set(),
    checkingSeatIds: new Set(),
    missingSeatIds: new Set(),
  };
}

export function useLobbyGames(userId: string) {
  const [activeGames, setActiveGames] = useState<ResumeCard[]>([]);
  const [
    { publicLimit, availableGames, personalRoomIds, checkingSeatIds, missingSeatIds },
    setWaitingRooms,
  ] = useState(emptyWaitingRooms);
  const [isLoadingGames, setLoading] = useState(true);
  const [isCheckingActive, setCheckingActive] = useState(false);
  const [isRefreshingGames, setRefreshing] = useState(false);
  const [roomsIncomplete, setRoomsIncomplete] = useState(false);
  const [activeIncomplete, setActiveIncomplete] = useState(false);
  const [updatesPaused, setUpdatesPaused] = useState(false);
  // Retired callers must not pick up a new account's action handlers,
  // including after signing back into the original account.
  const session = useMemo(() => ({ userId, actions: createRef<LobbyActions>() }), [userId]);
  const [listOwner, setListOwner] = useState(session);
  useEffect(() => {
    const { userId, actions } = session;
    setListOwner(session);
    setCheckingActive(false);
    let viewerSession: number | null = null;
    let closed = false;
    // A late room update must not offer Join or Leave alongside Resume.
    // Keep the last successful active list through failed refreshes, just as
    // the resume links themselves survive until that list is replaced.
    let activeRooms = new Map<string, ResumeCard | undefined>();
    const waitingSeats = new Set<string>();
    let subscribed = false;
    let activeReadPredatesSubscription = false;
    let activeNotices: Map<string, 'started' | 'cancelled'> | undefined;
    let activeOnly: AbortController | undefined;
    let loading: Map<string, 'updated' | 'start'> | undefined;
    let lists: AbortController | undefined;
    const pending = new Map<string, AbortController>();
    function stopSeatReads() {
      for (const read of pending.values()) read.abort();
      pending.clear();
    }
    function stopActiveRead() {
      activeNotices = undefined;
      activeOnly?.abort();
      activeOnly = undefined;
    }
    setWaitingRooms(emptyWaitingRooms());
    setActiveGames([]);
    setLoading(true);
    setRefreshing(false);
    setRoomsIncomplete(false);
    setActiveIncomplete(false);
    setUpdatesPaused(false);

    // A seat lookup or the first completed list can observe a sign-out while
    // other reads are still pending. Retire the entire batch, including any
    // cards that completed earlier, before a later sign-in can revive them.
    function checkViewer(action: 'refresh' | 'read') {
      if (!userId) return true; // Public list only.
      const current = gameViewerSession(userId);
      if (current === null || (viewerSession !== null && current !== viewerSession)) {
        lists?.abort();
        lists = undefined;
        loading = undefined;
        stopActiveRead();
        stopSeatReads();
        activeRooms.clear();
        waitingSeats.clear();
        setWaitingRooms(emptyWaitingRooms());
        setActiveGames([]);
        setLoading(false);
        setRefreshing(false);
        setRoomsIncomplete(true);
        setActiveIncomplete(true);
        setCheckingActive(false);
        viewerSession = null;
      }
      // Only a fresh list request may adopt a new session.
      if (action === 'refresh') viewerSession = current;
      return viewerSession !== null;
    }

    function rememberSeat(id: string, game?: Game) {
      if (game?.status === 'waiting' && roomSeats(game)?.humanIds.includes(userId)) {
        waitingSeats.add(id);
      } else {
        waitingSeats.delete(id);
      }
    }

    // A live update after a list request takes precedence over that list.
    // A newer event also invalidates an outstanding lookup of the same room.
    function replace(id: string, game?: Game, missing = false) {
      if (closed) return;
      loading?.set(id, 'updated');
      pending.get(id)?.abort();
      pending.delete(id);
      const waiting = game?.status === 'waiting' && !activeRooms.has(id) ? game : undefined;
      // A failed lookup withdraws the card without disproving the seat.
      if (!missing) rememberSeat(id, waiting);
      setWaitingRooms((previous) => {
        const rest = previous.availableGames.filter((g) => g.id !== id);
        const personal = new Set(previous.personalRoomIds);
        personal.delete(id);
        const checking = new Set(previous.checkingSeatIds);
        checking.delete(id);
        const unresolved = new Set(previous.missingSeatIds);
        if (missing) unresolved.add(id);
        else unresolved.delete(id);
        return {
          publicLimit: previous.publicLimit,
          availableGames: waiting ? [waiting, ...rest] : rest,
          personalRoomIds: personal,
          checkingSeatIds: checking,
          missingSeatIds: unresolved,
        };
      });
    }

    function pauseSeatActions(gameId: string) {
      setWaitingRooms((previous) => ({
        ...previous,
        checkingSeatIds: new Set(previous.checkingSeatIds).add(gameId),
      }));
    }

    // A public cancellation can follow a resignation. The other players
    // may still be playing, so confirm against this account's active list.
    async function readActive(
      signal: AbortSignal,
      bounded: ReturnType<typeof lobbyDeadline>['bounded']
    ) {
      const notices = new Map<string, 'started' | 'cancelled'>();
      activeReadPredatesSubscription = !subscribed;
      activeNotices = notices;
      setCheckingActive(true);
      try {
        const live = new Map<string, ResumeCard | undefined>();
        let incomplete = false;
        let offset = 0;
        let total: number | undefined;
        // Keep the usual small first read. Older pages share its deadline and viewer.
        for (;;) {
          const limit = offset === 0 ? 20 : 100;
          const result = await bounded(
            gameApi.getUserGames(
              userId,
              { status: 'active', limit, ...(offset ? { offset } : {}), signal },
              userId
            )
          );
          if (closed || notices !== activeNotices || !checkViewer('read')) return;
          // A missing or repeated identity can hide an earlier game even on
          // a single page. A bad display field alone still identifies the seat.
          let uncertain = false;
          const list = lobbyRows(result, 'active', (game) => {
            if (!usableRoomId(game?.id)) {
              uncertain = true;
              return undefined;
            }
            if (game.status !== 'active') {
              if (game.status === 'waiting' || CLOSED_ROOM_STATUSES.includes(game.status)) {
                activeRooms.delete(game.id);
                return readResumeCard(game);
              }
              uncertain = true;
              return undefined;
            }
            const card = readResumeCard(game);
            // Even an unreadable active card retires stale Join and Leave.
            uncertain ||= live.has(game.id);
            live.set(game.id, card ?? live.get(game.id) ?? activeRooms.get(game.id));
            replace(game.id);
            return card;
          });
          const page =
            list && !uncertain
              ? activePageStatus(result, offset, limit, total, live.size)
              : 'incomplete';
          incomplete ||= !list || list.incomplete || page === 'incomplete';
          setActiveIncomplete(incomplete);
          // Show new links immediately. Only a complete read can retire older links.
          activeRooms = page === 'done' ? live : new Map([...activeRooms, ...live]);
          setActiveGames(
            [...activeRooms.values()].filter((card): card is ResumeCard => card !== undefined)
          );
          if (page !== 'more') return;
          total = result.pagination.total;
          offset += limit;
        }
      } catch (error) {
        if (!closed && notices === activeNotices && checkViewer('read')) setActiveIncomplete(true);
        throw error;
      } finally {
        if (!closed && notices === activeNotices && checkViewer('read')) {
          activeNotices = undefined;
          setCheckingActive(false);
          // A personal read can straddle a public start or cancellation.
          // Check once more only if it missed a change for this viewer.
          if ([...notices].some(([id, event]) => activeRooms.has(id) !== (event === 'started'))) {
            void recheckActive();
          } else confirmResumeLinks();
        }
      }
    }

    // A resignation just before subscribe leaves no notice to invalidate Resume.
    // Let any pending list finish first so a waiting-seat refresh can cover both.
    function confirmResumeLinks() {
      if (!subscribed || !activeReadPredatesSubscription || loading || activeNotices) return;
      if (activeRooms.size > 0 && storedAccount() === userId) void recheckActive();
    }

    async function recheckActive() {
      const controller = new AbortController();
      activeOnly = controller;
      const { bounded, clear } = lobbyDeadline(controller);
      try {
        await readActive(controller.signal, bounded);
      } catch (reason) {
        if (!closed && activeOnly === controller)
          console.error('Failed to fetch active games:', reason);
      } finally {
        clear();
        if (activeOnly === controller) activeOnly = undefined;
      }
    }

    // The personal start notification is best effort. A public start
    // can prompt a read for a seated viewer, but cannot grant Resume.
    function checkStart(id: string) {
      if (activeNotices) activeNotices.set(id, 'started');
      else void recheckActive();
    }

    function started(id: string, detail?: Game) {
      const seated =
        waitingSeats.has(id) || (detail && roomSeats(detail)?.humanIds.includes(userId));
      replace(id);
      if (activeRooms.has(id)) return;
      if (seated) checkStart(id);
      else loading?.set(id, 'start');
    }

    async function refresh(uncertainRoomId?: string) {
      const beforeSubscription = !subscribed;
      if (closed || !checkViewer('refresh')) return;
      setRefreshing(true);
      stopActiveRead();
      // A join or departure can commit after its response is lost.
      // Pause that seat until the list or a live update wins.
      if (uncertainRoomId) pauseSeatActions(uncertainRoomId);
      lists?.abort();
      const controller = new AbortController();
      lists = controller;
      const { signal } = controller;
      const changed = new Map<string, 'updated' | 'start'>();
      loading = changed;
      stopSeatReads();

      // One deadline for the batch. Keep completed lists even if a sibling stalls.
      const { bounded, clear } = lobbyDeadline(controller);
      // Public discovery excludes participants. Fetch the signed-in
      // player's own waiting rooms separately, including private invitations.
      const personalSeats = waitingSeatIndex();
      let ownPartial = false;
      async function readOwn() {
        const first = await bounded(gameApi.getGames({ status: 'waiting', signal }, userId));
        if (!Array.isArray(first?.games)) return first;
        const { total, totalPages } = first;
        personalSeats.remember(first.games);
        if (!(totalPages > 1)) {
          // Older servers can count after reading the rows. Keep usable
          // seats, but offer Refresh if even a single page lost a room.
          // Unpaged lists and either empty-page convention are supported.
          const size = first.games.length;
          ownPartial =
            personalSeats.rows.size !== size ||
            (first.page !== undefined && first.page !== 1) ||
            (total !== undefined && total !== size) ||
            (totalPages !== undefined && totalPages !== 1 && !(totalPages === 0 && size === 0));
          return first;
        }

        // getGames translates a one-based page into an offset. Keep the default
        // page size and merge only contiguous pages before applying socket changes.
        const limit = 20;
        const games = first.games.slice();
        ownPartial = true;
        if (
          first.page !== 1 ||
          games.length !== limit ||
          !Number.isSafeInteger(total) ||
          totalPages !== Math.ceil(total / limit)
        )
          return { games };
        for (let page = 2; page <= totalPages; page++) {
          if (closed || changed !== loading || signal.aborted || !checkViewer('read'))
            return { games };
          try {
            const next = await bounded(
              gameApi.getGames({ status: 'waiting', page, limit, signal }, userId)
            );
            // Even a rejected continuation can contradict an earlier seat.
            if (!Array.isArray(next?.games)) return { games };
            personalSeats.remember(next.games);
            if (
              next.page !== page ||
              next.total !== total ||
              next.totalPages !== totalPages ||
              next.games.length !== Math.min(limit, total - games.length)
            )
              return { games };
            if (personalSeats.rows.size !== games.length + next.games.length) return { games };
            games.push(...next.games);
          } catch {
            // A lost page must not hide already confirmed seats.
            return { games };
          }
        }
        ownPartial = false;
        return { games };
      }
      const [available, own, active] = await Promise.allSettled([
        bounded(
          gameApi.getAvailableGames({ signal, limit: PUBLIC_GAME_LIMIT }, userId || undefined)
        ),
        userId ? readOwn() : Promise.resolve(undefined),
        userId ? readActive(signal, bounded) : Promise.resolve(undefined),
      ]);
      clear();
      if (closed || changed !== loading || !checkViewer('read')) return;
      lists = undefined;
      loading = undefined;
      if (active.status === 'rejected')
        console.error('Failed to fetch active games:', active.reason);
      const publicGames = available.status === 'fulfilled' ? available.value?.games : undefined;
      const discovery = waitingSeatIndex();
      if (Array.isArray(publicGames)) discovery.remember(publicGames);
      const byId = new Map<string, Game>();
      const personal = new Set<string>();
      let incomplete = ownPartial;
      for (const [source, result] of [
        ['public', available],
        ['own', own],
      ] as const) {
        if (source === 'own' && !userId) continue;
        if (result.status === 'rejected') {
          incomplete = true;
          console.error('Failed to fetch games:', result.reason);
          continue;
        }
        const rooms = lobbyRows(result.value, source, readRoomCard);
        if (!rooms || rooms.incomplete) incomplete = true;
        for (const game of rooms?.games ?? []) {
          if (activeRooms.has(game.id)) continue;
          if (!changed.has(game.id)) {
            if (personalSeats.disputed.has(game.id)) continue;
            if (source === 'public' && discovery.disputed.has(game.id)) {
              // An independent personal row can still confirm this seat.
              if (!personalSeats.rows.has(game.id)) incomplete = true;
              continue;
            }
            // The personal endpoint selects participants only. Keep that
            // distinction until a new list or live update replaces the row.
            if (source === 'own') personal.add(game.id);
            byId.set(game.id, game);
          } else if (
            changed.get(game.id) === 'start' &&
            roomSeats(game)?.humanIds.includes(userId)
          ) {
            // The initial list may be our first evidence of a seat.
            checkStart(game.id);
          }
        }
      }
      // Even an unreadable row or rejected personal page can rule out a
      // public Join. Only confirmed rows can supply a replacement action.
      // Socket updates are merged separately and still take precedence.
      for (const id of personalSeats.rows.keys()) {
        if (!personal.has(id)) byId.delete(id);
      }
      for (const id of waitingSeats) {
        if (!changed.has(id)) waitingSeats.delete(id);
      }
      for (const game of byId.values()) rememberSeat(game.id, game);
      const checking = new Set(pending.keys());
      setWaitingRooms((previous) => ({
        publicLimit:
          Array.isArray(publicGames) && publicGames.length >= PUBLIC_GAME_LIMIT
            ? PUBLIC_GAME_LIMIT
            : null,
        personalRoomIds: personal,
        checkingSeatIds: checking,
        // An older list cannot resolve a seat lookup that failed after it started.
        missingSeatIds: new Set([...previous.missingSeatIds].filter((id) => changed.has(id))),
        availableGames: [
          ...previous.availableGames.filter((g) => changed.has(g.id)),
          ...byId.values(),
        ],
      }));
      setRoomsIncomplete(incomplete);
      setRefreshing(false);
      setLoading(false);

      // The first response can arrive after the socket connects but still
      // predate it. Check only seats from that read, not newer live updates.
      if (beforeSubscription && subscribed && [...byId.keys()].some((id) => waitingSeats.has(id))) {
        void recheckSeats('personal');
      } else confirmResumeLinks();
    }

    // Pause only cards already on screen. A newer socket update can
    // confirm an individual room before the replacement lists arrive.
    function recheckSeats(scope: 'all' | 'personal') {
      // A game can start in a public room too. The personal notice
      // names no room, so pause our seats but leave discovery usable.
      const seated = new Set(waitingSeats);
      setWaitingRooms((previous) => {
        const checking = new Set(previous.checkingSeatIds);
        for (const game of previous.availableGames) {
          if (scope === 'all' || !game.allowSpectators || seated.has(game.id))
            checking.add(game.id);
        }
        return { ...previous, checkingSeatIds: checking };
      });
      return refresh();
    }

    async function refreshSeats(event: { gameId: string }) {
      if (closed || !usableRoomId(event?.gameId) || !checkViewer('read')) return;
      const { gameId } = event;
      // The count alone cannot identify the new host after a departure.
      pending.get(gameId)?.abort();
      const request = new AbortController();
      pending.set(gameId, request);
      pauseSeatActions(gameId);
      const { bounded, clear } = lobbyDeadline(request);
      let game: Game | undefined;
      let gone = false;
      try {
        game = await bounded(gameApi.getGame(gameId, request.signal, userId || undefined));
      } catch (error) {
        // A missing route or a timeout does not confirm that the room is gone.
        const status = (error as { response?: { status?: number } } | null)?.response?.status;
        const code = extractErrorCode(error);
        gone = status === 404 && (code === 'GAME_NOT_FOUND' || code === 'RESOURCE_GAME_NOT_FOUND');
      } finally {
        clear();
      }
      if (pending.get(gameId) !== request || !checkViewer('read')) return;
      pending.delete(gameId);
      const matched = game?.id === gameId ? game : undefined;
      if (matched?.status === 'active') {
        started(gameId, matched);
        return;
      }
      const waiting = matched?.status === 'waiting' ? readRoomCard(matched) : undefined;
      const noLongerWaiting = matched && CLOSED_ROOM_STATUSES.includes(matched.status);
      // Withdraw stale actions in every case. Keep Refresh available if the
      // lookup could not establish whether this room is still waiting.
      replace(gameId, waiting, !waiting && !gone && !noLongerWaiting && !activeRooms.has(gameId));
    }

    actions.current = {
      refresh,
      remove: replace,
      refreshActive: () => {
        if (closed || !userId || !checkViewer('read')) return false;
        // A list already in flight may predate the match. Replace just the
        // personal read without interrupting any waiting-room seat checks.
        activeOnly?.abort();
        void recheckActive();
        return true;
      },
    };
    void refresh();
    // Live updates are optional. A blocked storage read or a partial socket
    // setup must not strand the list requests or prevent manual refresh.
    let stopSocket: (() => void) | undefined;
    function unavailable() {
      if (!closed) setUpdatesPaused(true);
      console.error('Lobby socket error:', 'Live updates unavailable');
    }
    function startSocket() {
      const token = localStorage.getItem('token');
      if (!userId) return;
      if (!token || tokenAccount(token) !== userId) {
        setUpdatesPaused(true);
        return;
      }
      const socket: Socket<ServerToClientEvents, ClientToServerEvents> = io(getSocketBaseUrl(), {
        transports: ['websocket', 'polling'],
        auth: { token },
      });
      let refreshOnConnect = false;
      let retired = false;
      // A storage event can trail a connection or a queued notification.
      // Retire the old listeners permanently, even if this user signs back in.
      const keepViewer = (account: string | undefined) => {
        if (retired || closed) return false;
        if (checkViewer('read') && account === userId) return true;
        setUpdatesPaused(true);
        socket.auth = {};
        stopSocket?.();
        return false;
      };
      const current = () => keepViewer(storedAccount());
      const allowRetry = (next: string | null) => keepViewer(next ? tokenAccount(next) : undefined);
      const interrupted = () => {
        if (!current()) return;
        refreshOnConnect = true;
        setUpdatesPaused(true);
      };
      const connected = () => {
        if (!current()) return;
        try {
          socket.emit('lobby:subscribe');
        } catch {
          unavailable();
          stopSocket?.();
          return;
        }
        setUpdatesPaused(false);
        // Subscribing does not replay starts or departures missed offline,
        // including during a retry before the first successful subscription.
        subscribed = true;
        if (refreshOnConnect) void recheckSeats('all');
        // Even a successful first handshake can miss the start of a
        // waiting game that HTTP already showed to its player.
        else if (waitingSeats.size > 0) void recheckSeats('personal');
        else confirmResumeLinks();
        refreshOnConnect = true;
      };
      const changed = () => (current() ? recheckSeats('personal') : undefined);
      const joined = (event: { gameId: string }) => (current() ? refreshSeats(event) : undefined);
      const created = (game: Game) => {
        if (!current()) return;
        const room = readRoomCard(game);
        if (room) replace(room.id, room);
      };
      const onStart = (event: { gameId: string }) => {
        if (current() && usableRoomId(event?.gameId)) started(event.gameId);
      };
      const cancelled = (event: { gameId: string }) => {
        if (!current() || !usableRoomId(event?.gameId)) return;
        replace(event.gameId);
        if (activeNotices) activeNotices.set(event.gameId, 'cancelled');
        else if (activeRooms.has(event.gameId)) void recheckActive();
      };

      // Install cleanup before attaching the first callback. Each release
      // runs even when a preceding transport operation fails.
      const detach: Array<() => void> = [
        () => socket.off?.('connect', connected),
        () => socket.off?.('disconnect', interrupted),
        () => socket.off?.('lobby:my_games_changed', changed),
        () => socket.off?.('lobby:game_created', created),
        () => socket.off?.('lobby:game_joined', joined),
        () => socket.off?.('lobby:game_started', onStart),
        () => socket.off?.('lobby:game_cancelled', cancelled),
      ];
      stopSocket = () => {
        if (retired) return;
        retired = true;
        let failed = false;
        for (const release of [
          ...detach,
          () => socket.emit('lobby:unsubscribe'),
          () => socket.disconnect(),
        ]) {
          try {
            release();
          } catch {
            failed = true;
          }
        }
        if (failed) unavailable();
      };

      socket.on('connect', connected);
      socket.on('disconnect', interrupted);
      detach.push(
        bindSocketSession(
          socket,
          (err) => {
            interrupted();
            if (!closed && !retired) console.error('Lobby socket error:', err);
          },
          interrupted,
          allowRetry
        )
      );
      socket.on('lobby:my_games_changed', changed);
      socket.on('lobby:game_created', created);
      socket.on('lobby:game_joined', joined);
      socket.on('lobby:game_started', onStart);
      socket.on('lobby:game_cancelled', cancelled);
    }

    try {
      startSocket();
    } catch {
      unavailable();
      stopSocket?.();
    }
    return () => {
      closed = true;
      stopActiveRead();
      lists?.abort();
      actions.current = null;
      stopSeatReads();
      stopSocket?.();
    };
  }, [session]);
  // Account changes render before the effect clears the previous lists.
  const current = listOwner === session;
  return {
    availableGames: current ? availableGames : [],
    personalRoomIds: current ? personalRoomIds : new Set<string>(),
    checkingSeatIds: current ? checkingSeatIds : new Set<string>(),
    activeGames: current ? activeGames : [],
    isLoadingGames: !current || isLoadingGames,
    isRefreshingGames: current && isRefreshingGames,
    isCheckingActive: current && isCheckingActive,
    publicLimit: current ? publicLimit : null,
    roomsIncomplete: current && (roomsIncomplete || missingSeatIds.size > 0),
    activeIncomplete: current && activeIncomplete,
    updatesPaused: current && updatesPaused,
    fetchAvailableGames: (uncertainRoomId?: string) =>
      session.actions.current?.refresh(uncertainRoomId),
    refreshActiveGames: () => session.actions.current?.refreshActive(),
    removeGame: (id: string) => session.actions.current?.remove(id),
  };
}
