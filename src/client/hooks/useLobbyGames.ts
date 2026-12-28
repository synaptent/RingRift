import { createRef, useEffect, useMemo, useState } from 'react';
import { io, type Socket } from 'socket.io-client';
import { BOARD_CONFIGS, type Game } from '../../shared/types/game';
import { InviteCodeSchema } from '../../shared/validation/schemas';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';
import { gameApi, gameViewerSession, type GameSummary } from '../services/api';
import { bindSocketSession } from '../services/socketSession';
import { extractErrorCode } from '../utils/errorReporting';
import { getSocketBaseUrl } from '../utils/socketBaseUrl';
import { storedAccount, tokenAccount } from '../utils/tokenAccount';

const LOBBY_READ_TIMEOUT_MS = 15_000;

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

type LobbyActions = {
  refresh: (uncertainRoomId?: string) => Promise<void>;
  remove: (id: string) => void;
};
type WaitingRooms = {
  availableGames: Game[];
  checkingSeatIds: ReadonlySet<string>;
  missingSeatIds: ReadonlySet<string>;
};
function emptyWaitingRooms(): WaitingRooms {
  return { availableGames: [], checkingSeatIds: new Set(), missingSeatIds: new Set() };
}

export function useLobbyGames(userId: string) {
  const [activeGames, setActiveGames] = useState<ResumeCard[]>([]);
  const [{ availableGames, checkingSeatIds, missingSeatIds }, setWaitingRooms] =
    useState(emptyWaitingRooms);
  const [isLoadingGames, setLoading] = useState(true);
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
    let viewerSession: number | null = null;
    let closed = false;
    // A late room update must not offer Join or Leave alongside Resume.
    // Keep the last successful active list through failed refreshes, just as
    // the resume links themselves survive until that list is replaced.
    let activeIds = new Set<string>();
    let cancellationsDuringRead: Set<string> | undefined;
    let activeOnly: AbortController | undefined;
    let loading: Set<string> | undefined;
    let lists: AbortController | undefined;
    const pending = new Map<string, AbortController>();
    function stopSeatReads() {
      for (const read of pending.values()) read.abort();
      pending.clear();
    }
    function stopActiveRead() {
      cancellationsDuringRead = undefined;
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
        activeIds.clear();
        setWaitingRooms(emptyWaitingRooms());
        setActiveGames([]);
        setLoading(false);
        setRefreshing(false);
        setRoomsIncomplete(true);
        setActiveIncomplete(true);
        viewerSession = null;
      }
      // Only a fresh list request may adopt a new session.
      if (action === 'refresh') viewerSession = current;
      return viewerSession !== null;
    }

    // A live update after a list request takes precedence over that list.
    // A newer event also invalidates an outstanding lookup of the same room.
    function replace(id: string, game?: Game, missing = false) {
      if (closed) return;
      loading?.add(id);
      pending.get(id)?.abort();
      pending.delete(id);
      const waiting = game?.status === 'waiting' && !activeIds.has(id) ? game : undefined;
      setWaitingRooms((previous) => {
        const rest = previous.availableGames.filter((g) => g.id !== id);
        const checking = new Set(previous.checkingSeatIds);
        checking.delete(id);
        const unresolved = new Set(previous.missingSeatIds);
        if (missing) unresolved.add(id);
        else unresolved.delete(id);
        return {
          availableGames: waiting ? [waiting, ...rest] : rest,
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
      const notices = new Set<string>();
      cancellationsDuringRead = notices;
      try {
        const result = await bounded(
          gameApi.getUserGames(userId, { status: 'active', limit: 20, signal }, userId)
        );
        if (closed || notices !== cancellationsDuringRead || !checkViewer('read')) return;
        const list = lobbyRows(result, 'active', readResumeCard);
        setActiveIncomplete(list?.incomplete ?? true);
        if (!list) return;
        const live = list.games.filter((game) => game.status === 'active');
        // Show Resume and retire waiting controls even if discovery stalls.
        activeIds = new Set(live.map((game) => game.id));
        for (const game of live) replace(game.id);
        setActiveGames(live);
      } catch (error) {
        if (!closed && notices === cancellationsDuringRead && checkViewer('read'))
          setActiveIncomplete(true);
        throw error;
      } finally {
        if (!closed && notices === cancellationsDuringRead && checkViewer('read')) {
          cancellationsDuringRead = undefined;
          // A personal refresh often cleared the game already. Only check
          // again if a Resume affected by a later notice survived the read.
          if ([...activeIds].some((id) => notices.has(id))) void recheckActive();
        }
      }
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

    async function refresh(uncertainRoomId?: string) {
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
      const changed = new Set<string>();
      loading = changed;
      stopSeatReads();

      // One deadline for the batch. Keep completed lists even if a sibling stalls.
      const { bounded, clear } = lobbyDeadline(controller);
      // Public discovery excludes participants. Fetch the signed-in
      // player's own waiting rooms separately, including private invitations.
      const [available, own, active] = await Promise.allSettled([
        bounded(gameApi.getAvailableGames({ signal }, userId || undefined)),
        userId
          ? bounded(gameApi.getGames({ status: 'waiting', signal }, userId))
          : Promise.resolve(undefined),
        userId ? readActive(signal, bounded) : Promise.resolve(undefined),
      ]);
      clear();
      if (closed || changed !== loading || !checkViewer('read')) return;
      lists = undefined;
      loading = undefined;
      if (active.status === 'rejected')
        console.error('Failed to fetch active games:', active.reason);
      const byId = new Map<string, Game>();
      let incomplete = false;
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
          if (!changed.has(game.id) && !activeIds.has(game.id)) byId.set(game.id, game);
        }
      }
      const checking = new Set(pending.keys());
      setWaitingRooms((previous) => ({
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
    }

    // Pause only cards already on screen. A newer socket update can
    // confirm an individual room before the replacement lists arrive.
    function recheckSeats(scope: 'all' | 'private') {
      setWaitingRooms((previous) => {
        const checking = new Set(previous.checkingSeatIds);
        for (const game of previous.availableGames) {
          if (scope === 'all' || !game.allowSpectators) checking.add(game.id);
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
      const waiting = matched?.status === 'waiting' ? readRoomCard(matched) : undefined;
      const noLongerWaiting =
        matched &&
        ['active', 'finished', 'paused', 'abandoned', 'completed'].includes(matched.status);
      // Withdraw stale actions in every case. Keep Refresh available if the
      // lookup could not establish whether this room is still waiting.
      replace(gameId, waiting, !waiting && !gone && !noLongerWaiting && !activeIds.has(gameId));
    }

    actions.current = { refresh, remove: replace };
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
        if (refreshOnConnect) void recheckSeats('all');
        refreshOnConnect = true;
      };
      const changed = () => (current() ? recheckSeats('private') : undefined);
      const joined = (event: { gameId: string }) => (current() ? refreshSeats(event) : undefined);
      const created = (game: Game) => {
        if (!current()) return;
        const room = readRoomCard(game);
        if (room) replace(room.id, room);
      };
      const removed = (event: { gameId: string }) => {
        if (current() && usableRoomId(event?.gameId)) replace(event.gameId);
      };
      const cancelled = (event: { gameId: string }) => {
        if (!current() || !usableRoomId(event?.gameId)) return;
        replace(event.gameId);
        if (cancellationsDuringRead) cancellationsDuringRead.add(event.gameId);
        else if (activeIds.has(event.gameId)) void recheckActive();
      };

      // Install cleanup before attaching the first callback. Each release
      // runs even when a preceding transport operation fails.
      const detach: Array<() => void> = [
        () => socket.off?.('connect', connected),
        () => socket.off?.('disconnect', interrupted),
        () => socket.off?.('lobby:my_games_changed', changed),
        () => socket.off?.('lobby:game_created', created),
        () => socket.off?.('lobby:game_joined', joined),
        () => socket.off?.('lobby:game_started', removed),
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
      socket.on('lobby:game_started', removed);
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
    checkingSeatIds: current ? checkingSeatIds : new Set<string>(),
    activeGames: current ? activeGames : [],
    isLoadingGames: !current || isLoadingGames,
    isRefreshingGames: current && isRefreshingGames,
    roomsIncomplete: current && (roomsIncomplete || missingSeatIds.size > 0),
    activeIncomplete: current && activeIncomplete,
    updatesPaused: current && updatesPaused,
    fetchAvailableGames: (uncertainRoomId?: string) =>
      session.actions.current?.refresh(uncertainRoomId),
    removeGame: (id: string) => session.actions.current?.remove(id),
  };
}
