import { createRef, useEffect, useMemo, useState } from 'react';
import { io, type Socket } from 'socket.io-client';
import { BOARD_CONFIGS, type Game } from '../../shared/types/game';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';
import { gameApi, type GameSummary } from '../services/api';
import { bindSocketSession } from '../services/socketSession';
import { getSocketBaseUrl } from '../utils/socketBaseUrl';

const LOBBY_LIST_TIMEOUT_MS = 15_000;

// A malformed list should not block its siblings. Distinguish an unreadable
// active list from a real empty one so it cannot erase a player's resume links.
function lobbyRows<T extends Game | GameSummary>(
  list: { games: T[] } | undefined,
  source: 'public' | 'own' | 'active'
): T[] | undefined {
  const rows = list?.games;
  if (!Array.isArray(rows)) {
    console.error(`Invalid ${source} lobby list`);
    return;
  }
  const valid = rows.filter(
    (game) =>
      typeof game?.id === 'string' &&
      game.id.trim().length > 0 &&
      typeof game.boardType === 'string' &&
      Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, game.boardType)
  );
  if (valid.length !== rows.length) {
    console.error(`Invalid rows in ${source} lobby list`);
    if (!valid.length) return;
  }
  return valid;
}

type LobbyActions = { refresh: () => Promise<void>; remove: (id: string) => void };

export function useLobbyGames(userId: string) {
  const [activeGames, setActiveGames] = useState<GameSummary[]>([]);
  const [availableGames, setAvailableGames] = useState<Game[]>([]);
  const [isLoadingGames, setLoading] = useState(true);
  // Retired callers must not pick up a new account's action handlers,
  // including after signing back into the original account.
  const session = useMemo(() => ({ userId, actions: createRef<LobbyActions>() }), [userId]);
  const [listOwner, setListOwner] = useState(session);
  useEffect(() => {
    const { userId, actions } = session;
    setListOwner(session);
    let closed = false;
    let loading: Set<string> | undefined;
    let lists: AbortController | undefined;
    const pending = new Map<string, symbol>();
    setAvailableGames([]);
    setActiveGames([]);
    setLoading(true);

    // A live update after a list request takes precedence over that list.
    // A newer event also invalidates an outstanding lookup of the same room.
    function replace(id: string, game?: Game) {
      if (closed) return;
      loading?.add(id);
      pending.delete(id);
      setAvailableGames((previous) => {
        const rest = previous.filter((g) => g.id !== id);
        return game && game.status === 'waiting' ? [game, ...rest] : rest;
      });
    }

    async function refresh() {
      if (closed) return;
      lists?.abort();
      const controller = new AbortController();
      lists = controller;
      const { signal } = controller;
      const changed = new Set<string>();
      loading = changed;
      pending.clear();

      // One deadline for the batch. Keep the completed lists even if a
      // transport ignores cancellation or a request is still refreshing auth.
      const deadline = setTimeout(() => controller.abort(), LOBBY_LIST_TIMEOUT_MS);
      const stopped = new Promise<never>((_, reject) => {
        signal.addEventListener(
          'abort',
          () => {
            clearTimeout(deadline);
            reject(new Error('Lobby list request timed out'));
          },
          { once: true }
        );
      });
      const bounded = <T>(request: Promise<T>) => Promise.race([request, stopped]);
      // Public discovery excludes participants. Fetch the signed-in
      // player's own waiting rooms separately, including private invitations.
      const [available, own, active] = await Promise.allSettled([
        bounded(gameApi.getAvailableGames({ signal })),
        userId
          ? bounded(gameApi.getGames({ status: 'waiting', signal }))
          : Promise.resolve(undefined),
        userId
          ? bounded(gameApi.getUserGames(userId, { status: 'active', limit: 20, signal }))
          : Promise.resolve(undefined),
      ]);
      clearTimeout(deadline);
      if (closed || changed !== loading) return;
      lists = undefined;
      loading = undefined;
      if (userId && active.status === 'fulfilled') {
        const games = lobbyRows(active.value, 'active');
        if (games) setActiveGames(games.filter((game) => game.status === 'active'));
      }
      if (active.status === 'rejected')
        console.error('Failed to fetch active games:', active.reason);
      const byId = new Map<string, Game>();
      for (const [source, result] of [
        ['public', available],
        ['own', own],
      ] as const) {
        if (source === 'own' && !userId) continue;
        if (result.status === 'rejected') {
          console.error('Failed to fetch games:', result.reason);
          continue;
        }
        for (const game of lobbyRows(result.value, source) ?? []) {
          if (!changed.has(game.id)) byId.set(game.id, game);
        }
      }
      setAvailableGames((previous) => [
        ...previous.filter((g) => changed.has(g.id)),
        ...byId.values(),
      ]);
      setLoading(false);
    }

    async function refreshSeats({ gameId }: { gameId: string }) {
      if (closed) return;
      // The count alone cannot identify the new host after a departure.
      const request = Symbol();
      pending.set(gameId, request);
      try {
        const game = await gameApi.getGame(gameId);
        if (pending.get(gameId) === request)
          replace(gameId, game?.id === gameId ? game : undefined);
      } catch {
        if (pending.get(gameId) === request) replace(gameId);
      }
    }

    actions.current = { refresh, remove: replace };
    void refresh();
    const token = localStorage.getItem('token');
    let stopSocket: (() => void) | undefined;
    if (token) {
      const socket: Socket<ServerToClientEvents, ClientToServerEvents> = io(getSocketBaseUrl(), {
        transports: ['websocket', 'polling'],
        auth: { token },
      });
      let subscribed = false;
      const connected = () => {
        if (closed) return;
        socket.emit('lobby:subscribe');
        if (subscribed) void refresh();
        subscribed = true;
      };
      const created = (game: Game) => replace(game.id, game);
      const removed = ({ gameId }: { gameId: string }) => replace(gameId);

      socket.on('connect', connected);
      const stopSession = bindSocketSession(socket, (err) =>
        console.error('Lobby socket error:', err)
      );
      socket.on('lobby:my_games_changed', refresh);
      socket.on('lobby:game_created', created);
      socket.on('lobby:game_joined', refreshSeats);
      socket.on('lobby:game_started', removed);
      socket.on('lobby:game_cancelled', removed);

      stopSocket = () => {
        socket.off?.('connect', connected);
        socket.off?.('lobby:my_games_changed', refresh);
        socket.off?.('lobby:game_created', created);
        socket.off?.('lobby:game_joined', refreshSeats);
        socket.off?.('lobby:game_started', removed);
        socket.off?.('lobby:game_cancelled', removed);
        stopSession();
        socket.emit('lobby:unsubscribe');
        socket.disconnect();
      };
    }
    return () => {
      closed = true;
      lists?.abort();
      actions.current = null;
      pending.clear();
      stopSocket?.();
    };
  }, [session]);
  // Account changes render before the effect clears the previous lists.
  const current = listOwner === session;
  return {
    availableGames: current ? availableGames : [],
    activeGames: current ? activeGames : [],
    isLoadingGames: !current || isLoadingGames,
    fetchAvailableGames: () => session.actions.current?.refresh(),
    removeGame: (id: string) => session.actions.current?.remove(id),
  };
}
