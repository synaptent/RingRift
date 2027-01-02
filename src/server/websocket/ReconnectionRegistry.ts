import type { Server as SocketIOServer } from 'socket.io';
import { playsOnAfterDeparture } from '../../shared/engine/departures';
import {
  type PlayerConnectionState,
  markConnected,
  markDisconnectedExpired,
  markDisconnectedPendingReconnect,
} from '../../shared/stateMachines/connection';
import type { GameState } from '../../shared/types/game';
import type { ClientToServerEvents, ServerToClientEvents } from '../../shared/types/websocket';
import { config } from '../config';
import type { GameSessionManager } from '../game/GameSessionManager';
import { isBeatenSeat } from '../game/seatStatus';
import { getMetricsService } from '../services/MetricsService';
import { withDisplayName } from '../utils/deletedUsers';
import { logger } from '../utils/logger';
import type { AuthenticatedSocket } from './server';

/** A player who is away from a game and still has time to come back. */
interface Absence {
  timeout: NodeJS.Timeout;
  playerNumber: number;
  gameId: string;
  userId: string;
  /** The sockets that asked for the game, if the first one asked in time. */
  returning?: Set<AuthenticatedSocket>;
}

interface Host {
  /** A restart has begun: nobody may lose a game for that. */
  isDraining(): boolean;
  /** A connected socket of this user other than the excluded one, optionally in this game's room. */
  findLiveSocketId(userId: string, excludeSocketId: string, gameId?: string): string | undefined;
}

/**
 * Who is connected to which game, who is away, and what happens when somebody
 * does not come back in time. The server decides who may join and leave, and
 * reports it here.
 */
export class ReconnectionRegistry {
  // Track users who have disconnected but might reconnect
  // Key: `${gameId}:${userId}`, Value: { timeout, playerNumber, gameId, userId }
  public readonly pendingReconnections = new Map<string, Absence>();

  /**
   * Diagnostic view of per-player connection state for each game. This is
   * keyed by `${gameId}:${userId}` and is primarily used for tests and
   * incident debugging rather than gameplay logic.
   */
  public readonly playerConnectionStates = new Map<string, PlayerConnectionState>();

  constructor(
    private readonly io: SocketIOServer<ClientToServerEvents, ServerToClientEvents>,
    private readonly sessionManager: GameSessionManager,
    private readonly host: Host
  ) {}

  /** A player or spectator is in the game's room: whatever time was running for them ends. */
  public arrive(
    gameId: string,
    userId: string,
    playerNumber: number | undefined
  ): { absence: Absence | undefined; wasAway: boolean } {
    const key = `${gameId}:${userId}`;
    const absence = this.pendingReconnections.get(key);
    if (absence) {
      clearTimeout(absence.timeout);
      this.pendingReconnections.delete(key);
      getMetricsService().recordWebsocketReconnection('success');
    }
    const previous = this.playerConnectionStates.get(key);
    this.playerConnectionStates.set(key, markConnected(gameId, userId, playerNumber, previous));
    return { absence, wasAway: previous?.kind !== 'connected' };
  }

  /**
   * Remember that an absent player asked for the game again. A busy game can keep
   * them waiting or refuse them, but what counts is when they came back. If the
   * first request was in time, asking again later is too.
   */
  public noteReturn(socket: AuthenticatedSocket, gameId: string): void {
    const key = `${gameId}:${socket.userId}`;
    const absence = this.pendingReconnections.get(key);
    const presence = this.playerConnectionStates.get(key);
    const inTime =
      presence?.kind === 'disconnected_pending_reconnect' && presence.deadlineAt > Date.now();
    if (absence && (absence.returning || inTime)) (absence.returning ??= new Set()).add(socket);
  }

  /** They no longer ask for this game, for example because they chose another one. */
  public cancelReturn(socket: AuthenticatedSocket, gameId: string): void {
    this.pendingReconnections.get(`${gameId}:${socket.userId}`)?.returning?.delete(socket);
  }

  /**
   * Back in time and still connected, but not let into the busy game yet. Any of
   * their sockets will do: it can take a while to notice that one has died.
   */
  private isWaitingToRejoin(absence: Absence): boolean {
    return [...(absence.returning ?? [])].some(
      (socket) =>
        socket.userId === absence.userId &&
        socket.connected !== false &&
        this.io.sockets.sockets.get(socket.id) === socket
    );
  }

  /**
   * Whoever came back in time must not lose because the game was too busy to
   * let them in. They get a new window, which their join closes as usual. If
   * they go away again instead, it runs out like any other.
   */
  private renewForWaitingPlayer(absence: Absence): boolean {
    const { gameId, userId, playerNumber, returning } = absence;
    if (!this.isWaitingToRejoin(absence)) return false;
    const state = this.sessionManager.getSession(gameId)?.getGameState();
    const player = state?.players.find(
      (p) => p.type === 'human' && p.playerNumber === playerNumber && p.id === userId
    );
    if (state?.gameStatus !== 'active' || !player || isBeatenSeat(state, playerNumber))
      return false;
    this.startReconnectionWindow(gameId, player, this.io.to(gameId));
    const renewed = this.pendingReconnections.get(`${gameId}:${userId}`);
    if (renewed && returning) renewed.returning = returning;
    return true;
  }

  /** Reconstruct missed presence events only for the joining socket.
   * Reading another seat's deadline must never renew its grace period. */
  public sendPendingAbsences(socket: AuthenticatedSocket, gameId: string, state: GameState): void {
    if (state.gameStatus !== 'active') return;
    const now = Date.now();
    for (const player of state.players) {
      if (player.type !== 'human' || player.id === socket.userId) continue;
      const key = `${gameId}:${player.id}`;
      const presence = this.playerConnectionStates.get(key);
      if (
        presence?.kind !== 'disconnected_pending_reconnect' ||
        presence.deadlineAt <= now ||
        !this.pendingReconnections.has(key)
      )
        continue;
      socket.emit('player_disconnected', {
        type: 'player_disconnected',
        data: {
          gameId,
          player: withDisplayName({ id: player.id, username: player.username }),
          reconnectionWindowMs: presence.deadlineAt - now,
        },
        timestamp: new Date(now).toISOString(),
      });
    }
  }

  /** Start the time to return for a player who has just gone from a game. */
  public startWindowIfGone(socket: AuthenticatedSocket, gameId: string, closedSocketId = ''): void {
    const userId = socket.userId;
    if (!userId) return;

    // The same user still has another tab open in this game: closing one
    // tab is not leaving the game, so no reconnection window starts.
    if (this.host.findLiveSocketId(userId, closedSocketId, gameId) !== undefined) return;

    const session = this.sessionManager.getSession(gameId);
    if (!session) return;
    const gameState = session.getGameState();
    const player = gameState.players.find((p) => p.id === userId);
    const isSpectator = gameState.spectators.includes(userId);
    const key = `${gameId}:${userId}`;

    // A player leaving the results screen cannot abandon a finished game.
    if (['completed', 'finished', 'abandoned'].includes(gameState.gameStatus)) {
      this.playerConnectionStates.delete(key);
      return;
    }

    // Spectators do not participate in the reconnection timeout / abandonment
    // flow. Clear their diagnostics entry (if any) without a window.
    if (!player && isSpectator) {
      if (this.playerConnectionStates.delete(key)) {
        logger.info('Spectator disconnected without reconnection window', { userId, gameId });
      }
      return;
    }

    // A beaten player is only watching: nobody waits for them to return.
    if (player && isBeatenSeat(gameState, player.playerNumber)) {
      this.playerConnectionStates.delete(key);
      return;
    }

    // Only set up reconnection window for actual players, not spectators
    if (player && !isSpectator) {
      this.startReconnectionWindow(
        gameId,
        { ...player, username: player.username ?? socket.username ?? '' },
        socket.to(gameId)
      );
    }
  }

  /** Give an absent player time to come back, and tell the room until when. */
  private startReconnectionWindow(
    gameId: string,
    player: { id: string; username: string; playerNumber: number },
    room: Pick<ReturnType<AuthenticatedSocket['to']>, 'emit'>
  ): void {
    const { id: userId, username, playerNumber } = player;
    const timeoutMs = config.server.wsReconnectionTimeoutMs;
    const key = `${gameId}:${userId}`;

    // Clear any existing timeout for this user/game combo
    const existing = this.pendingReconnections.get(key);
    if (existing) clearTimeout(existing.timeout);

    const timeout = setTimeout(() => {
      // A subsequent disconnect can install a newer window for this player.
      if (this.pendingReconnections.get(key)?.timeout === timeout)
        this.handleReconnectionTimeout(gameId, userId, playerNumber);
    }, timeoutMs);
    this.pendingReconnections.set(key, { timeout, playerNumber, gameId, userId });

    // Update connection state diagnostics to reflect a pending reconnect window.
    this.playerConnectionStates.set(
      key,
      markDisconnectedPendingReconnect(
        this.playerConnectionStates.get(key),
        gameId,
        userId,
        playerNumber,
        timeoutMs
      )
    );

    room.emit('player_disconnected', {
      type: 'player_disconnected',
      data: {
        gameId,
        player: withDisplayName({ id: userId, username }),
        reconnectionWindowMs: timeoutMs,
      },
      timestamp: new Date().toISOString(),
    });

    logger.info('Reconnection window started', { userId, gameId, playerNumber, timeoutMs });
  }

  /**
   * The people still playing against this user: not beaten, and not already
   * leaving. Computer players and spectators do not count.
   */
  private humanOpponents(gameId: string, state: GameState, userId: string) {
    const session = this.sessionManager.getSession(gameId);
    return state.players.filter(
      (p) =>
        p.type === 'human' &&
        p.id !== userId &&
        !isBeatenSeat(state, p.playerNumber) &&
        !session?.isLeaving(p.playerNumber)
    );
  }

  /**
   * Someone is back in a game where nobody was connected. Those still missing get
   * a new window, also if their old one has not quite ended: after a fault on our
   * side, whoever happens to return first must not win at once. If an opponent was
   * there all along, windows that are still running are left alone. The returning
   * player hears of them from sendPendingAbsences.
   *
   * After a restart the server has no record of who was there. In a game that it
   * interrupted, everyone who has not come back is missing too. A player who has
   * yet to arrive in a new game is not. With several hosts, a player without a
   * record here may be connected to another one, so there it is left to the clock.
   */
  public renewReconnectionWindows(
    socket: AuthenticatedSocket,
    gameId: string,
    state: GameState,
    wasAway: boolean
  ): void {
    if (state.gameStatus !== 'active') return;
    const seat = state.players.find((p) => p.id === socket.userId && p.type === 'human');
    if (!seat || isBeatenSeat(state, seat.playerNumber)) return;
    const opponents = this.humanOpponents(gameId, state, seat.id);
    const nobodyWasHere =
      wasAway && opponents.every((p) => this.host.findLiveSocketId(p.id, '', gameId) === undefined);
    for (const player of opponents) {
      const key = `${gameId}:${player.id}`;
      const kind = this.playerConnectionStates.get(key)?.kind;
      if (kind === 'connected') continue;
      if (!kind) {
        const missingSinceRestart =
          config.app.topology === 'single' &&
          this.host.findLiveSocketId(player.id, '', gameId) === undefined &&
          this.sessionManager.wasInterrupted(gameId);
        if (!missingSinceRestart) continue;
      }
      // Still running, or ended and waiting for the game lock.
      if (this.pendingReconnections.has(key) && !nobodyWasHere) continue;
      this.startReconnectionWindow(gameId, player, socket.to(gameId));
    }
  }

  private handleReconnectionTimeout(gameId: string, userId: string, playerNumber: number): void {
    const reconnectionKey = `${gameId}:${userId}`;
    let pending = this.pendingReconnections.get(reconnectionKey);

    // The player came back on another socket that never sent join_game
    // again (or the window was started by a second tab): not abandoned.
    if (this.host.findLiveSocketId(userId, '', gameId) !== undefined) {
      this.pendingReconnections.delete(reconnectionKey);
      this.playerConnectionStates.set(
        reconnectionKey,
        markConnected(
          gameId,
          userId,
          playerNumber,
          this.playerConnectionStates.get(reconnectionKey)
        )
      );
      logger.info('Reconnection window expired but player has a live socket in the room', {
        userId,
        gameId,
        playerNumber,
      });
      return;
    }

    // Update connection state diagnostics to reflect an expired reconnection window.
    const key = `${gameId}:${userId}`;
    const previous = this.playerConnectionStates.get(key);
    const nextState = markDisconnectedExpired(previous, gameId, userId, playerNumber);
    this.playerConnectionStates.set(key, nextState);

    // A queued timeout belongs to this absence only. Recheck ownership
    // under the lock, including on a second attempt after contention.
    const stillExpired = () =>
      !this.host.isDraining() &&
      this.playerConnectionStates.get(key) === nextState &&
      this.pendingReconnections.get(key) === pending;
    let entered = false;
    const expire = () =>
      this.sessionManager.withGameLock(gameId, async () => {
        entered = true;
        if (!stillExpired()) return;
        this.pendingReconnections.delete(key);
        if (this.host.findLiveSocketId(userId, '', gameId) !== undefined) {
          this.playerConnectionStates.set(
            key,
            markConnected(gameId, userId, playerNumber, nextState)
          );
          return;
        }
        if (pending && this.renewForWaitingPlayer(pending)) return;
        const lockedSession = this.sessionManager.getSession(gameId);
        if (!lockedSession) return;
        const state = lockedSession.getGameState();
        const humanPlayers = state.players.filter((p) => p.type === 'human');
        const disconnectingPlayer = humanPlayers.find(
          (p) => p.playerNumber === playerNumber && p.id === userId
        );
        if (!disconnectingPlayer) return;
        getMetricsService().recordWebsocketReconnection('timeout');
        lockedSession.getInteractionHandler().cancelAllChoicesForPlayer(playerNumber);
        if (state.gameStatus !== 'active') return;

        // The seat may have been beaten while its reconnect window was open.
        if (isBeatenSeat(state, playerNumber)) return;
        // A missing player loses to somebody who is really there. A player who is
        // still within their own window is missing too: after a fault on our side,
        // whoever happened to drop last must not win for that.
        const opponentConnected = this.humanOpponents(gameId, state, userId).some(
          (p) => this.host.findLiveSocketId(p.id, '', gameId) !== undefined
        );

        // Nobody is waiting on this player: keep the game open so that people can
        // return (a closed laptop lid or locked phone used to end a game against
        // computers after 30 s). The clock keeps running, so if nobody returns the
        // player to move runs out of time. See renewReconnectionWindows for a return.
        if (!opponentConnected) {
          logger.info('Reconnection window expired with no opponent connected; game kept open', {
            userId,
            gameId,
            playerNumber,
          });
          return;
        }

        // Unrated games of three or four that were started before the others could
        // play on keep the ending without a winner that they were given.
        const shouldAwardWin =
          state.isRated || state.players.length === 2 || playsOnAfterDeparture(state);

        await lockedSession.handleAbandonmentForDisconnectedPlayer(playerNumber, shouldAwardWin);
      });

    void expire()
      .catch((err) => {
        // The first wait may expire behind a long move. Retire the fired
        // timer so a late join cannot claim an in-window return. Queue only
        // once more, and never repeat cancellation or persistence.
        if (entered || !pending || !stillExpired()) throw err;
        if (this.renewForWaitingPlayer(pending)) return;
        this.pendingReconnections.delete(key);
        pending = undefined;
        return expire();
      })
      .catch((err) => {
        logger.error('Failed to handle reconnection timeout', {
          gameId,
          userId,
          playerNumber,
          error: err instanceof Error ? err.message : String(err),
        });
      });
  }

  /** Keep the memory from filling up with games that are no longer open. */
  public forgetClosedGames(): void {
    let cleanedConnectionStates = 0;
    let cleanedPendingReconnections = 0;

    // Clean up playerConnectionStates for games that no longer exist
    for (const key of this.playerConnectionStates.keys()) {
      const gameId = key.split(':')[0];
      if (gameId && !this.sessionManager.hasSession(gameId)) {
        this.playerConnectionStates.delete(key);
        cleanedConnectionStates++;
      }
    }

    // Clean up pendingReconnections for games that no longer exist
    for (const [key, pending] of this.pendingReconnections.entries()) {
      if (!this.sessionManager.hasSession(pending.gameId)) {
        clearTimeout(pending.timeout);
        this.pendingReconnections.delete(key);
        cleanedPendingReconnections++;
      }
    }

    if (cleanedConnectionStates > 0 || cleanedPendingReconnections > 0) {
      logger.info('Cleaned up stale WebSocket state entries', {
        cleanedConnectionStates,
        cleanedPendingReconnections,
        remainingConnectionStates: this.playerConnectionStates.size,
        remainingPendingReconnections: this.pendingReconnections.size,
      });
    }
  }

  /** The seat was given up: nobody waits for this player any more. */
  public forget(gameId: string, userId: string): void {
    const key = `${gameId}:${userId}`;
    this.playerConnectionStates.delete(key);
    const pending = this.pendingReconnections.get(key);
    if (pending) clearTimeout(pending.timeout);
    this.pendingReconnections.delete(key);
  }

  /** The session of this user was ended: stop their windows except in `keepGames`. */
  public endWindowsOf(userId: string, keepGames: ReadonlySet<string>): void {
    for (const [key, pending] of this.pendingReconnections.entries()) {
      if (pending.userId === userId && !keepGames.has(pending.gameId)) {
        clearTimeout(pending.timeout);
        this.pendingReconnections.delete(key);
        logger.info('Cleared pending reconnection for terminated user', {
          userId,
          gameId: pending.gameId,
        });
      }
    }
  }

  public stopWindows(): void {
    for (const { timeout } of this.pendingReconnections.values()) clearTimeout(timeout);
    this.pendingReconnections.clear();
  }

  /** The games in which this user has a recorded connection. */
  public gamesOf(userId: string): string[] {
    const suffix = `:${userId}`;
    return [...this.playerConnectionStates.keys()]
      .filter((key) => key.endsWith(suffix))
      .map((key) => key.slice(0, -suffix.length))
      .filter(Boolean);
  }

  /** The recorded connections of a game by user. */
  public connectionsOf(gameId: string): Record<string, PlayerConnectionState> {
    const connections: Record<string, PlayerConnectionState> = {};
    const prefix = `${gameId}:`;
    for (const [key, state] of this.playerConnectionStates.entries()) {
      if (key.startsWith(prefix)) {
        const userId = key.slice(prefix.length);
        connections[userId] = state;
      }
    }
    return connections;
  }
}
