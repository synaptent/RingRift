import { Server as SocketIOServer } from 'socket.io';
import { PlayerChoice, PlayerChoiceResponse, positionToString } from '../../shared/types/game';
import { PlayerInteractionHandler } from './PlayerInteractionManager';
import { logger } from '../utils/logger';
import {
  type ChoiceCancelReason,
  type ChoiceStatus,
  makePendingChoiceStatus,
  markChoiceCanceled,
  markChoiceExpired,
  markChoiceFulfilled,
} from '../../shared/stateMachines/choice';

interface PendingChoice {
  choice: PlayerChoice;
  resolve: (response: PlayerChoiceResponse<unknown>) => void;
  reject: (err: Error) => void;
  timeoutHandle: NodeJS.Timeout;
  status: ChoiceStatus;
  deadline: number;
  target: string | undefined;
}

/** Pick the option named before the countdown begins, only for humans. */
function timeoutDefault(choice: PlayerChoice): { selection: unknown; label: string } | undefined {
  if (!choice.options.length) return undefined;
  switch (choice.type) {
    case 'region_order': {
      const skip = choice.options.find((option) => option.regionId === 'skip');
      if (skip) return { selection: skip, label: 'decline the remaining territory' };
      const region = choice.options[0];
      return {
        selection: region,
        label: `claim the region at ${positionToString(region.representativePosition)}`,
      };
    }
    case 'line_order': {
      const first = choice.options[0];
      return { selection: first, label: 'process the first listed line' };
    }
    case 'line_reward_option': {
      const free = choice.segments?.find((segment) => !segment.isCollapseAll);
      if (free)
        return {
          selection: free.optionId,
          label: `keep your rings and collapse ${free.positions.map(positionToString).join(' · ')}`,
        };
      const keep = choice.options.includes('option_2_min_collapse_no_elimination');
      return keep
        ? {
            selection: 'option_2_min_collapse_no_elimination',
            label: 'keep your rings and collapse the first minimum segment',
          }
        : { selection: choice.options[0], label: 'collapse the whole line' };
    }
    case 'ring_elimination': {
      const stack = choice.options.reduce((a, b) =>
        a.ringsToEliminate <= b.ringsToEliminate ? a : b
      );
      return {
        selection: stack,
        label: `remove ${stack.ringsToEliminate} ${stack.ringsToEliminate === 1 ? 'ring' : 'rings'} at ${positionToString(stack.stackPosition)}`,
      };
    }
    case 'capture_direction': {
      const option = choice.options[0];
      return {
        selection: option,
        label: `capture and land at ${positionToString(option.landingPosition)}`,
      };
    }
  }
}

/**
 * WebSocketInteractionHandler bridges PlayerInteractionManager to Socket.IO.
 *
 * It is intentionally transport-focused and does not know about Express,
 * Prisma, or any HTTP concerns. Its responsibilities are:
 * - Emit `player_choice_required` events to the appropriate client(s)
 * - Track pending choices keyed by gameId + playerNumber + choiceId
 * - Resolve/reject Promises when `player_choice_response` arrives or a timeout fires
 * - Perform basic server-side validation of the selected option
 */
export class WebSocketInteractionHandler implements PlayerInteractionHandler {
  private readonly pending = new Map<string, PendingChoice>();
  private readonly inFlightBeforeChoice = new Map<
    string,
    { playerNumber: number; cancel: (reason: ChoiceCancelReason) => void }
  >();

  /**
   * Diagnostic record of the last known lifecycle state for each choice,
   * keyed by `${gameId}:${playerNumber}:${choiceId}`. This is primarily used
   * in tests and incident debugging; it does not affect gameplay.
   */
  private readonly lastChoiceStatuses = new Map<string, ChoiceStatus>();

  /**
   * Optional callback invoked just before emitting player_choice_required.
   * This allows the session to broadcast an intermediate game state so that
   * the UI shows the board update while the player is deciding.
   */
  public onBeforeChoice?: (choice: PlayerChoice) => Promise<void>;

  constructor(
    private readonly io: SocketIOServer,
    private readonly gameId: string,
    /**
     * Resolve a numeric playerNumber (1..N) to some Socket.IO target.
     * For now this is typically a socket id, but it could be a room name.
     */
    private readonly getTargetForPlayer: (playerNumber: number) => string | undefined,
    private readonly defaultTimeoutMs: number = 30_000,
    private readonly timeoutPolicy: 'expire' | 'announced' = 'expire'
  ) {}

  /**
   * Core interface required by PlayerInteractionHandler.
   *
   * GameEngine calls this via PlayerInteractionManager.requestChoice().
   */
  async requestChoice(choice: PlayerChoice): Promise<PlayerChoiceResponse<unknown>> {
    const key = this.getKey(choice.gameId, choice.id, choice.playerNumber);

    if (this.pending.has(key) || this.inFlightBeforeChoice.has(key)) {
      throw new Error(`WebSocketInteractionHandler: choice already pending for key ${key}`);
    }

    if (choice.gameId !== this.gameId) throw new Error('Wrong game for choice');
    const timeoutMs = choice.timeoutMs ?? this.defaultTimeoutMs;
    const fallback = this.timeoutPolicy === 'announced' ? timeoutDefault(choice) : undefined;
    choice = { ...choice, timeoutMs, ...(fallback && { timeoutAction: fallback.label }) };

    // RR-FIX-2026-01-18: Call onBeforeChoice callback to broadcast intermediate
    // game state before showing the choice UI. This ensures the client sees the
    // board update (e.g., piece moved) while they're deciding (e.g., territory claim).
    const beforeChoice = this.onBeforeChoice;
    if (beforeChoice) {
      // A broadcast can outlive the session. Make it cancellable without
      // exposing an unannounced choice to reconnect or starting its clock.
      let cancellation: Error | undefined;
      try {
        await new Promise<void>((resolve, reject) => {
          this.inFlightBeforeChoice.set(key, {
            playerNumber: choice.playerNumber,
            cancel: (reason) => {
              this.inFlightBeforeChoice.delete(key);
              const status = makePendingChoiceStatus(choice, timeoutMs);
              this.lastChoiceStatuses.set(key, markChoiceCanceled(status, reason));
              const cause = reason === 'DISCONNECT' ? 'due to player disconnect' : 'by server';
              cancellation = new Error(`Choice ${choice.id} was cancelled ${cause}`);
              reject(cancellation);
            },
          });
          Promise.resolve(beforeChoice.call(this, choice)).then(resolve, reject);
        });
        // The broadcast may have resolved just before cancellation.
        if (cancellation) throw cancellation;
      } finally {
        // Cancellation released the key synchronously. A retry may own it now.
        if (!cancellation) this.inFlightBeforeChoice.delete(key);
      }
    }

    const target = this.getTargetForPlayer(choice.playerNumber);
    if (!target && this.timeoutPolicy === 'expire') {
      throw new Error(
        `WebSocketInteractionHandler: no WebSocket target for player ${choice.playerNumber} in game ${choice.gameId}`
      );
    }

    if (this.pending.has(key)) {
      throw new Error('Overlapping requests for the same choice');
    }
    logger.info('WebSocketInteractionHandler: emitting player_choice_required', {
      gameId: choice.gameId,
      playerNumber: choice.playerNumber,
      choiceId: choice.id,
      type: choice.type,
      timeoutMs,
    });

    const now = Date.now();
    const initialStatus = makePendingChoiceStatus(choice, timeoutMs, now);
    this.lastChoiceStatuses.set(key, initialStatus);

    return new Promise<PlayerChoiceResponse<unknown>>((resolve, reject) => {
      const timeoutHandle = setTimeout(() => {
        const pending = this.pending.get(key);
        if (!pending) {
          return;
        }

        const expiredStatus = markChoiceExpired(pending.status);
        this.lastChoiceStatuses.set(key, expiredStatus);
        this.pending.delete(key);

        this.io.to(this.gameId).emit('player_choice_canceled', choice.id);
        if (fallback) {
          resolve({
            choiceId: choice.id,
            playerNumber: choice.playerNumber,
            choiceType: choice.type,
            selectedOption: fallback.selection,
          });
          return;
        }
        const err = new Error(
          `Player choice timed out after ${timeoutMs}ms (choiceId=${choice.id})`
        );
        logger.warn('WebSocketInteractionHandler: choice timeout', {
          gameId: choice.gameId,
          playerNumber: choice.playerNumber,
          choiceId: choice.id,
          type: choice.type,
        });
        reject(err);
      }, timeoutMs);

      this.pending.set(key, {
        choice,
        resolve,
        reject,
        timeoutHandle,
        status: initialStatus,
        target,
        deadline: now + timeoutMs,
      });

      // Emit the choice to the client. This can target a specific socket id,
      // a per-user room, or any other Socket.IO namespace configured by
      // WebSocketServer.
      if (target) {
        try {
          this.io.to(target).emit('player_choice_required', this.wireChoice(choice, timeoutMs));
        } catch (emitErr) {
          clearTimeout(timeoutHandle);
          this.pending.delete(key);
          reject(emitErr instanceof Error ? emitErr : new Error(String(emitErr)));
        }
      }
    });
  }

  private wireChoice(choice: PlayerChoice, remaining: number): PlayerChoice {
    // The intermediate board is serialized by GameSession. Do not send a
    // second, un-serialized copy (Maps disappear during JSON transport).
    const { intermediateState: _state, ...wire } = choice;
    return { ...wire, timeoutMs: remaining };
  }

  pendingForPlayer(playerNumber: number) {
    for (const pending of this.pending.values()) {
      const remaining = pending.deadline - Date.now();
      if (pending.choice.playerNumber === playerNumber && remaining > 0) {
        return {
          choice: this.wireChoice(pending.choice, remaining),
          intermediateState: pending.choice.intermediateState,
        };
      }
    }
    return undefined;
  }

  resumeChoice(playerNumber: number, choiceId: string, socketId: string): boolean {
    const pending = this.pending.get(this.getKey(this.gameId, choiceId, playerNumber));
    if (!pending) return false;
    const remaining = pending.deadline - Date.now();
    if (remaining <= 0) return false;
    pending.target = socketId;
    this.io.to(socketId).emit('player_choice_required', this.wireChoice(pending.choice, remaining));
    return true;
  }

  /** Reject a stale reply without destroying the legitimate player's prompt. */
  handleChoiceResponse(response: PlayerChoiceResponse<unknown>, socketId?: string): boolean {
    const key = this.getKey(this.gameId, response.choiceId, response.playerNumber);
    const pending = this.pending.get(key);
    if (
      !pending ||
      pending.deadline <= Date.now() ||
      (socketId !== undefined && pending.target !== socketId)
    )
      return false;
    const { choice, resolve, timeoutHandle, status } = pending;
    if (
      (response.choiceType && response.choiceType !== choice.type) ||
      !this.isValidSelectedOption(choice, response.selectedOption)
    ) {
      // Clients optimistically dismiss submitted choices. Restore the same
      // prompt for a valid owner who submitted an invalid option.
      if (socketId) this.resumeChoice(choice.playerNumber, choice.id, socketId);
      return false;
    }
    clearTimeout(timeoutHandle);
    this.pending.delete(key);
    this.lastChoiceStatuses.set(key, markChoiceFulfilled(status));
    resolve(response);
    return true;
  }

  /**
   * Optional: allow cancellation from server side (e.g., game ended).
   * This will reject the pending Promise and notify clients so they can
   * clear any UI related to this choice.
   */
  cancelChoice(gameId: string, choiceId: string, playerNumber: number): void {
    const key = this.getKey(gameId, choiceId, playerNumber);
    this.inFlightBeforeChoice.get(key)?.cancel('SERVER_CANCEL');
    const pending = this.pending.get(key);
    if (!pending) return;

    const { timeoutHandle, reject, status } = pending;
    clearTimeout(timeoutHandle);
    this.pending.delete(key);

    const canceledStatus = markChoiceCanceled(status, 'SERVER_CANCEL');
    this.lastChoiceStatuses.set(key, canceledStatus);

    reject(new Error(`Choice ${choiceId} was cancelled by server`));

    logger.info('WebSocketInteractionHandler: choice cancelled', {
      gameId,
      choiceId,
      playerNumber,
    });

    // Notify all clients in the game room so they can clear any UI.
    this.io.to(gameId).emit('player_choice_canceled', choiceId);
  }

  /**
   * Cancel all pending choices for a specific player.
   * Called when a player disconnects and the reconnection window expires.
   * This ensures stale choices don't block game progression.
   */
  cancelAllChoicesForPlayer(playerNumber: number): void {
    for (const request of this.inFlightBeforeChoice.values()) {
      if (request.playerNumber === playerNumber) request.cancel('DISCONNECT');
    }
    const keysToCancel: string[] = [];

    for (const [key, pending] of this.pending.entries()) {
      if (pending.choice.playerNumber === playerNumber && pending.choice.gameId === this.gameId) {
        keysToCancel.push(key);
      }
    }

    for (const key of keysToCancel) {
      const pending = this.pending.get(key);
      if (!pending) continue;

      const { choice, timeoutHandle, reject, status } = pending;
      clearTimeout(timeoutHandle);
      this.pending.delete(key);

      const canceledStatus = markChoiceCanceled(status, 'DISCONNECT');
      this.lastChoiceStatuses.set(key, canceledStatus);

      reject(new Error(`Choice ${choice.id} was cancelled due to player disconnect`));

      logger.info('WebSocketInteractionHandler: choice cancelled due to disconnect', {
        gameId: this.gameId,
        choiceId: choice.id,
        playerNumber,
      });

      // Notify all clients in the game room so they can clear any UI.
      this.io.to(this.gameId).emit('player_choice_canceled', choice.id);
    }
  }

  /**
   * Cancel all pending choices for this game.
   *
   * Intended for terminal flows (e.g., game_over, resign, abandonment) so that
   * no in-flight decision promises or client UI remain after completion.
   */
  cancelAllChoices(): void {
    for (const request of this.inFlightBeforeChoice.values()) {
      request.cancel('SERVER_CANCEL');
    }
    const pendings = Array.from(this.pending.values());
    for (const pending of pendings) {
      const { choice } = pending;
      this.cancelChoice(choice.gameId, choice.id, choice.playerNumber);
    }
  }

  /**
   * Get count of pending choices (useful for testing and diagnostics)
   */
  getPendingCount(): number {
    return this.pending.size;
  }

  /**
   * Expose a narrow diagnostic view for tests so they can assert the
   * lifecycle of individual choices without reaching into private maps.
   */
  public getLastChoiceStatusSnapshotForTesting(
    choiceId: string,
    playerNumber: number
  ): ChoiceStatus | undefined {
    const key = this.getKey(this.gameId, choiceId, playerNumber);
    return this.lastChoiceStatuses.get(key);
  }

  private getKey(gameId: string, choiceId: string, playerNumber: number): string {
    return `${gameId}:${playerNumber}:${choiceId}`;
  }

  private isValidSelectedOption(choice: PlayerChoice, selectedOption: unknown): boolean {
    // All PlayerChoice variants have an `options` array. We use a simple
    // structural comparison for now; this can be upgraded to per-type
    // discrimination if needed.
    const options = (choice as { options?: readonly unknown[] }).options;
    if (!options || !Array.isArray(options)) {
      return false;
    }

    if (options.some((opt) => this.shallowOptionEquals(opt, selectedOption))) {
      return true;
    }
    // A click on an overlength-line segment answers with that segment's id.
    if (choice.type === 'line_reward_option' && typeof selectedOption === 'string') {
      return (choice.segments ?? []).some((s) => s.optionId === selectedOption);
    }
    return false;
  }

  private shallowOptionEquals(a: unknown, b: unknown): boolean {
    if (a === b) {
      return true;
    }
    if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') {
      return false;
    }
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
        return false;
      }
      return a.every((item, idx) => this.shallowOptionEquals(item, b[idx]));
    }
    const aObj = a as Record<string, unknown>;
    const bObj = b as Record<string, unknown>;
    const aKeys = Object.keys(aObj).filter((k) => aObj[k] !== undefined);
    const bKeys = Object.keys(bObj).filter((k) => bObj[k] !== undefined);
    if (aKeys.length !== bKeys.length) {
      return false;
    }
    return aKeys.every(
      (k) =>
        Object.prototype.hasOwnProperty.call(bObj, k) && this.shallowOptionEquals(aObj[k], bObj[k])
    );
  }
}
