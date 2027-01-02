/**
 * @fileoverview useSandboxPersistence Hook - ADAPTER, NOT CANONICAL
 *
 * SSoT alignment: This hook is a **React adapter** for sandbox persistence.
 * It manages game save/sync functionality, not rules logic.
 *
 * Canonical SSoT:
 * - Sandbox engine: `src/client/sandbox/ClientSandboxEngine.ts`
 * - Replay service: `src/client/services/ReplayService.ts`
 *
 * This adapter:
 * - Captures initial game state for storage
 * - Auto-saves completed games to server or local storage
 * - Syncs local games to server when online
 * - Tracks save status for UI feedback
 *
 * DO NOT add rules logic here - it belongs in `src/shared/engine/`.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 * @module hooks/useSandboxPersistence
 */

import { useState, useEffect, useLayoutEffect, useRef, useCallback } from 'react';
import toast from 'react-hot-toast';
import type { GameState } from '../../shared/types/game';
import { isKeptOutOfSaves } from '../../shared/engine/standardRules';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { sandboxReplayPlayer } from '../sandbox/sandboxReplayPlayers';
import { getReplayService } from '../services/ReplayService';
import {
  storeGameLocally,
  deleteGame,
  withInitialUpload,
  acknowledgeAccountUpload,
  deferAccountRemoval,
} from '../services/LocalGameStorage';
import { GameSyncService, type SyncState } from '../services/GameSyncService';

// ═══════════════════════════════════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Save status for UI feedback.
 */
export type GameSaveStatus = 'idle' | 'unrecorded' | 'saving' | 'saved' | 'saved-local' | 'error';

/**
 * Re-export SyncState for consumers.
 */
export type { SyncState };

/**
 * Player type configuration for sandbox games.
 */
export type LocalPlayerType = 'human' | 'ai';

/**
 * Options for the persistence hook.
 */
export interface SandboxPersistenceOptions {
  /** Sandbox engine instance */
  engine: ClientSandboxEngine | null;
  /** Player types configuration */
  playerTypes: LocalPlayerType[];
  /** Number of players */
  numPlayers: number;
  /** Whether auto-save is enabled by default */
  defaultAutoSave?: boolean;
  /** Sandbox state version (to trigger re-evaluation when state changes) */
  stateVersion?: number;
  /** Whether autosave should write to the replay service instead of local-only storage. */
  serverPersistenceEnabled?: boolean;
  /** Browser-only owner of a recoverable account recording. */
  accountId?: string;
  /** The last move is still being shown. Messages about the save wait for the result. */
  ending?: boolean;
}

/**
 * Return type for useSandboxPersistence.
 */
export interface SandboxPersistenceState {
  /** Whether auto-save is enabled */
  autoSaveGames: boolean;
  /** Toggle auto-save */
  setAutoSaveGames: (enabled: boolean) => void;
  /** Current save status */
  gameSaveStatus: GameSaveStatus;
  /** Retry this guest recording without changing the saving preference. */
  retryGuestSave?: () => void;
  /** Number of pending local games */
  pendingLocalGames: number;
  /** Sync service state */
  syncState: SyncState | null;
  /** Initial game state ref (for external access if needed) */
  initialGameStateRef: React.RefObject<GameState | null>;
  /** Game saved ref (for external access if needed) */
  gameSavedRef: React.RefObject<boolean>;
  /** Clone initial game state utility */
  cloneInitialGameState: (state: GameState) => GameState;
}

// ═══════════════════════════════════════════════════════════════════════════
// MAIN HOOK
// ═══════════════════════════════════════════════════════════════════════════

// Older browsers lack structuredClone. The plain game snapshot contains
// collections and dates that a JSON round trip would erase or stringify.
function cloneSnapshot(value: unknown): unknown {
  if (value instanceof Date) return new Date(value.getTime());
  if (value instanceof Map)
    return new Map(Array.from(value, ([key, entry]) => [key, cloneSnapshot(entry)]));
  if (value instanceof Set) return new Set(Array.from(value, cloneSnapshot));
  if (Array.isArray(value)) return value.map(cloneSnapshot);
  if (value && typeof value === 'object')
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, cloneSnapshot(entry)])
    );
  return value;
}

// The engine outlives the sandbox route. Remember a recording opt-out for
// that board without retaining the game or overriding a disabled default.
const recordingDisabled = new WeakSet<ClientSandboxEngine>();

// Reset and Undo can replace the board while IndexedDB is still opening or
// writing. Track only in-flight guest transactions in this tab, by engine.
const pendingGuestWrites = new Map<ClientSandboxEngine, AbortController>();

interface Recording {
  opening: GameState;
  status: GameSaveStatus;
  localOnly: boolean | null;
  accountId?: string;
  /** Who has an account's untouched board in front of them. Null is a guest. */
  holder?: string | null;
  discard?: () => void;
  listeners: Set<(status: GameSaveStatus) => void>;
}

// Keep guest and account-bound openings with the retained engine.
// Without an account identity, never resume an unstarted server write.
const recordings = new WeakMap<ClientSandboxEngine, Recording>();

/** Nobody has played yet: no person has moved, or no computer in a game without people. */
function isUntouched(engine: ClientSandboxEngine): boolean {
  const { moveHistory, players } = engine.getGameState();
  if (moveHistory.length === 0) return true;
  return players.some((p) => p.type === 'human') && engine.getUndoIndex?.() === null;
}

/**
 * Keep recording a game that went on from an earlier move on a new engine. A
 * game that had already ended keeps its own copy, so the new one has its own id.
 */
export function continueRecording(
  from: ClientSandboxEngine,
  to: ClientSandboxEngine,
  gameId: string
) {
  // Undo can replace the engine before the next host effect runs.
  if (recordingDisabled.has(from)) recordingDisabled.add(to);
  const recording = recordings.get(from);
  if (!recording) return;
  const { opening, localOnly, accountId, holder } = recording;
  recordings.set(to, {
    opening: { ...opening, id: gameId },
    status: 'idle',
    localOnly,
    ...(accountId !== undefined && { accountId }),
    ...(holder !== undefined && { holder }),
    listeners: new Set(),
  });
}

/**
 * The first position of a game that is still being recorded and whose game it is,
 * null for a guest. Undefined when saving is off or the game has no known start.
 */
export function openRecording(
  engine: ClientSandboxEngine
): { opening: GameState; accountId: string | null } | undefined {
  const recording = recordings.get(engine);
  if (!recording || recordingDisabled.has(engine) || recording.status !== 'idle') return undefined;
  const { opening, localOnly, accountId, holder } = recording;
  if (localOnly) return { opening, accountId: null };
  const owner = holder !== undefined ? holder : accountId;
  return owner === undefined ? undefined : { opening, accountId: owner };
}

/** Record a game that was kept on the device, for the same player as before. */
export function restoreRecording(
  engine: ClientSandboxEngine,
  opening: GameState,
  accountId: string | null
) {
  recordings.set(engine, {
    opening,
    status: 'idle',
    localOnly: accountId === null,
    ...(accountId !== null && { accountId }),
    listeners: new Set(),
  });
}

function setRecordingStatus(recording: Recording, status: GameSaveStatus) {
  recording.status = status;
  for (const listener of recording.listeners) listener(status);
}

/**
 * Hook for managing sandbox game persistence and sync.
 */
export function useSandboxPersistence(options: SandboxPersistenceOptions): SandboxPersistenceState {
  const {
    engine,
    playerTypes,
    numPlayers,
    defaultAutoSave = true,
    stateVersion = 0,
    serverPersistenceEnabled = true,
    accountId,
    ending = false,
  } = options;

  // The game is saved at once, but its message would give away that it is over.
  const endingRef = useRef(ending);
  endingRef.current = ending;
  const messages = useRef<(() => void)[]>([]);
  const saveNotice = useRef<string | null>(null);
  useEffect(() => {
    if (!ending) messages.current.splice(0).forEach((show) => show());
  }, [ending]);

  // Derive victory result from engine
  const victoryResult = engine?.getVictoryResult() ?? null;

  // State
  const [savingEnabled, setSavingEnabled] = useState(defaultAutoSave);
  // The retained board can arrive after mount. Respect its opt-out on the
  // first render, before a completed game can trigger a save.
  const autoSaveGames = savingEnabled && (!engine || !recordingDisabled.has(engine));
  const setAutoSaveGames = useCallback(
    (enabled: boolean) => {
      // Navigation can unmount us in this same update, before effects run.
      if (!enabled) {
        // Only an explicit switch-off cancels guest writes on other boards.
        for (const [pending, controller] of pendingGuestWrites) {
          recordingDisabled.add(pending);
          controller.abort();
        }
      }
      if (engine) {
        const recording = recordings.get(engine);
        if (!enabled) {
          recordingDisabled.add(engine);
          recording?.discard?.();
        } else if (recordingDisabled.delete(engine) && recording?.status === 'error') {
          // Only an explicit opt-in retries a failed recording.
          setRecordingStatus(recording, 'idle');
        }
      }
      setSavingEnabled(enabled);
    },
    [engine]
  );

  useLayoutEffect(() => {
    if (engine && !autoSaveGames) {
      // Carry OFF through a reset, including when the board supplied the choice.
      setSavingEnabled(false);
      recordingDisabled.add(engine);
      recordings.get(engine)?.discard?.();
    }
  }, [autoSaveGames, engine]);

  const [save, setSave] = useState<{
    engine: ClientSandboxEngine | null;
    status: GameSaveStatus;
    accountId: string | undefined;
    localOnly: boolean;
  } | null>(null);
  // A board can outlive its viewer, and a new board renders before the old
  // listener detaches. Keep the original result for the player's return.
  const gameSaveStatus =
    save &&
    save.engine === engine &&
    (save.status === 'unrecorded' ||
      save.localOnly ||
      (serverPersistenceEnabled && save.accountId === accountId))
      ? save.status
      : 'idle';
  const [syncSnapshot, setSyncSnapshot] = useState<{
    accountId: string | undefined;
    state: SyncState;
  } | null>(null);
  // React renders a new account before replacing the old subscription.
  const syncState =
    serverPersistenceEnabled && syncSnapshot?.accountId === accountId
      ? (syncSnapshot?.state ?? null)
      : null;
  // A pending count can outlive a sign-out and even the next sign-in.
  const syncSessionRef = useRef<symbol | null>(null);
  const activeAccountRef = useRef<{ enabled: boolean; accountId: string | undefined }>({
    enabled: serverPersistenceEnabled,
    accountId,
  });

  // Refs for tracking saves
  const initialGameStateRef = useRef<GameState | null>(null);
  const gameSavedRef = useRef(false);
  const recordingRef = useRef<Recording | null>(null);

  // Switching saving off would also cancel pending writes from earlier games.
  function retryGuestSave() {
    if (!engine || recordingDisabled.has(engine)) return;
    const recording = recordings.get(engine);
    if (
      recording?.localOnly &&
      recording === recordingRef.current &&
      recording.status === 'error'
    ) {
      setRecordingStatus(recording, 'idle');
    }
  }

  // Clone initial game state utility - Safari-safe deep clone
  const cloneInitialGameState = useCallback((state: GameState): GameState => {
    // structuredClone is available in modern browsers but may not be in older Safari
    if (typeof structuredClone === 'function') {
      return structuredClone(state) as GameState;
    }
    return cloneSnapshot(state) as GameState;
  }, []);

  // Capture initial game state when engine is created for game storage
  useEffect(() => {
    let recording = engine && recordings.get(engine);
    if (engine && !recording) {
      const opening = engine.getGameState();
      if (
        opening.moveHistory.length === 0 &&
        !['completed', 'finished', 'abandoned'].includes(opening.gameStatus)
      ) {
        recording = {
          opening: cloneInitialGameState(opening),
          status: 'idle',
          localOnly: null,
          listeners: new Set(),
        };
      }
    }
    recordingRef.current = recording ?? null;
    initialGameStateRef.current = recording?.opening ?? null;
    const reflect = (status: GameSaveStatus) => {
      gameSavedRef.current = status === 'saved' || status === 'saved-local';
      setSave({
        engine,
        status,
        accountId: recording?.accountId,
        localOnly: recording?.localOnly === true,
      });
    };
    // A loaded position can have undo history without a recording for this game.
    reflect(recording?.status ?? (engine ? 'unrecorded' : 'idle'));
    recording?.listeners.add(reflect);
    return () => {
      recording?.listeners.delete(reflect);
      recordingRef.current = null;
      // Don't carry a success banner over the next board. Keep errors and other notices.
      if (saveNotice.current) toast.remove(saveNotice.current);
      saveNotice.current = null;
    };
  }, [engine, cloneInitialGameState]);

  // Start game sync service and subscribe to state updates
  useEffect(() => {
    if (!serverPersistenceEnabled) {
      activeAccountRef.current = { enabled: false, accountId: undefined };
      setSyncSnapshot(null);
      return;
    }

    activeAccountRef.current = { enabled: true, accountId };
    syncSessionRef.current = Symbol();
    GameSyncService.start(accountId);
    const unsubscribe = GameSyncService.subscribe((state) => {
      setSyncSnapshot({ accountId, state });
    });
    return () => {
      activeAccountRef.current = { enabled: false, accountId: undefined };
      syncSessionRef.current = null;
      unsubscribe();
      GameSyncService.stop();
    };
  }, [serverPersistenceEnabled, accountId]);

  // Auto-save completed games to replay database when victory is detected
  useEffect(() => {
    const recording = recordingRef.current;
    if (!engine || !recording) return;
    // Bind the original guest choice before any moves, even while recording
    // is off. Signing in later must not turn a guest game into an upload.
    if (recording.localOnly === null) {
      recording.localOnly = !serverPersistenceEnabled;
      if (serverPersistenceEnabled && accountId) recording.accountId = accountId;
      // Undo can leave a nonempty prefix on a fresh engine. Keep move zero
      // and the original owner together before the first save is attempted.
      if (recording.localOnly || recording.accountId) recordings.set(engine, recording);
    }
    // The account can change with this page open, and the board outlives the page.
    // The first move by a person settles whose game it is, so a short gap in
    // the sign-in, or an account that only opened the board, settles nothing.
    if (recording.accountId && !recording.localOnly && recording.status === 'idle') {
      if (!victoryResult && isUntouched(engine)) {
        recording.holder = serverPersistenceEnabled && accountId ? accountId : null;
      } else if (recording.holder !== undefined) {
        if (recording.holder === null) {
          recording.localOnly = true;
          delete recording.accountId;
        } else {
          recording.accountId = recording.holder;
        }
        delete recording.holder;
      }
    }
    if (!autoSaveGames || !victoryResult || recording.status !== 'idle') return;
    // Saved games do not know every board, so a replay would be wrong.
    const { boardType, rulesOptions } = engine.getGameState();
    if (isKeptOutOfSaves(boardType, rulesOptions)) return;

    // An older game may still need its local fallback. Complete the write but
    // never publish that result into the next game's controls or refs.
    const isCurrent = () => recordingRef.current === recording;
    const notify = (kind: 'success' | 'error', text: string, allowed = () => true) => {
      const show = () => {
        if (!isCurrent() || !allowed()) return;
        if (kind === 'success') {
          saveNotice.current = toast.success(text, { className: 'sandbox-save-success' });
        } else {
          toast.error(text);
        }
      };
      if (endingRef.current) messages.current.push(show);
      else show();
    };
    const syncSession = syncSessionRef.current;

    const saveCompletedGame = async () => {
      const finalState = cloneInitialGameState(engine.getGameState());
      const initialState = recording.opening;

      const seats = finalState.players
        .map((player, i) => player.type ?? playerTypes[i])
        .slice(0, numPlayers);
      const hasHuman = seats.includes('human');
      const hasAI = seats.includes('ai');
      const metadata = {
        source: hasHuman && hasAI ? 'human_vs_ai' : 'sandbox',
        submissionIntent: 'autosave',
        gameId: finalState.id,
        boardType: finalState.board.type,
        numPlayers: finalState.players.length,
        playerTypes: seats,
        players: finalState.players.map(sandboxReplayPlayer),
        victoryReason: victoryResult.reason,
        winnerPlayerNumber: victoryResult.winner,
      };

      const owner = recording.accountId;
      // Match the live owner across A -> B -> A returns while blocking foreign accounts and guests.
      const ownerSessionActive = () =>
        owner
          ? activeAccountRef.current.enabled && activeAccountRef.current.accountId === owner
          : !!syncSession && syncSession === syncSessionRef.current;
      const showLocalSave = async (localOnly: boolean) => {
        if (!localOnly) {
          if (owner) {
            // Queue recount is service-scoped so a newly mounted board for the same
            // owner sees the unlocked row even after this hook instance unmounted.
            await GameSyncService.refreshPendingCount(owner);
          } else if (isCurrent() && ownerSessionActive()) {
            await GameSyncService.refreshPendingCount();
          }
        }
        notify(
          'success',
          localOnly
            ? 'Game saved on this device'
            : 'Game saved on this device. It may sync to the replay server later.',
          () => localOnly || ownerSessionActive()
        );
      };

      const saveGuestGame = async () => {
        // A guest copy becomes readable by anyone using the browser. Stop a
        // pending write on opt-out, without removing an already committed save.
        while (!recordingDisabled.has(engine)) {
          const controller = new AbortController();
          pendingGuestWrites.set(engine, controller);
          recording.discard = () => controller.abort();
          try {
            const result = await storeGameLocally(
              initialState,
              finalState,
              finalState.moveHistory as unknown[],
              {
                ...metadata,
                localOnly: true,
                skipServerSync: true,
                syncPolicy: 'local_only',
              },
              undefined,
              controller.signal
            );
            if (result.success) {
              setRecordingStatus(recording, 'saved-local');
              await showLocalSave(true);
              return;
            }
            // Retry only if the player turned saving back on during rollback.
            if (controller.signal.aborted) continue;
            setRecordingStatus(recording, 'error');
            notify('error', 'Failed to save game');
            return;
          } catch (localError) {
            setRecordingStatus(recording, 'error');
            if (!isCurrent()) return;
            console.error('[useSandboxPersistence] Local storage also failed:', localError);
            notify('error', 'Failed to save game (storage unavailable)');
            return;
          } finally {
            pendingGuestWrites.delete(engine);
            delete recording.discard;
          }
        }
        setRecordingStatus(recording, 'idle');
      };

      // A later retry must never promote a guest recording to a server upload.
      // Signing out must not expose an account game in guest history.
      recording.localOnly ||= !serverPersistenceEnabled && !owner;
      recordings.set(engine, recording);
      setRecordingStatus(recording, 'saving');

      if (recording.localOnly) {
        await saveGuestGame();
        return;
      }

      const ownerActive = () => !owner || ownerSessionActive();

      let notifyLocal = false;
      const upload = async (id?: string) => {
        const disabled = () => recordingDisabled.has(engine);
        if (disabled()) {
          setRecordingStatus(recording, 'idle');
          return;
        }

        const writeCopy = async () => {
          try {
            return await storeGameLocally(
              initialState,
              finalState,
              finalState.moveHistory,
              metadata,
              ...(owner ? [{ id, accountId: owner }] : [])
            );
          } catch {
            return undefined;
          }
        };
        // An interrupted tab releases the Web Lock. Without a lock, wait
        // until the original request fails before creating a retry record.
        let copy = owner && id ? await writeCopy() : undefined;
        let removing: Promise<void> | undefined;
        const discard = () => {
          if (!copy?.success || removing) return;
          removing = deleteGame(copy.id, owner).then((deleted) => {
            if (deleted) copy = undefined;
            removing = undefined;
          });
        };

        // Opting out while the request is outstanding removes the copy
        // immediately. Even after re-enabling, that deletion must finish
        // before deciding whether the upload still has a durable fallback.
        let receipt;
        if (!disabled() && ownerActive()) {
          recording.discard = discard;
          try {
            receipt = await getReplayService().storeGame({
              gameId: finalState.id,
              initialState,
              finalState,
              moves: finalState.moveHistory,
              metadata,
            });
          } catch {
            // The server may have committed even if the response was lost.
          } finally {
            delete recording.discard;
          }
          if (removing) await removing;
        }

        if (receipt?.success) {
          if (owner && copy?.success) await acknowledgeAccountUpload(copy.id, owner);
          setRecordingStatus(recording, 'saved');
          notify('success', `Game saved (${receipt.totalMoves ?? 0} moves)`, ownerActive);
          return;
        }

        // Consent can change during either IndexedDB transaction. Reconcile
        // only local storage here, never repeat the network request.
        for (;;) {
          if (disabled()) {
            if (copy?.success) {
              discard();
              await removing;
              if (!disabled()) continue;
              if (copy?.success) {
                if (owner) deferAccountRemoval(copy.id, owner);
                setRecordingStatus(recording, 'error');
                notify(
                  'error',
                  'Could not remove the local recording. It may still sync after reload.',
                  ownerActive
                );
                return;
              }
            }
            setRecordingStatus(recording, 'idle');
            return;
          }

          if (!copy?.success) {
            copy = await writeCopy();
            if (disabled()) continue;
            if (!copy?.success) {
              setRecordingStatus(recording, 'error');
              notify('error', 'Failed to save game', ownerActive);
              return;
            }
          }

          // Publish the status while holding the lock. Count the queued
          // copy only after releasing it so the count includes this game.
          setRecordingStatus(recording, 'saved-local');
          notifyLocal = true;
          return;
        }
      };

      if (owner && navigator.locks) await withInitialUpload(upload);
      else await upload();
      if (notifyLocal) await showLocalSave(false);
    };

    void saveCompletedGame();
  }, [
    autoSaveGames,
    gameSaveStatus,
    victoryResult,
    engine,
    playerTypes,
    numPlayers,
    stateVersion,
    serverPersistenceEnabled,
    accountId,
    cloneInitialGameState,
  ]);

  return {
    autoSaveGames,
    setAutoSaveGames,
    gameSaveStatus,
    ...(autoSaveGames && save?.localOnly && gameSaveStatus === 'error' && { retryGuestSave }),
    pendingLocalGames: syncState?.pendingCount ?? 0,
    syncState,
    initialGameStateRef,
    gameSavedRef,
    cloneInitialGameState,
  };
}
