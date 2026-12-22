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

import { useState, useEffect, useRef, useCallback } from 'react';
import toast from 'react-hot-toast';
import type { GameState } from '../../shared/types/game';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { sandboxReplayPlayer } from '../sandbox/sandboxReplayPlayers';
import { getReplayService } from '../services/ReplayService';
import {
  storeGameLocally,
  getPendingCount,
  deleteGame,
  withInitialUpload,
} from '../services/LocalGameStorage';
import { GameSyncService, type SyncState } from '../services/GameSyncService';

// ═══════════════════════════════════════════════════════════════════════════
// TYPES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Save status for UI feedback.
 */
export type GameSaveStatus = 'idle' | 'saving' | 'saved' | 'saved-local' | 'error';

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

interface Recording {
  opening: GameState;
  status: GameSaveStatus;
  localOnly: boolean | null;
  accountId?: string;
  heldId?: string;
  listeners: Set<(status: GameSaveStatus) => void>;
}

// Keep guest openings and any started save with the retained engine.
// Without an account identity, never resume an unstarted server write.
const recordings = new WeakMap<ClientSandboxEngine, Recording>();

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
  } = options;

  // Derive victory result from engine
  const victoryResult = engine?.getVictoryResult() ?? null;

  // State
  const [autoSaveGames, setAutoSaveGames] = useState(
    () => defaultAutoSave && (!engine || !recordingDisabled.has(engine))
  );
  useEffect(() => {
    if (!engine) return;
    if (autoSaveGames) recordingDisabled.delete(engine);
    else {
      recordingDisabled.add(engine);
      const heldId = recordings.get(engine)?.heldId;
      if (heldId) void deleteGame(heldId);
    }
  }, [autoSaveGames, engine]);

  const [gameSaveStatus, setGameSaveStatus] = useState<GameSaveStatus>('idle');
  const [pendingLocalGames, setPendingLocalGames] = useState(0);
  const [syncState, setSyncState] = useState<SyncState | null>(null);
  // A pending count can outlive a sign-out and even the next sign-in.
  const syncSessionRef = useRef<symbol | null>(null);

  // Refs for tracking saves
  const initialGameStateRef = useRef<GameState | null>(null);
  const gameSavedRef = useRef(false);
  const recordingRef = useRef<Recording | null>(null);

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
      setGameSaveStatus(status);
    };
    reflect(recording?.status ?? 'idle');
    recording?.listeners.add(reflect);
    return () => {
      recording?.listeners.delete(reflect);
      recordingRef.current = null;
    };
  }, [engine, cloneInitialGameState]);

  // Start game sync service and subscribe to state updates
  useEffect(() => {
    if (!serverPersistenceEnabled) {
      setSyncState(null);
      setPendingLocalGames(0);
      return;
    }

    syncSessionRef.current = Symbol();
    GameSyncService.start(accountId);
    const unsubscribe = GameSyncService.subscribe((state) => {
      setSyncState(state);
      setPendingLocalGames(state.pendingCount);
    });
    return () => {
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
      if (serverPersistenceEnabled) recording.accountId = accountId;
      if (recording.localOnly) recordings.set(engine, recording);
    }
    if (!autoSaveGames) {
      // Turning auto-save back on explicitly retries a failed recording.
      if (recording.status === 'error') setRecordingStatus(recording, 'idle');
      return;
    }
    if (!victoryResult || recording.status !== 'idle') return;

    // An older game may still need its local fallback. Complete the write but
    // never publish that result into the next game's controls or refs.
    const isCurrent = () => recordingRef.current === recording;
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
      const showLocalSave = async (localOnly: boolean) => {
        setRecordingStatus(recording, 'saved-local');
        if (!isCurrent()) return;
        if (!localOnly) {
          if (syncSession !== syncSessionRef.current) return;
          const newCount = await getPendingCount(owner).catch(() => null);
          if (!isCurrent() || syncSession !== syncSessionRef.current) return;
          if (newCount !== null) setPendingLocalGames(newCount);
        }
        toast.success(
          localOnly ? 'Game saved locally' : 'Game saved locally (will sync when server available)',
          { icon: '💾' }
        );
      };

      const saveLocally = async (localOnly: boolean): Promise<void> => {
        // Fallback to IndexedDB local storage
        try {
          const localResult = await storeGameLocally(
            initialState,
            finalState,
            finalState.moveHistory as unknown[],
            !localOnly
              ? metadata
              : {
                  ...metadata,
                  localOnly: true,
                  skipServerSync: true,
                  syncPolicy: 'local_only',
                },
            ...(!localOnly && owner ? [{ accountId: owner }] : [])
          );

          if (localResult.success) {
            if (!localOnly && recordingDisabled.has(engine)) {
              await deleteGame(localResult.id);
              setRecordingStatus(recording, 'idle');
              return;
            }
            await showLocalSave(localOnly);
          } else {
            setRecordingStatus(recording, 'error');
            if (!isCurrent()) return;
            toast.error('Failed to save game');
          }
        } catch (localError) {
          setRecordingStatus(recording, 'error');
          if (!isCurrent()) return;
          console.error('[useSandboxPersistence] Local storage also failed:', localError);
          toast.error('Failed to save game (storage unavailable)');
        }
      };

      // A later retry must never promote a guest recording to a server upload.
      // Signing out must not expose an account game in guest history.
      recording.localOnly ||= !serverPersistenceEnabled && !owner;
      recordings.set(engine, recording);
      setRecordingStatus(recording, 'saving');

      if (recording.localOnly) {
        await saveLocally(true);
        return;
      }

      const ownerActive = () =>
        !owner || (!!syncSession && owner === accountId && syncSession === syncSessionRef.current);
      const upload = async (id?: string) => {
        if (recordingDisabled.has(engine)) {
          setRecordingStatus(recording, 'idle');
          return;
        }
        if (owner && id) {
          const held = await storeGameLocally(
            initialState,
            finalState,
            finalState.moveHistory,
            metadata,
            { id, accountId: owner }
          );
          if (held.success) recording.heldId = id;
        }
        const heldId = recording.heldId;
        const discard = async () => {
          if (heldId) await deleteGame(heldId);
          delete recording.heldId;
        };
        if (recordingDisabled.has(engine)) {
          await discard();
          setRecordingStatus(recording, 'idle');
          return;
        }
        if (!ownerActive()) {
          // The original account can recover the committed row. Do not
          // dispatch under another session or create an ownerless fallback.
          delete recording.heldId;
          if (heldId) setRecordingStatus(recording, 'saved-local');
          else await saveLocally(false);
          return;
        }
        try {
          const result = await getReplayService().storeGame({
            gameId: finalState.id,
            initialState,
            finalState,
            moves: finalState.moveHistory as unknown as Record<string, unknown>[],
            metadata,
          });
          if (result.success) {
            await discard();
            setRecordingStatus(recording, 'saved');
            if (isCurrent()) toast.success(`Game saved (${result.totalMoves ?? 0} moves)`);
            return;
          }
        } catch {
          // The server may have committed even if the response was lost.
        }
        if (recordingDisabled.has(engine)) {
          await discard();
          setRecordingStatus(recording, 'idle');
        } else if (!heldId) {
          // This fallback is still bound to the opening account.
          await saveLocally(false);
        }
      };

      if (owner && navigator.locks) await withInitialUpload(upload);
      else await upload();
      // Count the same row only after releasing the lock. Never insert
      // another copy because a response was lost.
      if (recording.heldId) {
        delete recording.heldId;
        await showLocalSave(false);
      }
    };

    void saveCompletedGame();
  }, [
    autoSaveGames,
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
    // Hide account controls on the first guest render, before effect cleanup.
    pendingLocalGames: serverPersistenceEnabled ? pendingLocalGames : 0,
    syncState: serverPersistenceEnabled ? syncState : null,
    initialGameStateRef,
    gameSavedRef,
    cloneInitialGameState,
  };
}
