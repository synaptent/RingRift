/**
 * Keeps the local game on this device after each step, and offers it again on
 * the setup page when a reload or a closed tab ended the page before the game.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { staysOnDevice } from '../../shared/engine/standardRules';
import type { BoardType, GameState } from '../../shared/types/game';
import type { LocalConfig } from '../contexts/SandboxContext';
import type {
  ClientSandboxEngine,
  SandboxInteractionHandler,
} from '../sandbox/ClientSandboxEngine';
import { restoreOpening } from '../sandbox/sandboxHistoryManager';
import {
  dropUnfinishedGame,
  keepUnfinishedGame,
  pauseUnfinishedGame,
  readUnfinishedGame,
  writeUnfinishedGame,
  type UnfinishedClock,
  type UnfinishedGame,
} from '../sandbox/unfinishedGame';
import { restoreClock } from './useSandboxClock';
import { openRecording, restoreRecording, type LocalPlayerType } from './useSandboxPersistence';

/** Several steps of one move follow each other at once. Write them together. */
const WRITE_DELAY_MS = 250;

interface Options {
  engine: ClientSandboxEngine | null;
  /** Changes with every step of the game. */
  version: number;
  autoSaveGames: boolean;
  /** The board as last drawn. Within a turn that asks a question it is halfway. */
  position: GameState | null;
  /** The signed-in account, null for a guest, undefined until that is known. */
  account: string | null | undefined;
  readClock: (() => UnfinishedClock) | undefined;
  /** The engine waits for an answer, which a saved position cannot ask for again. */
  choosing: boolean;
  /** Find out who plays the computer's seats. Null means the player went back. */
  check: (
    board: BoardType,
    count: number,
    levels: number[]
  ) => Promise<'service' | 'local_heuristic' | null | undefined>;
  setConfig: (change: (previous: LocalConfig) => LocalConfig) => void;
  createHandler: (seats: LocalPlayerType[]) => SandboxInteractionHandler;
  createEngine: (options: {
    boardType: BoardType;
    numPlayers: number;
    playerTypes: LocalPlayerType[];
    aiDifficulties: number[];
    interactionHandler: SandboxInteractionHandler;
  }) => ClientSandboxEngine;
  onOpen: (engine: ClientSandboxEngine, timed: boolean) => void;
}

export interface UnfinishedGameOffer {
  game: UnfinishedGame | null;
  continueGame: () => void;
}

// Help unmounts the board, but its engine can still be waiting for an answer.
// Keep the last whole step with that engine so the clock can resume on return.
type ResumeStep = Pick<Options, 'readClock' | 'choosing' | 'position' | 'version'>;
const resumeSteps = new WeakMap<ClientSandboxEngine, ResumeStep>();

export function useUnfinishedGame(options: Options): UnfinishedGameOffer & { saveFailed: boolean } {
  const { engine, version, account, autoSaveGames } = options;
  const latest = useRef(options);
  latest.current = options;
  const [failedId, setFailedId] = useState<string | null>(null);
  const [game, setGame] = useState<UnfinishedGame | null>(null);

  const { readClock, choosing, position } = options;
  useLayoutEffect(() => {
    if (!engine) return;
    const last = resumeSteps.get(engine);
    const isStep = !choosing && last?.version !== version;
    resumeSteps.set(engine, {
      readClock,
      choosing,
      version,
      position: isStep ? position : (last?.position ?? null),
    });
  }, [engine, version, readClock, choosing, position]);

  const write = useCallback(() => {
    if (!engine) return;
    if (latest.current.engine === engine && !latest.current.autoSaveGames) {
      pauseUnfinishedGame(engine);
      return;
    }
    const state = engine.getGameState();
    const recording = openRecording(engine);
    if (!recording || state.gameStatus !== 'active') {
      dropUnfinishedGame(state.id);
      return;
    }
    const entry = resumeSteps.get(engine);
    const saved = entry?.choosing ? entry.position : state;
    if (!saved || saved.id !== state.id) return;
    const result = writeUnfinishedGame(saved, recording.opening, {
      board: engine,
      accountId: recording.accountId,
      clock: entry?.readClock?.(),
      levelOf: (player) => engine.getAIDifficulty(player),
    });
    // A final write from a previous board must not change the current notice.
    if (latest.current.engine === engine) setFailedId(result === 'failed' ? state.id : null);
  }, [engine]);

  useEffect(() => {
    // Switching saving off or back on need not change the position.
    if (!autoSaveGames) return write();
    const timer = window.setTimeout(write, WRITE_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [write, version, autoSaveGames]);

  useEffect(() => {
    // A phone can end a page in the background without another event.
    const leave = () => {
      if (document.visibilityState === 'hidden') write();
    };
    window.addEventListener('pagehide', write);
    document.addEventListener('visibilitychange', leave);
    return () => {
      window.removeEventListener('pagehide', write);
      document.removeEventListener('visibilitychange', leave);
      write();
    };
  }, [write]);

  // Cleaning up above comes first, so this finds the last step.
  useEffect(() => {
    const read = () =>
      setGame(engine || account === undefined ? null : readUnfinishedGame(account));
    read();
    // Another tab can go on with the offered game or end it.
    window.addEventListener('storage', read);
    return () => window.removeEventListener('storage', read);
  }, [engine, account]);

  const continueGame = useCallback(async () => {
    if (!game) return;
    const { boardType, state, seats, practice, clock } = game;
    const { check, setConfig, createHandler, createEngine, onOpen } = latest.current;
    const kinds = seats.map((seat) => seat.type);
    const levels = seats.map((seat) => seat.aiDifficulty ?? 4);
    const mode =
      practice || staysOnDevice(boardType, state.rulesOptions)
        ? 'local_heuristic'
        : await check(
            boardType,
            seats.length,
            levels.filter((_, i) => kinds[i] === 'ai')
          );
    // The viewer can change while the opponents are being checked.
    if (!mode || latest.current.account !== game.accountId || latest.current.engine) return;
    // Another tab can finish or replace the game before its storage event arrives.
    // Refresh the offer instead of opening a different turn or restoring the old clock.
    const current = readUnfinishedGame(game.accountId);
    if (!current || JSON.stringify(current) !== JSON.stringify(game)) {
      setGame(current);
      return;
    }
    setConfig((previous) => ({
      ...previous,
      boardType,
      numPlayers: seats.length,
      playerTypes: [...kinds, ...previous.playerTypes.slice(seats.length)],
      aiDifficulties: previous.aiDifficulties.map((level, i) => seats[i]?.aiDifficulty ?? level),
    }));
    const interactionHandler = createHandler(kinds);
    const next = createEngine({
      boardType,
      numPlayers: seats.length,
      playerTypes: kinds,
      aiDifficulties: levels,
      interactionHandler,
    });
    // Another tab can still have this game. Like a finished game that is taken back,
    // it goes on under its own id, so that both can be saved.
    const gameId = next.getGameState().id;
    next.initFromSerializedState(
      { ...state, gameId },
      kinds,
      interactionHandler,
      levels,
      undefined,
      { ...game.opening, gameId },
      true
    );
    next.configureOpponents(mode === 'local_heuristic', practice);
    const resumed = next.getGameState();
    const opening = restoreOpening({ ...game.opening, gameId }, resumed);
    if (opening) {
      restoreRecording(next, opening, game.accountId);
      // The offer now stands for this board, even if its time runs out at once.
      keepUnfinishedGame(resumed, opening, { board: next, accountId: game.accountId, clock });
    }
    if (clock) {
      const { times, ...timeControl } = clock;
      restoreClock(next, timeControl, times);
    }
    onOpen(next, !!clock);
  }, [game]);

  const saveFailed = autoSaveGames && position?.gameStatus === 'active' && position.id === failedId;
  return { game, saveFailed, continueGame: () => void continueGame() };
}
