/**
 * Keeps the one unfinished local game on this device, so that a reload or a
 * closed tab does not lose it. Finished games go to LocalGameStorage instead.
 */
import type { SerializedGameState } from '../../shared/engine/contracts/serialization';
import { isKeptOutOfSaves } from '../../shared/engine/standardRules';
import type { BoardType, GameState } from '../../shared/types/game';
import { BEST_OF_TWO } from '../utils/aiLevels';
import { getSerializedState } from './sandboxStateManager';
import { scenarioPositionError } from './scenarioValidation';

const STORAGE_KEY = 'ringrift:unfinished-game';
const VERSION = 1;

export interface UnfinishedClock {
  initialTimeMs: number;
  incrementMs: number;
  /** Time left for each player number, without the time spent away. */
  times: Record<number, number>;
}

export interface UnfinishedSeat {
  type: 'human' | 'ai';
  aiDifficulty?: number;
}

export interface UnfinishedGame {
  gameId: string;
  savedAt: string;
  /** Whose game it is. Null is a guest. Nobody else is offered it. */
  accountId: string | null;
  boardType: BoardType;
  state: SerializedGameState;
  /** The position before the first move, which Undo goes back to. */
  opening: SerializedGameState;
  seats: UnfinishedSeat[];
  practice?: 'best_of_2';
  /** Absent in a game without a clock. */
  clock?: UnfinishedClock;
}

interface Extras {
  /** The board on screen in this tab, which outlives its page. */
  board: object;
  accountId: string | null;
  clock?: UnfinishedClock | undefined;
  /** The level in a computer's seat, if the player record does not hold it. */
  levelOf?: (playerNumber: number) => number | undefined;
}

// Last attempted position per board, and the entry this tab can still update.
const written = new WeakMap<object, { game: string; entry: string | null; failed?: true }>();

/** Only refill an empty slot without a move if this board removed its own entry. */
export function pauseUnfinishedGame(board: object): void {
  const last = written.get(board);
  if (!last?.entry) return;
  try {
    if (localStorage.getItem(STORAGE_KEY) !== last.entry) return;
    localStorage.removeItem(STORAGE_KEY);
    last.entry = null;
  } catch {
    // The browser may have disabled storage since the last move.
  }
}

/** A game worth keeping: under way, with a move by a person, on a board that saves know. */
function isWorthKeeping(state: GameState): boolean {
  const people = new Set(
    state.players.filter((player) => player.type === 'human').map((player) => player.playerNumber)
  );
  return (
    state.gameStatus === 'active' &&
    !isKeptOutOfSaves(state.boardType, state.rulesOptions) &&
    state.moveHistory.some((move) => people.has(move.player))
  );
}

/**
 * Replace the kept game with this position. Without a
 * step since the last time, this tab only brings its own entry up to date: another tab
 * may have gone on with this game, ended it or started a newer one.
 */
export function writeUnfinishedGame(
  state: GameState,
  opening: GameState,
  extras: Extras
): 'saved' | 'skipped' | 'failed' {
  if (!isWorthKeeping(state)) {
    // Undo can go back to the start of the game that was kept.
    dropUnfinishedGame(state.id);
    return 'skipped';
  }
  const computers = state.players.filter((player) => player.type === 'ai');
  const practice =
    computers.length > 0 && computers.every((player) => player.username === BEST_OF_TWO);
  const game: UnfinishedGame = {
    gameId: state.id,
    savedAt: new Date().toISOString(),
    accountId: extras.accountId,
    boardType: state.boardType,
    state: getSerializedState(state),
    opening: getSerializedState(opening),
    seats: state.players.map((player) => {
      const level = player.aiDifficulty ?? extras.levelOf?.(player.playerNumber);
      return player.type === 'ai'
        ? { type: 'ai', ...(level !== undefined && { aiDifficulty: level }) }
        : { type: 'human' };
    }),
    ...(practice && { practice: 'best_of_2' as const }),
    ...(extras.clock && { clock: extras.clock }),
  };
  const last = written.get(extras.board);
  const steps = JSON.stringify([game.accountId, game.state]);
  try {
    if (last?.game === steps && localStorage.getItem(STORAGE_KEY) !== last.entry) {
      // Respect the other tab without clearing a warning for a turn we still haven't saved.
      return last.failed ? 'failed' : 'skipped';
    }
    const entry = JSON.stringify({ version: VERSION, game });
    localStorage.setItem(STORAGE_KEY, entry);
    written.set(extras.board, { game: steps, entry });
    return 'saved';
  } catch {
    // When only the clock changed, remember that we cleared our own entry.
    // The next page exit can then save this turn if storage is available again.
    if (last?.game === steps) {
      pauseUnfinishedGame(extras.board);
      last.failed = true;
    } else {
      dropUnfinishedGame(state.id);
      // A later page exit retries this position. It may fill an empty slot,
      // but it must not replace a game played in another tab since the failure.
      written.set(extras.board, { game: steps, entry: null, failed: true });
    }
    return 'failed';
  }
}

export function keepUnfinishedGame(state: GameState, opening: GameState, extras: Extras): boolean {
  return writeUnfinishedGame(state, opening, extras) === 'saved';
}

function isClock(value: unknown, players: number): value is UnfinishedClock {
  if (!value || typeof value !== 'object') return false;
  const { initialTimeMs, incrementMs, times } = value as Partial<UnfinishedClock>;
  const isTime = (ms: unknown) => typeof ms === 'number' && Number.isFinite(ms) && ms >= 0;
  return (
    isTime(initialTimeMs) &&
    isTime(incrementMs) &&
    !!times &&
    typeof times === 'object' &&
    Array.from({ length: players }, (_, i) => times[i + 1]).every(isTime)
  );
}

function isSeat(value: unknown): value is UnfinishedSeat {
  if (!value || typeof value !== 'object') return false;
  const { type, aiDifficulty } = value as Partial<UnfinishedSeat>;
  return (
    (type === 'human' || type === 'ai') &&
    (aiDifficulty === undefined ||
      (Number.isInteger(aiDifficulty) && aiDifficulty >= 1 && aiDifficulty <= 10))
  );
}

function read(): UnfinishedGame | null {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null') as {
      version?: unknown;
      game?: UnfinishedGame;
    } | null;
    const game = saved?.version === VERSION ? saved.game : undefined;
    if (!game || typeof game.gameId !== 'string' || !Array.isArray(game.seats)) return null;
    const count = game.seats.length;
    if (
      !(game.accountId === null || typeof game.accountId === 'string') ||
      !game.seats.every(isSeat) ||
      game.state?.gameStatus !== 'active' ||
      scenarioPositionError(game.state, game.boardType, count) ||
      scenarioPositionError(game.opening, game.boardType, count) ||
      (game.clock !== undefined && !isClock(game.clock, count))
    )
      return null;
    return game;
  } catch {
    return null;
  }
}

/** The kept game, if it belongs to this viewer and can still be opened. */
export function readUnfinishedGame(accountId: string | null): UnfinishedGame | null {
  const game = read();
  return game && game.accountId === accountId ? game : null;
}

/**
 * Forget a game that ended or was given up. Another tab may have kept a
 * different game since, so name the one that is over.
 */
export function dropUnfinishedGame(gameId: string): void {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === null) return;
    const kept = (JSON.parse(raw) as { game?: { gameId?: unknown } } | null)?.game?.gameId;
    if (kept === undefined || kept === gameId) localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Without readable storage there is nothing to offer either.
  }
}
