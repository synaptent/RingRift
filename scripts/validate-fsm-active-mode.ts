#!/usr/bin/env npx ts-node -T
/**
 * FSM Active Mode Validation Script
 *
 * Replay the sampled records through the strict TypeScript engine. Mode labels
 * are preserved for CLI compatibility. They do not restore legacy validation.
 *
 * Usage:
 *   TS_NODE_PROJECT=tsconfig.server.json npx ts-node -T scripts/validate-fsm-active-mode.ts
 *
 * Options:
 *   --db <path>       Validate specific database (can be repeated)
 *   --limit <n>       Max games per database (default: 50)
 *   --mode <mode>     'shadow', 'active' or 'both' (default: both)
 *   --verbose         Show per-game results
 *   --debug           Enable detailed FSM debug logging
 *   --fail-fast       Stop on first error
 */

import * as fs from 'fs';
import * as path from 'path';
import { gunzipSync } from 'zlib';
import Database from 'better-sqlite3';

import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import { readStoredMove } from '../src/shared/replay/storedMove';
import { reverseStackOrder } from '../src/shared/engine/contracts/ringOrder';
import type { SerializedGameState } from '../src/shared/engine/contracts/serialization';
import { BOARD_CONFIGS, type BoardType, type Move } from '../src/shared/types/game';
import { setFSMDebugLogger, consoleFSMDebugLogger } from '../src/shared/engine/fsm/FSMAdapter';

type Mode = 'shadow' | 'active';
interface GameRow {
  game_id: string;
  board_type: BoardType;
  num_players: number;
  total_moves: number;
}

interface DatabaseStats {
  db: string;
  gamesValidated: number;
  gamesPassed: number;
  gamesFailed: number;
  totalMoves: number;
  totalDivergences: number;
  databaseError: boolean;
}

// Read only the replay tables. The server's full game reader also requires
// player metadata and parses later actions before the first one is checked.
function readInitialState(db: Database.Database, game: GameRow) {
  const row = db
    .prepare<
      [string],
      { initial_state_json: string | Buffer; compressed: number }
    >('SELECT initial_state_json, compressed FROM game_initial_state WHERE game_id = ?')
    .get(game.game_id);
  if (!row) return undefined;
  const data = row.initial_state_json;
  const json = row.compressed && Buffer.isBuffer(data) ? gunzipSync(data) : data;
  const state = JSON.parse(
    typeof json === 'string' ? json : json.toString('utf8')
  ) as SerializedGameState;
  if (
    state?.board?.type !== game.board_type ||
    state.board.size !== BOARD_CONFIGS[game.board_type].size ||
    state.players?.length !== game.num_players ||
    state.players.some((player, i) => player.playerNumber !== i + 1) ||
    state.gameStatus !== 'active'
  ) {
    throw new Error('Invalid initial state or board and player mismatch');
  }
  // GameReplayDB stores the top ring last, as in SelfPlayGameService.
  state.board.stacks = reverseStackOrder(state.board.stacks);
  return state;
}

// Decode nullable Python fields as in replayRecordedActions. Never insert a
// missing phase or infer the actor from the current position.
function readAction(json: string, step: number, player: number, numPlayers: number): Move {
  const action = JSON.parse(json) as Move;
  if (action?.moveNumber !== step || action.player !== player) {
    throw new Error('Action number or player does not match the current position');
  }
  const decoded = readStoredMove(
    { moveNumber: step, moveType: action.type, moveData: action },
    step,
    numPlayers
  );
  const fields = Object.fromEntries(Object.entries(action).filter(([, value]) => value != null));
  const move = {
    ...fields,
    ...decoded,
    timestamp: new Date(action.timestamp ?? 0),
    id: action.id ?? 'recorded-' + step,
    thinkTime: decoded.thinkTimeMs ?? 0,
    to: decoded.to ?? { x: 0, y: 0 },
  } as Move;
  if (!Number.isFinite(move.timestamp.getTime())) throw new Error('Invalid timestamp');
  if (move.type === 'forced_elimination' && move.placementCount === 0) delete move.placementCount;
  return move;
}

// Keep command output separate from the replay engine's diagnostic stream.
// A thrown or rejected move must never leave the stream redirected.
function captureDivergences(logger: Pick<Console, 'log'>, verbose: boolean) {
  const { log } = logger;
  const capture = {
    count: 0,
    restore() {
      logger.log = log;
    },
  };
  logger.log = (...args: unknown[]) => {
    if (
      args.some(
        (arg) =>
          typeof arg === 'string' &&
          (arg.includes('DIVERGENCE') || arg.includes('[FSM_SHADOW_VALIDATION]'))
      )
    ) {
      capture.count++;
    }
    if (verbose) log(...args);
  };
  return capture;
}

async function validateGame(db: Database.Database, game: GameRow, mode: Mode, verbose: boolean) {
  const previousMode = process.env.RINGRIFT_FSM_VALIDATION_MODE;
  const capture = captureDivergences(console, verbose);
  let movesApplied = 0;
  try {
    process.env.RINGRIFT_FSM_VALIDATION_MODE = mode;
    const { game_id: gameId, board_type: boardType, num_players: numPlayers } = game;
    if (
      !gameId ||
      !Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, boardType) ||
      !Number.isInteger(numPlayers) ||
      numPlayers < 2 ||
      numPlayers > 4
    ) {
      throw new Error('Invalid game ID, board or player count');
    }
    const moves = db
      .prepare<
        [string],
        { move_number: number; move_json: string }
      >('SELECT move_number, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number')
      .all(gameId);
    if (!moves.length) throw new Error('No moves to validate');
    if (moves.length !== game.total_moves) {
      throw new Error('Recorded move count does not match stored rows');
    }
    const engine = new CanonicalReplayEngine({
      gameId,
      boardType,
      numPlayers,
      strictReplay: true,
      initialState: readInitialState(db, game),
    });

    // GameReplayDB rows may be zero- or one-based. Actions start at one.
    const base = moves[0].move_number;
    for (const row of moves) {
      const step = movesApplied + 1;
      try {
        if ((base !== 0 && base !== 1) || row.move_number !== base + movesApplied) {
          throw new Error('Invalid recorded move sequence');
        }
        const move = readAction(row.move_json, step, engine.getState().currentPlayer, numPlayers);
        const result = await engine.applyMove(move);
        if (!result.success) throw new Error(result.error || 'Rejected by replay engine');
        movesApplied++;
      } catch (err) {
        throw new Error(`Move ${step}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    return { movesApplied, divergences: capture.count };
  } catch (err) {
    return {
      movesApplied,
      divergences: capture.count,
      error: err instanceof Error ? err.message : String(err),
    };
  } finally {
    capture.restore();
    if (previousMode === undefined) delete process.env.RINGRIFT_FSM_VALIDATION_MODE;
    else process.env.RINGRIFT_FSM_VALIDATION_MODE = previousMode;
  }
}

async function validateDatabase(
  dbPath: string,
  limit: number,
  modes: Mode[],
  failFast: boolean,
  verbose: boolean
): Promise<DatabaseStats> {
  const { log: originalConsoleLog } = console;
  const stats: DatabaseStats = {
    db: dbPath,
    gamesValidated: 0,
    gamesPassed: 0,
    gamesFailed: 0,
    totalMoves: 0,
    totalDivergences: 0,
    databaseError: false,
  };
  let db: Database.Database | undefined;
  try {
    if (!fs.existsSync(dbPath)) throw new Error('Database not found');
    db = new Database(dbPath, { readonly: true });
    const games = db
      .prepare<
        [number],
        GameRow
      >('SELECT game_id, board_type, num_players, total_moves FROM games LIMIT ?')
      .all(limit);
    if (!games.length) throw new Error('No games to validate');
    originalConsoleLog(`\n📁 Validating ${dbPath} (${games.length} games)`);
    for (const game of games) {
      for (const mode of modes) {
        const result = await validateGame(db, game, mode, verbose);
        stats.gamesValidated++;
        stats.totalMoves += result.movesApplied;
        stats.totalDivergences += result.divergences;
        const label = `${game.game_id} [${mode}]`;
        if (!('error' in result) && result.divergences === 0) {
          stats.gamesPassed++;
          if (verbose) originalConsoleLog(`  ✓ ${label}: ${result.movesApplied} moves`);
        } else {
          stats.gamesFailed++;
          const reason = 'error' in result ? result.error : `${result.divergences} divergences`;
          originalConsoleLog(`  ✗ ${label}: ${reason}`);
          if (failFast) return stats;
        }
      }
    }
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    stats.databaseError = true;
    originalConsoleLog(`  ✗ ${dbPath}: ${reason}`);
  } finally {
    db?.close();
  }
  return stats;
}

export async function main(args: string[] = process.argv.slice(2)): Promise<number> {
  const { log: originalConsoleLog } = console;
  const databases: string[] = [];
  let limit = 50;
  let modes: Mode[] = ['shadow', 'active'];
  const verbose = args.includes('--verbose');
  const debug = args.includes('--debug');
  const failFast = args.includes('--fail-fast');

  for (let i = 0; i < args.length; i++) {
    const flag = args[i];
    if (flag === '--verbose' || flag === '--debug' || flag === '--fail-fast') continue;
    const value = args[++i];
    if (flag === '--db' && value?.trim() && !value.startsWith('--')) {
      databases.push(value);
    } else if (
      flag === '--limit' &&
      /^\d+$/.test(value) &&
      Number.isSafeInteger(Number(value)) &&
      Number(value) > 0
    ) {
      limit = Number(value);
    } else if (
      flag === '--mode' &&
      (value === 'active' || value === 'shadow' || value === 'both')
    ) {
      modes = value === 'both' ? ['shadow', 'active'] : [value];
    } else {
      originalConsoleLog(
        flag === '--limit'
          ? 'Expected a positive integer for --limit'
          : `Invalid argument or missing value for ${flag}`
      );
      return 1;
    }
  }

  // Default databases if none specified
  if (databases.length === 0) {
    const defaultDbs = [
      'ai-service/data/games/selfplay.db',
      'ai-service/data/games/canonical_square8.db',
      'ai-service/data/games/coverage_selfplay.db',
    ];
    for (const db of defaultDbs) {
      if (fs.existsSync(db)) {
        databases.push(db);
      }
    }
  }

  if (databases.length === 0) {
    originalConsoleLog('No databases found to validate.');
    return 1;
  }

  originalConsoleLog('═══════════════════════════════════════════════════════════');
  originalConsoleLog('  FSM Active Mode Validation');
  originalConsoleLog('═══════════════════════════════════════════════════════════');
  originalConsoleLog(`  Databases: ${databases.length}`);
  originalConsoleLog(`  Limit per DB: ${limit}`);
  originalConsoleLog(`  Modes: ${modes.join(', ')}`);
  originalConsoleLog(`  Debug: ${debug}`);
  originalConsoleLog(`  Fail fast: ${failFast}`);
  originalConsoleLog('═══════════════════════════════════════════════════════════');

  const allStats: DatabaseStats[] = [];

  if (debug) setFSMDebugLogger(consoleFSMDebugLogger);
  try {
    for (const dbPath of databases) {
      const stats = await validateDatabase(dbPath, limit, modes, failFast, verbose);
      allStats.push(stats);

      if (failFast && (stats.databaseError || stats.gamesFailed > 0)) {
        break;
      }
    }
  } finally {
    if (debug) setFSMDebugLogger(null);
  }

  // Summary
  originalConsoleLog('\n═══════════════════════════════════════════════════════════');
  originalConsoleLog('  VALIDATION SUMMARY');
  originalConsoleLog('═══════════════════════════════════════════════════════════\n');

  let totalPassed = 0;
  let totalFailed = 0;
  let totalMoves = 0;
  let totalDivergences = 0;

  for (const stats of allStats) {
    totalPassed += stats.gamesPassed;
    totalFailed += stats.gamesFailed;
    totalMoves += stats.totalMoves;
    totalDivergences += stats.totalDivergences;

    const status = !stats.databaseError && stats.gamesFailed === 0 ? '✓' : '✗';
    originalConsoleLog(
      `  ${status} ${path.basename(stats.db)}: ${stats.gamesPassed}/${stats.gamesValidated} passed, ${stats.totalMoves} moves`
    );
  }

  originalConsoleLog('\n───────────────────────────────────────────────────────────');
  originalConsoleLog(`  Total: ${totalPassed}/${totalPassed + totalFailed} games passed`);
  originalConsoleLog(`  Moves validated: ${totalMoves}`);
  originalConsoleLog(`  Divergences: ${totalDivergences}`);
  originalConsoleLog('───────────────────────────────────────────────────────────\n');

  if (
    totalPassed > 0 &&
    totalFailed === 0 &&
    totalDivergences === 0 &&
    allStats.every((stats) => !stats.databaseError && stats.gamesPassed > 0)
  ) {
    originalConsoleLog('✅ VALIDATION PASSED - All sampled moves replayed\n');
    return 0;
  } else {
    originalConsoleLog('❌ VALIDATION FAILED - Do not enable active mode\n');

    if (totalDivergences > 0) {
      originalConsoleLog(`   ${totalDivergences} divergences detected`);
    }
    if (totalFailed > 0) {
      originalConsoleLog(`   ${totalFailed} games failed validation`);
    }

    originalConsoleLog('\n   Review errors above and fix before proceeding.\n');
    return 1;
  }
}

if (require.main === module) {
  main()
    .then((code) => {
      process.exitCode = code;
    })
    .catch((err) => {
      console.error('Validation failed:', err);
      process.exitCode = 1;
    });
}
