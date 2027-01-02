#!/usr/bin/env npx ts-node
/* eslint-disable no-console */
/**
 * Debug script to trace parity divergence for a specific game.
 *
 * Replays a game from a GameReplayDB with the TypeScript rules and prints each
 * position next to the one Python recorded after the same move.
 *
 * Usage: TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/debug-parity-game.ts --help
 */

import Database from 'better-sqlite3';
import * as fs from 'fs';
import * as path from 'path';
import { parseArgs } from 'node:util';
import { gunzipSync } from 'zlib';
import { SelfPlayGameService } from '../src/server/services/SelfPlayGameService';
import { fingerprintGameState } from '../src/shared/engine/core';
import { reverseStackOrder } from '../src/shared/engine/contracts/ringOrder';
import { deserializeGameState } from '../src/shared/engine/contracts/serialization';
import type { SerializedGameState } from '../src/shared/engine/contracts/serialization';
import { isLegacyMoveType } from '../src/shared/engine/legacy/legacyMoveTypes';
import { VALID_MOVES_BY_PHASE, isMoveValidInPhase } from '../src/shared/engine/phaseValidation';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import { positionToString } from '../src/shared/types/game';
import type { BoardType, GameState, Move, Position } from '../src/shared/types/game';
import { buildCanonicalMoveFromSelfPlayRecord } from './selfplay-db-ts-replay';

const USAGE = `Usage:
  TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/debug-parity-game.ts \\
    --db <file> --game <id> [--moves <number>]

Replays a recorded game with the TypeScript rules and prints each position next
to the one Python recorded after the same move. The database is only read, but
SQLite can put its own -wal and -shm files next to it.

Options:
  --db <file>       SQLite database written by the Python recorder (GameReplayDB)
  --game <id>       The game to replay
  --moves <number>  How many moves to show, from the start (default 20)
  --help            Show this text

Exit codes:
  0  no difference in the moves shown (the output names moves that have no
     recorded position to compare with)
  1  a position differs, or a recorded move could not be applied
  2  the replay could not start or finish: a wrong option, or a file, game or
     table that is missing or cannot be read`;

const TABLES = [
  'games',
  'game_players',
  'game_initial_state',
  'game_moves',
  'game_history_entries',
];

function checkTables(db: Database.Database, dbPath: string): void {
  const rows = db.prepare("SELECT name FROM sqlite_master WHERE type = 'table'").all() as Array<{
    name: string;
  }>;
  const present = new Set(rows.map((row) => row.name));
  const missing = TABLES.filter((table) => !present.has(table));
  if (missing.length > 0) {
    throw new Error(`Missing table in ${dbPath}: ${missing.join(', ')}`);
  }
}

function loadPythonStateAfterMove(
  db: Database.Database,
  gameId: string,
  moveNumber: number
): GameState | null {
  const row = db
    .prepare(
      `
    SELECT state_after_json as json, compressed_states as compressed
    FROM game_history_entries
    WHERE game_id = ? AND move_number = ?
  `
    )
    .get(gameId, moveNumber) as { json: string | null; compressed: number } | undefined;

  if (!row?.json) return null;
  try {
    // The recorder keeps compressed states as base64 text, not as a blob.
    const json = row.compressed
      ? gunzipSync(Buffer.from(row.json, 'base64')).toString('utf8')
      : row.json;
    const state = JSON.parse(json) as SerializedGameState & {
      chainCaptureState?: { currentPosition: Position } | null;
    };
    state.board.stacks = reverseStackOrder(state.board.stacks);
    // Python's own format names the running capture chain differently.
    if (state.chainCaptureState) {
      state.chainCapturePosition = state.chainCaptureState.currentPosition;
    }
    return deserializeGameState(state);
  } catch (err) {
    throw new Error(
      `Cannot read the recorded state after move ${moveNumber}: ${(err as Error).message}`
    );
  }
}

function getStacksInfo(state: GameState): string {
  const stacks: string[] = [];
  for (const [key, stack] of state.board.stacks.entries()) {
    stacks.push(`${key}:p${stack.controllingPlayer}h${stack.stackHeight}`);
  }
  return stacks.sort().join(', ');
}

function getPlayerInfo(state: GameState): string {
  return state.players
    .map((p) => `p${p.playerNumber}(elim=${p.eliminatedRings},terr=${p.territorySpaces})`)
    .join(', ');
}

function getCollapsedSpaces(state: GameState): string {
  return [...state.board.collapsedSpaces.keys()].sort().join(', ') || 'none';
}

function printState(title: string, state: GameState, withStacks = true): void {
  console.log(`\n  ${title}:`);
  console.log(
    `    Phase: ${state.currentPhase}, Player: ${state.currentPlayer}, Status: ${state.gameStatus}`
  );
  console.log(`    Players: ${getPlayerInfo(state)}`);
  console.log(`    Collapsed: ${getCollapsedSpaces(state)}`);
  if (withStacks) console.log(`    Stacks: ${getStacksInfo(state)}`);
}

/** Prints the comparison and returns whether the two positions match. */
function compareStates(ts: GameState, python: GameState): boolean {
  const tsHash = fingerprintGameState(ts);
  const pyHash = fingerprintGameState(python);
  if (tsHash === pyHash) {
    console.log(`\n  ✓ States match (hash: ${tsHash})`);
    return true;
  }

  console.log(`\n  *** DIVERGENCE DETECTED ***`);
  console.log(`    TS hash:     ${tsHash}`);
  console.log(`    Python hash: ${pyHash}`);

  if (ts.currentPhase !== python.currentPhase) {
    console.log(`    Phase mismatch: TS=${ts.currentPhase}, Python=${python.currentPhase}`);
  }
  if (ts.currentPlayer !== python.currentPlayer) {
    console.log(`    Player mismatch: TS=${ts.currentPlayer}, Python=${python.currentPlayer}`);
  }

  for (const [key, py] of python.board.stacks.entries()) {
    const own = ts.board.stacks.get(key);
    if (!own) {
      console.log(
        `    Missing in TS: stack at ${key} (p${py.controllingPlayer} h${py.stackHeight})`
      );
    } else if (
      own.controllingPlayer !== py.controllingPlayer ||
      own.stackHeight !== py.stackHeight
    ) {
      console.log(
        `    Differs at ${key}: TS=(p${own.controllingPlayer} h${own.stackHeight}), Py=(p${py.controllingPlayer} h${py.stackHeight})`
      );
    }
  }
  for (const [key, own] of ts.board.stacks.entries()) {
    if (!python.board.stacks.has(key)) {
      console.log(
        `    Extra in TS: stack at ${key} (p${own.controllingPlayer} h${own.stackHeight})`
      );
    }
  }
  return false;
}

async function debugGame(dbPath: string, gameId: string, limit: number): Promise<number> {
  if (!fs.existsSync(dbPath)) throw new Error(`Database not found: ${dbPath}`);

  const service = new SelfPlayGameService();
  const db = new Database(dbPath, { readonly: true, fileMustExist: true });
  try {
    checkTables(db, dbPath);
    const game = service.getGame(dbPath, gameId);
    if (!game) throw new Error(`Game ${gameId} not found in ${dbPath}`);
    if (!game.initialState) throw new Error(`Game ${gameId} has no initial state in ${dbPath}`);

    console.log(`\n=== Debugging parity for game ${gameId} ===\n`);
    console.log(`Loaded ${game.moves.length} moves from Python DB\n`);

    const engine = new CanonicalReplayEngine({
      gameId,
      boardType: game.boardType as BoardType,
      numPlayers: game.numPlayers,
      initialState: game.initialState,
      // Without this the engine skips over a phase whose step was not recorded.
      strictReplay: true,
    });

    const initialState = engine.getState();
    console.log('Initial state:');
    console.log(`  Phase: ${initialState.currentPhase}, Player: ${initialState.currentPlayer}`);
    console.log(`  Stacks: ${getStacksInfo(initialState)}`);
    console.log();

    const shown = game.moves.slice(0, limit);
    let failed = false;
    let notRecorded = 0;
    for (const [k, record] of shown.entries()) {
      const move = buildCanonicalMoveFromSelfPlayRecord(record, k + 1);

      console.log(`\n--- Move k=${k}: ${move.type} by p${move.player} ---`);
      // The built move always has a target, so print the recorded one. For a move
      // without a target, such as no_line_action, Python records (0,0).
      const recorded = (record.move ?? {}) as Partial<Move>;
      if (recorded.from) console.log(`  From: (${positionToString(recorded.from)})`);
      if (recorded.to) console.log(`  To: (${positionToString(recorded.to)})`);

      const before = engine.getState();
      printState('TS BEFORE', before, false);

      const result = await engine.applyMove(move);
      if (!result.success) {
        console.error(
          `  ERROR applying move k=${k} (${move.type} by p${move.player}): ${result.error}`
        );
        if (
          before.gameStatus === 'active' &&
          !isLegacyMoveType(move.type) &&
          !isMoveValidInPhase(move.type, before.currentPhase)
        ) {
          console.error(
            `  At move k=${k}, p${before.currentPlayer} is still in ${before.currentPhase}. The recording needs one of these moves here: ` +
              `${VALID_MOVES_BY_PHASE[before.currentPhase].join(', ')}.`
          );
          console.error('  No step was filled in. The replay stops here.');
        }
        failed = true;
        break;
      }
      printState('TS AFTER', result.state);

      const python = loadPythonStateAfterMove(db, gameId, record.moveNumber);
      if (python) {
        printState('PYTHON state_after', python);
        if (!compareStates(result.state, python)) failed = true;
      } else {
        notRecorded += 1;
        console.log('\n  PYTHON state_after: not recorded, so nothing to compare');
      }
    }

    console.log();
    if (notRecorded > 0) {
      console.log(`Not compared: ${notRecorded} moves without a recorded state after the move.`);
    }
    if (shown.length < game.moves.length) {
      console.log(
        `Only the first ${shown.length} of ${game.moves.length} moves were requested. Use --moves to see more.`
      );
    }
    console.log('\n=== Done ===\n');
    return failed ? 1 : 0;
  } finally {
    db.close();
    service.closeAll();
  }
}

/** Runs the script and returns its exit code. */
export async function main(argv: string[] = process.argv.slice(2)): Promise<number> {
  try {
    const { values } = parseArgs({
      args: argv,
      options: {
        db: { type: 'string' },
        game: { type: 'string' },
        moves: { type: 'string', default: '20' },
        help: { type: 'boolean', default: false },
      },
    });
    if (values.help) {
      console.log(USAGE);
      return 0;
    }
    if (!values.db || !values.game) throw new Error('Both --db and --game are needed (see --help)');
    const limit = Number(values.moves);
    if (!Number.isSafeInteger(limit) || limit < 1) {
      throw new Error('--moves needs a whole number above 0');
    }
    return await debugGame(path.resolve(values.db), values.game, limit);
  } catch (err) {
    console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
    return 2;
  }
}

if (require.main === module) {
  void main().then((code) => {
    process.exitCode = code;
  });
}
