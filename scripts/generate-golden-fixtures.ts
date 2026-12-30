#!/usr/bin/env ts-node
/**
 * Generate complete two-player fixtures with the canonical replay engine.
 *
 * npm run generate:golden -- --boards square8,hex8 --limit 2 --max-turns 100
 * Use --output <dir> to change the default tests/fixtures/golden-games directory.
 * A failed or capped game produces no fixture and makes the command exit 1.
 */

import * as fs from 'fs';
import * as path from 'path';
import { randomUUID } from 'node:crypto';
import { parseArgs } from 'node:util';
import { BOARD_CONFIGS, type BoardType, type GameState, type Move } from '../src/shared/types/game';
import {
  jsonlLineToGameRecord,
  moveToMoveRecord,
  type GameRecord,
} from '../src/shared/types/gameRecord';
import { fingerprintGameState } from '../src/shared/engine/core';
import { scorePosition } from '../src/shared/engine/finalScore';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { reconstructStateAtMove } from '../src/shared/engine/replayHelpers';
import { startsNextTurn } from '../src/shared/engine/turnStartLps';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import { SeededRNG } from '../src/shared/utils/rng';

function chooseMove(state: Readonly<GameState>, rng: SeededRNG): Move {
  const choices = getValidMoves(state);
  const moveNumber = state.moveHistory.length + 1;
  const fields = { moveNumber, timestamp: new Date(), thinkTime: 0 };
  if (choices.length) return { ...rng.choice(choices), ...fields };

  // As in optional-rules-games.ts, the host supplies the two empty
  // processing decisions. The engine supplies placement and movement passes.
  const phase = state.currentPhase;
  if (phase !== 'line_processing' && phase !== 'territory_processing') {
    throw new Error(`No legal action in ${phase} at move ${moveNumber}`);
  }
  return {
    ...fields,
    id: `empty-${moveNumber}`,
    player: state.currentPlayer,
    type: phase === 'line_processing' ? 'no_line_action' : 'no_territory_action',
    to: { x: 0, y: 0 },
  };
}

async function runGame(boardType: BoardType, maxTurns: number) {
  const gameId = randomUUID();
  const numPlayers = 2;
  const engine = new CanonicalReplayEngine({ gameId, boardType, numPlayers, strictReplay: true });
  const startedAt = new Date();
  const { rngSeed } = engine.getState();
  if (rngSeed === undefined) throw new Error('Missing initial game seed');
  const rng = new SeededRNG(rngSeed);
  let turns = 0;
  while (!engine.isGameOver()) {
    if (turns >= maxTurns) throw new Error(`Game still active after ${maxTurns} turns`);
    const move = chooseMove(engine.getState(), rng);
    const result = await engine.applyMove(move);
    if (!result.success) throw new Error(result.error ?? 'Move failed');
    if (startsNextTurn(engine.getState(), move)) turns++;
  }

  const state = engine.getState();
  const outcome = engine.getVictoryResult()?.reason;
  if (
    state.gameStatus !== 'completed' ||
    state.currentPhase !== 'game_over' ||
    (outcome !== 'ring_elimination' &&
      outcome !== 'territory_control' &&
      outcome !== 'last_player_standing' &&
      outcome !== 'draw')
  )
    throw new Error('Missing board result');

  const endedAt = new Date();
  const record: GameRecord = {
    id: gameId,
    boardType,
    numPlayers,
    isRated: false,
    rngSeed,
    players: state.players.map((p) => ({
      playerNumber: p.playerNumber,
      username: p.username,
      playerType: 'ai',
      aiType: 'random',
      aiDifficulty: 1,
    })),
    ...(state.winner !== undefined && { winner: state.winner }),
    outcome,
    finalScore: scorePosition(state),
    startedAt,
    endedAt,
    totalMoves: state.moveHistory.length,
    totalDurationMs: endedAt.getTime() - startedAt.getTime(),
    moves: state.moveHistory.map(moveToMoveRecord),
    metadata: {
      recordVersion: '1.0.0',
      createdAt: endedAt.toISOString(),
      source: 'self_play',
      eligibleForTraining: false,
      tags: ['golden', 'fsm-canonical', 'generated'],
    },
  };

  // Validate the actual bytes the golden test will read, including the
  // recorded reason and every seat's score, before creating any file.
  const content = JSON.stringify(record, null, 2);
  const replay = reconstructStateAtMove(jsonlLineToGameRecord(content), record.totalMoves);
  if (
    fingerprintGameState(replay) !== fingerprintGameState(state) ||
    replay.totalRingsEliminated !== state.totalRingsEliminated
  ) {
    throw new Error('Generated fixture changed during replay');
  }
  return { record, content };
}

function categoryFor({ moves }: GameRecord): string {
  if (
    moves.some(
      (m) =>
        m.type === 'choose_territory_option' ||
        (m.type === 'eliminate_rings_from_stack' && m.eliminationContext === 'territory')
    )
  )
    return 'territory';
  if (moves.some((m) => m.type === 'process_line' || m.type === 'choose_line_option'))
    return 'line_formation';
  if (moves.some((m) => m.type === 'overtaking_capture' || m.type === 'continue_capture_segment'))
    return 'captures';
  return 'full_game';
}

function positive(value: string): number {
  const n = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(n) || n < 1)
    throw new Error('Expected a positive integer');
  return n;
}

export async function generateGoldenFixtures(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      limit: { type: 'string', default: '2' },
      output: { type: 'string', default: 'tests/fixtures/golden-games' },
      boards: { type: 'string', default: 'square8' },
      'max-turns': { type: 'string', default: '100' },
    },
  });
  const limit = positive(values.limit);
  const maxTurns = positive(values['max-turns']);
  const boards = values.boards.split(',').map((board) => board.trim());
  if (!boards.every((board): board is BoardType => Object.hasOwn(BOARD_CONFIGS, board)))
    throw new Error('Unknown board type');
  if (!values.output) throw new Error('Empty output path');
  const outputDir = path.resolve(values.output);
  let generated = 0;
  let failed = 0;
  for (const board of boards) {
    for (let i = 0; i < limit; i++) {
      try {
        const { record, content } = await runGame(board, maxTurns);
        const filename = `${categoryFor(record)}_${board}_${record.numPlayers}p_${record.id.slice(0, 8)}.json`;
        fs.mkdirSync(outputDir, { recursive: true });
        fs.writeFileSync(path.join(outputDir, filename), content, { flag: 'wx' });
        console.debug(`[generate] Wrote ${filename} (${record.totalMoves} moves)`);
        generated++;
      } catch (error) {
        console.error(`[generate] Failed ${board} game ${i + 1}`, error);
        failed++;
      }
    }
  }
  console.debug(`[generate] Generation complete: ${generated} games generated, ${failed} failed`);
  return failed ? 1 : 0;
}

if (require.main === module) {
  generateGoldenFixtures(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((error) => {
      console.error('[generate] Fatal error:', error);
      process.exitCode = 1;
    });
}
