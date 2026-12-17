/** NODE_ENV=test node --import tsx scripts/verify-tactical-choices.ts GAMES.json PROBLEMS.json */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import type { BoardType, Move } from '../src/shared/types/game';
import { digest } from '../tests/utils/pythonBoardDigest';

interface Game {
  turnProtocol?: 'explicit-v2';
  board: BoardType;
  seed: number;
  players: number;
  moves: Move[];
}

interface Problem {
  board: BoardType;
  seed: number;
  before: number;
  actor: number;
  phase: string;
  board_hash: string;
  wins: number[];
  lines: {
    path: Move[];
    winner: number | null;
    board_hash: string;
    phase: string;
    player: number;
    status: string;
  }[];
}

const hash = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const keys = (moves: Move[]) => Array.from(new Set(moves.map(moveMatchKey))).sort();

async function verify(game: Game, problem: Problem) {
  const { before, actor, lines } = problem;
  assert(
    game.players === 2 && Number.isInteger(before) && before >= 0 && before < game.moves.length
  );
  const roots = lines.map((line) => line.path[0]);
  const choices = keys(roots);
  assert(lines.length >= 2 && choices.length === lines.length, 'Duplicate or missing choices');
  const wins: number[] = [];
  for (const [index, line] of lines.entries()) {
    assert(line.path.length > 0 && line.path.length <= 64);
    const config = {
      gameId: 'tactics-' + game.board + '-' + game.seed + '-' + index,
      boardType: game.board,
      numPlayers: 2,
      strictReplay: true,
    };
    if (game.turnProtocol !== undefined) assert.equal(game.turnProtocol, 'explicit-v2');
    const initialState = game.turnProtocol
      ? {
          ...new CanonicalReplayEngine(config).getState(),
          rulesOptions: { turnProtocol: game.turnProtocol },
        }
      : undefined;
    const reader = new CanonicalReplayEngine({ ...config, initialState });
    const moves = game.moves.slice(0, before).concat(line.path);
    for (const [i, move] of moves.entries()) {
      assert.equal(move.moveNumber, i + 1);
      const state = reader.getState();
      assert.equal(state.gameStatus, 'active');
      if (i >= before) {
        assert.equal(state.currentPlayer, actor);
        assert.equal(move.player, actor);
        if (i === before) {
          assert.equal(digest(state), problem.board_hash);
          assert.equal(state.currentPhase, problem.phase);
        }
        const observed = keys(getValidMoves(state));
        // Empty interactive sets require a phase-specific host no-op.
        // Still replay the actual move below with strict validation enabled.
        if (observed.length === 0) {
          const forced: Record<string, string> = {
            ring_placement: 'no_placement_action',
            movement: 'no_movement_action',
            line_processing: 'no_line_action',
            territory_processing: 'no_territory_action',
          };
          assert(i > before && forced[state.currentPhase] === move.type, 'Invalid empty phase');
        } else
          assert.deepEqual(
            observed,
            i === before ? choices : [moveMatchKey(move)],
            game.board +
              ' ' +
              game.seed +
              ' choices at ' +
              (i + 1) +
              ' ' +
              JSON.stringify(observed).slice(0, 235)
          );
      }
      const result = await reader.applyMove({
        ...move,
        id: String(i + 1),
        timestamp: new Date(0),
        thinkTime: 0,
      });
      assert(result.success, 'Rejected action ' + (i + 1) + ' ' + result.error);
    }
    const final = reader.getState();
    assert.deepEqual(
      [
        final.gameStatus,
        final.currentPlayer,
        final.currentPhase,
        final.winner ?? null,
        digest(final),
      ],
      [line.status, line.player, line.phase, line.winner, line.board_hash]
    );
    assert(
      final.gameStatus === 'completed' ||
        (final.gameStatus === 'active' && final.currentPlayer !== actor)
    );
    if (final.gameStatus === 'completed' && final.winner === actor) wins.push(index);
  }
  assert(wins.length > 0 && wins.length < lines.length);
  assert.deepEqual(wins, problem.wins);
}

async function main() {
  assert.equal(process.env.NODE_ENV, 'test');
  assert.equal(process.argv.length, 4);
  const gamesFile = readFileSync(process.argv[2]);
  const challengesFile = readFileSync(process.argv[3]);
  const games: Game[] = JSON.parse(gamesFile.toString());
  const packet: { input_sha256: string; positions: Problem[] } = JSON.parse(
    challengesFile.toString()
  );
  assert.equal(hash(gamesFile), packet.input_sha256);
  assert.equal(games.length, 160);
  const used = new Set<string>();
  let lines = 0;
  for (const p of packet.positions) {
    const id = p.board + '/' + p.seed;
    assert(!used.has(id));
    used.add(id);
    const matching = games.filter((g) => g.seed === p.seed && g.board === p.board);
    assert.equal(matching.length, 1);
    await verify(matching[0], p);
    lines += p.lines.length;
  }
  assert(used.size > 0, 'No positions');
  process.stdout.write(
    JSON.stringify({ challenge_sha256: hash(challengesFile), positions: used.size, lines }) + '\n'
  );
}

void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
