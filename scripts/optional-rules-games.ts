/**
 * The TypeScript half of ai-service/scripts/check_optional_rules_parity.py, which starts it.
 *
 * Plays random games with per-game rule options in the shared engine and prints one JSON line per
 * game: the moves and, after each move, what the Python engine has to reach as well.
 *
 * Reads the games to play as JSON lines from stdin:
 * {"board":"square8","players":2,"seed":1,"rules":{...},"maxMoves":600,"leave":0}
 * `rules` can be "standard": those of a new game (standardRules.ts).
 * `leave` is the chance per move that somebody leaves (needs departureProtocol play-on-v1).
 * `crowded` starts on a nearly full board with few rings, where turns without a real move are
 * common (RR-CANON-R174); the game then has that position as `start`.
 */
import { createHash } from 'node:crypto';
import { createInterface } from 'node:readline';
import {
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type Player,
  type RulesOptions,
} from '../src/shared/types/game';
import { evaluateVictory } from '../src/shared/engine/aggregates/VictoryAggregate';
import { serializeGameState } from '../src/shared/engine/contracts/serialization';
import { fingerprintGameState } from '../src/shared/engine/core';
import { createInitialGameState } from '../src/shared/engine/initialState';
import { pointsOf } from '../src/shared/engine/multiplierScoring';
import { getValidMoves, processTurn } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { shouldOfferSwapSides } from '../src/shared/engine/swapSidesHelpers';
import { isValidPosition } from '../src/shared/engine/validators/utils';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';

interface Plan {
  board: BoardType;
  players: number;
  seed: number;
  rules: RulesOptions;
  maxMoves: number;
  leave: number;
  crowded?: boolean;
}

const NOTHING_TO_CHOOSE: Partial<Record<string, Move['type']>> = {
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

const digest = (text: string) => createHash('sha1').update(text).digest('hex').slice(0, 16);

/** As in scripts/compare-allowed-moves.ts: everything a player chooses, and what it costs. */
function choice(move: Move): string {
  const paid = move.type === 'eliminate_rings_from_stack';
  const cost = paid ? JSON.stringify([move.eliminatedRings ?? null, move.eliminationContext]) : '';
  return `${move.type} ${moveMatchKey(move)}${cost}`;
}

function allowed(state: GameState): Move[] {
  const moves = getValidMoves(state);
  if (shouldOfferSwapSides(state)) moves.push({ type: 'swap_sides', player: 2 } as Move);
  const nothing = NOTHING_TO_CHOOSE[state.currentPhase];
  if (!moves.length && nothing) moves.push({ type: nothing, player: state.currentPlayer } as Move);
  return moves;
}

/** What a position shows, in the order of `position` in the Python half. */
function position(state: GameState) {
  return {
    phase: state.currentPhase,
    player: state.currentPlayer,
    status: state.gameStatus,
    winner: state.winner ?? null,
    points: pointsOf(state),
    ringsAtTurnStart: state.turnPoints?.ringsAtTurnStart ?? null,
    ...(state.quietTurns && { quietTurns: state.quietTurns }),
    eliminated: state.players.map((p) => p.eliminatedRings),
    hash: digest(fingerprintGameState(state)),
  };
}

/** Deterministic numbers in [0, 1) (mulberry32). */
function numbers(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Closes the board but for a few squares, with some markers and stacks, and leaves few rings in hand. */
function crowd(state: GameState, random: () => number): GameState {
  const { board, players } = state;
  const seat = () => 1 + Math.floor(random() * players.length);
  const cells = [];
  for (let x = -board.size; x <= board.size; x++)
    for (let y = -board.size; y <= board.size; y++) {
      const cell = board.type.startsWith('square') ? { x, y } : { x, y, z: -x - y };
      if (isValidPosition(cell, board.type, board.size)) cells.push(cell);
    }
  const middle = cells[Math.floor(random() * cells.length)];
  let owner = 0;
  for (const cell of cells) {
    const key = positionToString(cell);
    const near = Math.abs(cell.x - middle.x) <= 1 && Math.abs(cell.y - middle.y) <= 1;
    if (random() > (near ? 0.6 : 2 / cells.length)) {
      board.collapsedSpaces.set(key, 1 + (owner++ % players.length));
    } else if (random() < 0.5) {
      board.markers.set(key, { player: seat(), position: cell, type: 'regular' });
    } else if (random() < 0.3) {
      const [top, below] = [seat(), seat()];
      board.stacks.set(key, {
        position: cell,
        rings: [top, below],
        stackHeight: 2,
        capHeight: top === below ? 2 : 1,
        controllingPlayer: top,
      });
    }
  }
  const owned = [...board.collapsedSpaces.values()];
  return {
    ...state,
    players: players.map((p) => ({
      ...p,
      ringsInHand: 1 + Math.floor(random() * 4),
      territorySpaces: owned.filter((player) => player === p.playerNumber).length,
    })),
  };
}

/** Such a game would have ended before; on a bare board even without a player to break the tie. */
function alreadyOver(state: GameState): boolean {
  try {
    return evaluateVictory(state).isGameOver;
  } catch {
    return true;
  }
}

async function play(plan: Plan, listMoves: boolean) {
  const random = numbers(plan.seed);
  const pick = <T>(from: T[]): T => from[Math.floor(random() * from.length)];
  // Plain random play removes few rings. Some games look for moves that remove rings or win land.
  const eager = pick([0, 0.3, 0.6]);
  const players = Array.from({ length: plan.players }, (_, i) => ({
    id: `p${i + 1}`,
    username: `AI ${i + 1}`,
    type: 'ai',
    playerNumber: i + 1,
  })) as unknown as Player[];
  const time = { initialTime: 600, increment: 0, type: 'blitz' as const };
  const newGame = () =>
    createInitialGameState('g', plan.board, players, time, false, 1, plan.rules);
  let start: GameState = { ...newGame(), gameStatus: 'active' };
  if (plan.crowded)
    do start = { ...crowd(newGame(), random), gameStatus: 'active' };
    while (alreadyOver(start));
  const saved = plan.crowded && { start: serializeGameState(start) };
  const engine = new CanonicalReplayEngine({
    strictReplay: true,
    gameId: 'g',
    boardType: plan.board,
    numPlayers: plan.players,
    initialState: start,
  });
  const steps: unknown[] = [];
  let reason: string | undefined;
  while (steps.length < plan.maxMoves && engine.getState().gameStatus === 'active') {
    const state = engine.getState() as GameState;
    const moves = allowed(state);
    const keys = moves.map(choice).sort();
    let move = pick(moves);
    const gain = (m: Move) => {
      const next = processTurn(state, m).nextState;
      const own = next.players[m.player - 1];
      return own.eliminatedRings * 2 + own.territorySpaces + (next.winner === m.player ? 100 : 0);
    };
    if (moves.length > 1 && random() < eager) {
      const sample = Array.from({ length: 6 }, () => pick(moves)).filter(
        (m) => m.type !== 'swap_sides'
      );
      if (sample.length)
        move = sample.map((m) => [gain(m), m] as const).sort((a, b) => b[0] - a[0])[0][1];
    }
    move = { ...move, to: move.to ?? { x: 0, y: 0 }, moveNumber: state.moveHistory.length + 1 };
    if (random() < plan.leave) {
      const seat = 1 + Math.floor(random() * plan.players);
      const leaving = { type: 'resign', player: seat, to: { x: 0, y: 0 } } as Move;
      leaving.moveNumber = move.moveNumber;
      try {
        processTurn(state, { ...leaving, timestamp: new Date(0) });
        move = leaving;
      } catch {
        // This seat cannot leave now.
      }
    }
    const { id: _id, timestamp: _timestamp, thinkTime: _thinkTime, ...played } = move;
    const result = await engine.applyMove({
      ...move,
      id: String(move.moveNumber),
      timestamp: new Date(0),
      thinkTime: 0,
    });
    if (!result.success) throw new Error(`${JSON.stringify(plan)}: ${result.error}`);
    reason = result.victoryResult?.reason;
    steps.push({
      move: played,
      moves: listMoves ? keys : digest(keys.join('\n')),
      after: position(engine.getState() as GameState),
    });
  }
  return { ...plan, ...saved, reason: reason ?? null, steps };
}

/** A path in a variable: checkouts from before the standard rules do not have the file. */
async function rulesOf(plan: Plan & { rules: RulesOptions | 'standard' }): Promise<RulesOptions> {
  if (plan.rules !== 'standard') return plan.rules;
  const file = '../src/shared/engine/standardRules';
  const { rulesForNewGame } = await import(file);
  return rulesForNewGame(plan.board, plan.players);
}

async function main(): Promise<void> {
  const listMoves = process.argv.includes('--list-moves');
  for await (const line of createInterface({ input: process.stdin })) {
    if (!line.trim()) continue;
    const plan = JSON.parse(line);
    const game = await play({ ...plan, rules: await rulesOf(plan) }, listMoves);
    process.stdout.write(JSON.stringify(game) + '\n');
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
