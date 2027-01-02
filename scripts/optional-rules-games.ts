/**
 * The TypeScript half of ai-service/scripts/check_optional_rules_parity.py, which starts it.
 *
 * Plays random games with per-game rule options in the shared engine and prints one JSON line per
 * game: the moves and, after each move, what the Python engine has to reach as well.
 *
 * Reads the games to play as JSON lines from stdin:
 * {"board":"square8","players":2,"seed":1,"rules":{...},"maxMoves":600,"leave":0}
 * `rules` can be "standard", "classic", "sudden-death" or a level: those of a new game (standardRules.ts).
 * With --rules-only it prints these rules and plays nothing.
 * `loseRing` is how often a player places a single ring, or loses it on a marker, if possible.
 * `leave` is the chance per move that somebody leaves (needs departureProtocol play-on-v1).
 */
import { createHash } from 'node:crypto';
import { createInterface } from 'node:readline';
import type { BoardType, GameState, Move, Player, RulesOptions } from '../src/shared/types/game';
import { positionToString } from '../src/shared/types/game';
import { fingerprintGameState } from '../src/shared/engine/core';
import { createInitialGameState } from '../src/shared/engine/initialState';
import { pointsOf } from '../src/shared/engine/multiplierScoring';
import { getValidMoves, processTurn } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { shouldOfferSwapSides } from '../src/shared/engine/swapSidesHelpers';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';

interface Plan {
  board: BoardType;
  players: number;
  seed: number;
  rules: RulesOptions;
  /** Options on top of the standard rules. */
  extra?: RulesOptions;
  maxMoves: number;
  leave: number;
  loseRing?: number;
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
  const start = createInitialGameState('g', plan.board, players, time, false, 1, plan.rules);
  const engine = new CanonicalReplayEngine({
    strictReplay: true,
    gameId: 'g',
    boardType: plan.board,
    numPlayers: plan.players,
    initialState: { ...start, gameStatus: 'active' },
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
    if (plan.loseRing && random() < plan.loseRing) {
      const losing = moves.filter(
        (m) =>
          (m.type === 'place_ring' && (m.placementCount ?? 1) === 1) ||
          (m.type === 'move_stack' && state.board.markers.has(positionToString(m.to)))
      );
      if (losing.length) move = pick(losing);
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
  return { ...plan, reason: reason ?? null, steps };
}

/** A path in a variable: checkouts from before the standard rules do not have the file. */
async function rulesOf(plan: Plan & { rules: RulesOptions | string }): Promise<RulesOptions> {
  if (typeof plan.rules !== 'string') return plan.rules;
  const file = '../src/shared/engine/standardRules';
  const { rulesForNewGame } = await import(file);
  const choices: Record<string, object> = {
    standard: {},
    classic: { classic: true },
    'sudden-death': { claim: 'last-stack' },
  };
  const choice = choices[plan.rules] ?? { level: plan.rules };
  return { ...rulesForNewGame(plan.board, plan.players, choice), ...plan.extra };
}

async function main(): Promise<void> {
  const listMoves = process.argv.includes('--list-moves');
  const rulesOnly = process.argv.includes('--rules-only');
  for await (const line of createInterface({ input: process.stdin })) {
    if (!line.trim()) continue;
    const plan = JSON.parse(line);
    const rules = await rulesOf(plan);
    const answer = rulesOnly ? rules : await play({ ...plan, rules }, listMoves);
    process.stdout.write(JSON.stringify(answer) + '\n');
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
