/**
 * node --import tsx scripts/verify-search-pair.ts OPENINGS.json PAIR.json
 * Independent strict rules check for the files scored by qualify_search.py.
 * No model, database or service is required. Python verifies plan identities,
 * clocks and search work separately. An intact replay does not qualify a pair.
 */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { hashGameState, legacyFingerprintGameState } from '../src/shared/engine/core';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import type { Move, GameResult } from '../src/shared/types/game';

type Recorded = Move & { phase?: string };
type Arm = 'candidate' | 'incumbent';
interface Opening {
  seed: number;
  moves: Recorded[];
  fingerprints?: string[];
}
interface Step {
  seat: number;
  arm: Arm;
  legal: number;
  phase: string;
  move: Recorded;
  hash: string;
}
interface Leg {
  candidate_seat: number;
  seed: number;
  opening: string;
  plan: string;
  steps: Step[];
  error: string | null;
  outcome: Arm | 'draw';
  winner: number | null;
  hash: string;
}
interface Pair {
  plan: {
    board: 'hex8' | 'square8';
    swap: boolean;
    players: number;
    format: number;
    turn_protocol?: string;
  };
  index: number;
  legs: Leg[];
}

// An action in a replay can be compulsory bookkeeping. Count choices at
// each decision point, without multiplying possible paths through a turn.
// Only attribute complete games with fixed seats to the two search arms.
function describePlay(steps: Step[], options: number[]) {
  const byPhase: Record<string, number> = {};
  const totals = { candidate: { turns: 0, decisions: 0 }, incumbent: { turns: 0, decisions: 0 } };
  const choices: number[] = [];
  let noActions = 0;
  let inTurn = 0;
  let maxChoicesInTurn = 0;
  steps.forEach(({ arm, phase, move, seat }, index) => {
    if (seat !== steps[index - 1]?.seat) {
      assert.equal(phase, 'ring_placement', 'turn start');
      totals[arm].turns++;
      inTurn = 0;
    }
    const count = options[index];
    assert(count !== undefined, 'missing legal choices');
    if (move.type.startsWith('no_')) {
      assert(count <= 1, 'no-action with alternatives');
      noActions++;
    }
    if (count <= 1) return;
    choices.push(count);
    totals[arm].decisions++;
    byPhase[phase] = (byPhase[phase] ?? 0) + 1;
    maxChoicesInTurn = Math.max(maxChoicesInTurn, ++inTurn);
  });
  choices.sort((a, b) => a - b);
  const mid = Math.floor(choices.length / 2);
  return {
    turns: totals.candidate.turns + totals.incumbent.turns,
    decisions: choices.length,
    forced: steps.length - choices.length,
    noActions,
    byPhase,
    ...totals,
    maxChoicesInTurn,
    maxOptions: choices.at(-1) ?? null,
    medianOptions: choices.length
      ? (choices[mid] + choices[Math.floor((choices.length - 1) / 2)]) / 2
      : null,
  };
}

interface ArchiveRead {
  format: 'legacy-v1';
  observeOrderedState?: (key: string) => void;
}

async function replayLeg(
  pair: Pair,
  opening: Opening,
  leg: Leg,
  initial: number,
  archive?: ArchiveRead
) {
  // A receipt must never be able to select weaker verification for itself.
  const fingerprint = archive?.format === 'legacy-v1' ? legacyFingerprintGameState : hashGameState;
  assert.equal(leg.candidate_seat, initial, 'candidate seat order');
  assert.equal(leg.error, null, 'failed leg');
  assert.equal(leg.seed, opening.seed, 'opening seed');
  assert(leg.steps.length > 0, 'empty continuation');
  const config = {
    boardType: pair.plan.board,
    numPlayers: 2,
    strictReplay: true,
    gameId: 'search-replay-' + initial,
  };
  const base = new CanonicalReplayEngine(config).getState();
  const engine = new CanonicalReplayEngine({
    ...config,
    initialState: {
      ...base,
      rulesOptions: {
        swapRuleEnabled: pair.plan.swap,
        ...(pair.plan.format === 4 ? { turnProtocol: 'explicit-v2' as const } : {}),
      },
    },
  });
  const options: number[] = [];
  let candidate = initial;
  let count = 0;
  let victory: GameResult | undefined;
  async function apply(raw: Recorded, step?: Step) {
    const before = engine.getState();
    const where = 'action ' + ++count;
    const move: Move = {
      ...raw,
      id: String(count),
      timestamp: new Date(0),
      thinkTime: 0,
      to: raw.to ?? { x: 0, y: 0 },
      moveNumber: count,
    };
    assert.equal(before.gameStatus, 'active', where + ' after finish');
    assert.equal(move.player, before.currentPlayer, where + ' actor');
    if (raw.phase != null) assert.equal(raw.phase, before.currentPhase, where + ' recorded phase');
    if (raw.moveNumber != null) assert.equal(raw.moveNumber, count, where + ' sequence');
    const legal = getValidMoves(before);
    if (step) {
      assert.equal(step.seat, before.currentPlayer, where + ' seat');
      assert.equal(step.phase, before.currentPhase, where + ' phase');
      assert.equal(
        step.arm,
        candidate === step.seat ? 'candidate' : 'incumbent',
        where + ' opponent'
      );
      assert.equal(step.legal, Math.max(1, legal.length), where + ' legal count');
    } else {
      assert.notEqual(move.type, 'swap_sides', where + ' fixed swap');
    }
    // Rule-required bookkeeping can have no interactive candidates.
    const identities = legal.map(moveMatchKey);
    if (step) options.push(new Set(identities).size);
    if (legal.length) {
      const key = moveMatchKey(move);
      assert.equal(identities.filter((id) => id === key).length, 1, where + ' legal identity');
    }
    const result = await engine.applyMove(move);
    assert(result.success, where + ' rejected ' + String(result.error));
    if (move.type === 'swap_sides') candidate = 3 - candidate;
    archive?.observeOrderedState?.(hashGameState(engine.getState()));
    if (step) assert.equal(fingerprint(engine.getState()), step.hash, where + ' state');
    victory = result.victoryResult;
  }
  for (const move of opening.moves) {
    await apply(move);
    if (pair.plan.format === 4) {
      const actual = createHash('sha256')
        .update(fingerprint(engine.getState()))
        .digest('hex')
        .slice(0, 16);
      assert.equal(opening.fingerprints?.[count - 1], actual, 'action ' + count + ' fingerprint');
    }
  }
  const fullTurns = engine.getState().currentPhase === 'ring_placement' && !pair.plan.swap;
  for (const step of leg.steps) await apply(step.move, step);
  const terminal = engine.getState();
  assert(victory, 'missing terminal result');
  assert.equal(fingerprint(terminal), leg.hash, 'terminal hash');
  assert.equal(victory.winner ?? null, leg.winner, 'terminal winner');
  const outcome =
    leg.winner === null ? 'draw' : candidate === leg.winner ? 'candidate' : 'incumbent';
  assert.equal(outcome, leg.outcome, 'terminal opponent identity');
  return {
    candidateSeat: initial,
    actions: count,
    play: !opening.moves.length && !pair.plan.swap ? describePlay(leg.steps, options) : null,
    ...(pair.plan.format === 4 && fullTurns
      ? { continuation: describePlay(leg.steps, options) }
      : {}),
    statesCompared: leg.steps.length,
    winner: leg.winner,
    outcome,
    reason: victory.reason,
  };
}

export async function verifyPair(openings: Opening[], pair: Pair, archive?: ArchiveRead) {
  const { plan, index, legs } = pair;
  assert([2, 3, 4].includes(plan.format), 'manifest format');
  assert.equal(plan.turn_protocol, plan.format === 4 ? 'explicit-v2' : undefined, 'turn protocol');
  assert.equal(plan.players, 2);
  assert.equal(typeof plan.swap, 'boolean');
  assert(plan.board === 'hex8' || plan.board === 'square8', 'unexpected board');
  assert(Number.isInteger(index) && index >= 0 && index < openings.length, 'opening index');
  assert.equal(legs.length, 2, 'both legs required');
  const opening = openings[index];
  assert(opening, 'missing opening');
  if (plan.format === 4) {
    assert(
      Array.isArray(opening.fingerprints) && opening.fingerprints.length === opening.moves.length,
      'opening fingerprints'
    );
  } else {
    assert.equal(opening.fingerprints, undefined, 'turn protocol');
  }
  const [first, second] = legs;
  assert(first && second, 'missing leg');
  assert(first.plan && first.plan === second.plan, 'mixed plans');
  assert(first.opening && first.opening === second.opening, 'mixed openings');
  const seat = index % 2 === 0 ? 1 : 2;
  return {
    board: plan.board,
    index,
    openingLength: opening.moves.length,
    legs: [
      await replayLeg(pair, opening, first, seat, archive),
      await replayLeg(pair, opening, second, 3 - seat, archive),
    ],
    check: 'TypeScript rules replay only',
    promotion: false,
  };
}

if (require.main === module) {
  const read = (filename: string) => {
    const bytes = readFileSync(filename);
    return {
      data: JSON.parse(bytes.toString('utf8')),
      sha256: createHash('sha256').update(bytes).digest('hex'),
    };
  };
  const [, , openingsFile, pairFile] = process.argv;
  assert(openingsFile && pairFile, 'expected openings and pair filenames');
  const openings = read(openingsFile);
  const pair = read(pairFile);
  verifyPair(openings.data, pair.data).then(
    (report) =>
      process.stdout.write(
        JSON.stringify(
          { ...report, openingsSha256: openings.sha256, pairSha256: pair.sha256 },
          null,
          2
        ) + '\n'
      ),
    (err) => {
      console.error(err);
      process.exitCode = 1;
    }
  );
}
