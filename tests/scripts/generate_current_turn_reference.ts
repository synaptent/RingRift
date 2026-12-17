/** The historic v1/v2 examples target the old action adapter. Replay their raw
 * inputs separately through processTurn and retain both sets of evidence.
 * Run with node --import tsx tests/scripts/generate_current_turn_reference.ts.
 */
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { computeProgressSnapshot, hashGameState } from '../../src/shared/engine/core';
import { deserializeGameState, type ContractTestVector } from '../../src/shared/engine/contracts';
import { positionToString } from '../../src/shared/types/game';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState as SharedGameState, Move } from '../../src/shared/types/game';

const root = join(__dirname, '..', 'fixtures', 'rules-parity');
export const currentReference = join(root, 'turn-orchestrator.json');

export function hydrateGameState(state: any): SharedGameState {
  const hydrated = { ...state };

  if (hydrated.board) {
    hydrated.board = { ...hydrated.board };

    // Hydrate stacks
    if (Array.isArray(hydrated.board.stacks)) {
      hydrated.board.stacks = new Map(hydrated.board.stacks);
    } else if (typeof hydrated.board.stacks === 'object' && hydrated.board.stacks !== null) {
      hydrated.board.stacks = new Map(Object.entries(hydrated.board.stacks));
    }

    // Hydrate markers
    if (Array.isArray(hydrated.board.markers)) {
      hydrated.board.markers = new Map(hydrated.board.markers);
    } else if (typeof hydrated.board.markers === 'object' && hydrated.board.markers !== null) {
      hydrated.board.markers = new Map(Object.entries(hydrated.board.markers));
    }

    // Hydrate collapsedSpaces
    // Note: In some versions this might be a Set or a Map.
    // The codebase seems to use Map<string, boolean> or Set<string>.
    // initialState.ts uses new Map().
    if (Array.isArray(hydrated.board.collapsedSpaces)) {
      // If it's an array of strings, it might be a Set serialization or Map entries
      if (
        hydrated.board.collapsedSpaces.length > 0 &&
        typeof hydrated.board.collapsedSpaces[0] === 'string'
      ) {
        // Assume it's a list of keys for a Set, but we need a Map based on initialState.ts
        // Actually, let's check if it's [[key, val]] or [key, key]
        hydrated.board.collapsedSpaces = new Map(
          hydrated.board.collapsedSpaces.map((k: string) => [k, true])
        );
      } else {
        hydrated.board.collapsedSpaces = new Map(hydrated.board.collapsedSpaces);
      }
    } else if (
      typeof hydrated.board.collapsedSpaces === 'object' &&
      hydrated.board.collapsedSpaces !== null
    ) {
      hydrated.board.collapsedSpaces = new Map(Object.entries(hydrated.board.collapsedSpaces));
    }

    // Hydrate territories
    if (Array.isArray(hydrated.board.territories)) {
      hydrated.board.territories = new Map(hydrated.board.territories);
    } else if (
      typeof hydrated.board.territories === 'object' &&
      hydrated.board.territories !== null
    ) {
      hydrated.board.territories = new Map(Object.entries(hydrated.board.territories));
    }
  }

  // Hydrate dates if needed
  if (typeof hydrated.createdAt === 'string') hydrated.createdAt = new Date(hydrated.createdAt);
  if (typeof hydrated.lastMoveAt === 'string') hydrated.lastMoveAt = new Date(hydrated.lastMoveAt);

  return hydrated as SharedGameState;
}

interface Step {
  move: Move;
  skip?: boolean;
}

function replay(initial: SharedGameState, steps: Step[]) {
  let state = initial;
  return steps.map((step) => {
    if (step.skip) throw new Error('Skipped step has no current parity evidence');
    const move = { ...step.move, timestamp: new Date(step.move.timestamp) };
    let result: ReturnType<typeof processTurn>;
    try {
      result = processTurn(state, move);
    } catch (error) {
      // Never record an internal failure as an ordinary rules rejection.
      if (!(error instanceof Error)) throw error;
      if (error.message.startsWith('[LegacyMoveType]'))
        return { tsValid: false, rejection: 'legacy' };
      if (error.message.startsWith('[FSM] Invalid move:'))
        return { tsValid: false, rejection: 'illegal' };
      throw error;
    }
    state = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
    return {
      tsValid: true,
      tsNext: {
        currentPlayer: state.currentPlayer,
        currentPhase: state.currentPhase,
        gameStatus: state.gameStatus,
        stateHash: hashGameState(state),
        winner: state.winner ?? null,
        mustMove: state.mustMoveFromStackKey ?? null,
        chain: state.chainCapturePosition ? positionToString(state.chainCapturePosition) : null,
        linePayment: state.pendingLineRewardElimination ?? false,
        S: computeProgressSnapshot(state).S,
      },
    };
  });
}

export function currentTurnReference() {
  const reference: Record<string, { sha256: string; steps: ReturnType<typeof replay> }> = {};
  for (const version of ['v1', 'v2']) {
    const dir = join(root, version);
    for (const name of readdirSync(dir).sort()) {
      if (!/^(state_action|trace)\..*\.json$/.test(name)) continue;
      const raw = readFileSync(join(dir, name), 'utf8');
      const record = JSON.parse(raw);
      const steps = replay(
        hydrateGameState(record.initialState ?? record.state),
        record.steps ?? [record]
      );
      reference[version + '/' + name] = {
        sha256: createHash('sha256').update(raw).digest('hex'),
        steps,
      };
    }
  }
  // The legacy inputs are mostly negative examples under the current rules.
  // Include every single-action v2 decision, including nonterminal payments.
  const dir = join(root, '..', 'contract-vectors', 'v2');
  const contracts: Record<
    string,
    { sha256: string; actions: Record<string, ReturnType<typeof replay>[number]> }
  > = {};
  for (const name of readdirSync(dir).sort()) {
    if (!name.endsWith('.vectors.json')) continue;
    const raw = readFileSync(join(dir, name), 'utf8');
    const actions: Record<string, ReturnType<typeof replay>[number]> = {};
    for (const v of JSON.parse(raw).vectors as ContractTestVector[]) {
      if (!v.input.move) continue;
      const move = { ...v.input.move, timestamp: new Date(v.input.move.timestamp) } as Move;
      const [decision] = replay(deserializeGameState(v.input.state), [{ move }]);
      if (!decision.tsValid || v.id in actions)
        throw new Error('Invalid or duplicate action ' + v.id);
      actions[v.id] = decision;
    }
    contracts[name] = { sha256: createHash('sha256').update(raw).digest('hex'), actions };
  }
  return { historical: reference, contracts };
}

if (require.main === module) {
  const output = JSON.stringify(currentTurnReference(), null, 2) + '\n';
  const args = process.argv.slice(2);
  if (!args.length) writeFileSync(currentReference, output);
  else if (args.length !== 1 || args[0] !== '--check')
    throw new Error('Expected no flags or --check');
  else if (readFileSync(currentReference, 'utf8') !== output)
    throw new Error('Current turn evidence has changed');
}
