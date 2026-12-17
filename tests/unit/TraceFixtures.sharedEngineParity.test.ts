import { readdirSync, readFileSync } from 'fs';
import { join } from 'path';

import { GameEngine } from '../../src/shared/engine/GameEngine';
import {
  computeProgressSnapshot,
  legacyFingerprintGameState as hashGameState,
} from '../../src/shared/engine/core';
import { moveToGameAction } from '../../src/shared/engine/moveActionAdapter';
import type { Move, GameState as SharedGameState, BoardType } from '../../src/shared/types/game';

import {
  hydrateGameState,
  currentReference,
  currentTurnReference,
} from '../scripts/generate_current_turn_reference';

it('binds every historical input to the current orchestrator decision and score', () => {
  const fresh = currentTurnReference();
  expect(Object.keys(fresh.historical).length).toBeGreaterThanOrEqual(38);
  expect(
    Object.values(fresh.contracts).flatMap((f) => Object.keys(f.actions)).length
  ).toBeGreaterThanOrEqual(159);
  expect(fresh).toEqual(JSON.parse(readFileSync(currentReference, 'utf8')));
});

interface TraceStepExpected {
  tsValid?: boolean;
  tsStateHash?: string;
  tsS?: number;
}

interface TraceStep {
  label?: string;
  move: Move;
  expected?: TraceStepExpected;
  stateHash?: string;
  sInvariant?: number;
}

interface TraceFixture {
  version: 'v1';
  boardType: BoardType;
  initialState: SharedGameState;
  steps: TraceStep[];
}

interface LoadedTraceFixture {
  name: string;
  fixture: TraceFixture;
}

function loadTraceFixtures(): LoadedTraceFixture[] {
  const fixturesDir = join(__dirname, '..', 'fixtures', 'rules-parity', 'v1');
  let entries: string[];
  try {
    entries = readdirSync(fixturesDir);
  } catch {
    return [];
  }
  return entries
    .filter((name) => name.startsWith('trace.') && name.endsWith('.json'))
    .map((name) => {
      const fullPath = join(fixturesDir, name);
      const raw = readFileSync(fullPath, 'utf8');
      const fixture = JSON.parse(raw) as TraceFixture;
      return { name, fixture };
    });
}

/**
 * Trace fixtures shared-engine self-consistency tests.
 *
 * These tests replay canonical trace fixtures through the shared GameEngine
 * and verify state hash parity at each step. All 9 fixtures pass:
 * - placement_and_movement, continue_capture, overtaking_capture
 * - process_line, choose_line_option (both variants), eliminate_stack
 * - skip_placement, process_territory
 */
describe('Trace fixtures shared-engine self-consistency', () => {
  const loaded = loadTraceFixtures();

  if (loaded.length === 0) {
    it('has no trace fixtures to validate yet', () => {
      expect(loaded.length).toBe(0);
    });
    return;
  }

  for (const { name, fixture } of loaded) {
    it(`replays ${name} through shared GameEngine`, () => {
      const { boardType, initialState } = fixture;
      expect(boardType).toBeDefined();

      const hydratedState = hydrateGameState(initialState);
      const { winner, ...initial } = hydratedState;
      const engine = new GameEngine(winner === undefined ? initial : { ...initial, winner });

      for (const [index, step] of fixture.steps.entries()) {
        // Check if this step expects an invalid move (tsValid: false)
        const expectsInvalid = step.expected?.tsValid === false;

        const before = engine.getGameState();
        let action;
        try {
          action = moveToGameAction(step.move, before as any);
        } catch (e) {
          // Legacy move types throw MoveMappingError - if we expect invalid, this is fine
          if (expectsInvalid) {
            continue; // Expected failure - move on to next step
          }
          throw e; // Unexpected error - rethrow
        }

        const event = engine.processAction(action);

        if (expectsInvalid) {
          // For expected invalid moves, verify we get an error
          expect(event.type).toBe('ERROR_OCCURRED');
          continue; // Skip state verification for invalid moves
        }

        if (event.type === 'ERROR_OCCURRED') {
          console.error(
            `[TraceFixtures] Error processing step ${index} in ${name}:`,
            JSON.stringify(event.payload, null, 2)
          );
        }
        expect(event.type).toBe('ACTION_PROCESSED');

        const afterState = engine.getGameState();
        const hash = hashGameState(afterState as any);
        const progress = computeProgressSnapshot(afterState as any);

        const expectedHash = step.expected?.tsStateHash ?? step.stateHash;
        const expectedS = step.expected?.tsS ?? step.sInvariant;

        const stepLabel = step.label ?? `step ${index}`;
        if (expectedHash) {
          expect(hash).toBe(expectedHash);
        }
        if (typeof expectedS === 'number') {
          expect(progress.S).toBe(expectedS);
        }

        // Keep engine advanced for next step.
        void stepLabel;
      }
    });
  }
});
