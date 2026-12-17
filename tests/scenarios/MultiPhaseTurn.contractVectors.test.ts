import fs from 'fs';
import path from 'path';

import {
  importVectorBundle,
  validateAgainstAssertions,
  type ContractTestVector,
} from '../../src/shared/engine/contracts';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import { computeProgressSnapshot } from '../../src/shared/engine/core';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Move, Position } from '../../src/shared/types/game';

type PhaseTransitionHint = {
  phaseAfter?: string;
  availableChainTarget?: Position;
  expectedLandingPosition?: Position;
};

const MULTI_PHASE_BUNDLE = path.resolve(
  __dirname,
  '../fixtures/contract-vectors/v2/multi_phase_turn.vectors.json'
);

function loadMultiPhaseVectors(): ContractTestVector[] {
  const json = fs.readFileSync(MULTI_PHASE_BUNDLE, 'utf8');
  const bundle = importVectorBundle(json);
  return bundle;
}

function positionsEqual(a?: Position, b?: Position): boolean {
  return !!a && !!b && a.x === b.x && a.y === b.y;
}

function convertVectorMove(vectorMove: any): Move {
  const move: any = { ...vectorMove };
  move.timestamp = move.timestamp ? new Date(move.timestamp) : new Date();
  move.thinkTime = move.thinkTime ?? 0;
  return move as Move;
}

function makeBookkeepingMove(decisionType: string, player: number): Move | null {
  const base = {
    player,
    timestamp: new Date(),
    thinkTime: 0,
    position: { x: 0, y: 0 },
  } as any;

  switch (decisionType) {
    case 'no_line_action_required':
      return { ...base, type: 'no_line_action' } as Move;
    case 'no_territory_action_required':
      return { ...base, type: 'no_territory_action' } as Move;
    case 'no_movement_action_required':
      return { ...base, type: 'no_movement_action' } as Move;
    case 'no_placement_action_required':
      return { ...base, type: 'no_placement_action' } as Move;
    default:
      return null;
  }
}

function pickDecisionMove(
  decision: NonNullable<ReturnType<typeof processTurn>['pendingDecision']>,
  state: GameState,
  phaseHints: PhaseTransitionHint[]
): Move {
  const options = decision.options ?? [];
  if (options.length === 0) {
    const synthetic = makeBookkeepingMove(decision.type, decision.player);
    if (!synthetic) {
      throw new Error(`No options available for decision type ${decision.type}`);
    }
    return synthetic;
  }

  const hint = phaseHints.find((h) => h.phaseAfter === state.currentPhase);

  switch (decision.type) {
    case 'chain_capture': {
      if (hint?.availableChainTarget) {
        const landing = phaseHints.find(
          (h) => h.phaseAfter === 'line_processing'
        )?.expectedLandingPosition;
        const targeted = options.find(
          (opt) =>
            positionsEqual(opt.captureTarget, hint.availableChainTarget) &&
            (!landing || positionsEqual(opt.to, landing))
        );
        if (!targeted) throw new Error('No continuation matches the recorded target and landing');
        return targeted;
      }
      break;
    }
    case 'line_reward': {
      // Prefer the option that does not collapse markers when available.
      const zeroCollapse = options.find((opt: any) => (opt.collapsedMarkers ?? []).length === 0);
      if (zeroCollapse) return zeroCollapse;

      // Otherwise choose the smallest collapse set to align with FAQ/Q20-style vectors.
      const sorted = [...options].sort((a: any, b: any) => {
        const aLen = (a.collapsedMarkers ?? []).length;
        const bLen = (b.collapsedMarkers ?? []).length;
        return aLen - bLen;
      });
      return sorted[0];
    }
    case 'region_order': {
      if (hint?.availableChainTarget) {
        const matching = options.find((opt: any) =>
          (opt.disconnectedRegions ?? []).some((reg: any) =>
            reg.spaces?.some((pos: Position) => positionsEqual(pos, hint.availableChainTarget))
          )
        );
        if (matching) return matching;
      }
      const sortedBySize = [...options].sort((a: any, b: any) => {
        const aSize = (a.disconnectedRegions?.[0]?.spaces ?? []).length;
        const bSize = (b.disconnectedRegions?.[0]?.spaces ?? []).length;
        return aSize - bSize;
      });
      return sortedBySize[0];
    }
    case 'line_order': {
      // Prefer deterministic ordering by formed line key
      const sorted = [...options].sort((a: any, b: any) => {
        const aKey = JSON.stringify(a.formedLines ?? []);
        const bKey = JSON.stringify(b.formedLines ?? []);
        return aKey.localeCompare(bKey);
      });
      return sorted[0];
    }
    default:
      break;
  }

  return options[0];
}

function driveInitialMoveVector(vector: ContractTestVector) {
  const phaseHints = ((vector.input as any).phaseTransitions ?? []) as PhaseTransitionHint[];
  const territoryRegion = (vector.input as any).territoryExpectation
    ?.potentiallyDisconnectedRegion?.[0];
  if (territoryRegion) {
    phaseHints.push({ phaseAfter: 'territory_processing', availableChainTarget: territoryRegion });
  }
  const state = deserializeGameState((vector.input as any).state);
  const initialMove = convertVectorMove((vector.input as any).initialMove);

  const phases: string[] = [];
  const decisionTypes: Set<string> = new Set();
  // Track real moves (non-bookkeeping) for hadAnyActionThisTurn computation
  const turnSequenceRealMoves: Move[] = [];

  let result = processTurn(state, initialMove, { turnSequenceRealMoves });
  phases.push(...result.metadata.phasesTraversed);
  let currentState = { ...result.nextState, moveHistory: [...state.moveHistory, initialMove] };
  const progress = [computeProgressSnapshot(state).S, computeProgressSnapshot(currentState).S];
  // Track the initial move if it's a real action (not bookkeeping)
  if (!isBookkeepingMoveType(initialMove.type)) {
    turnSequenceRealMoves.push(initialMove);
  }

  while (result.status === 'awaiting_decision' && result.pendingDecision) {
    decisionTypes.add(result.pendingDecision.type);
    const chosen = pickDecisionMove(result.pendingDecision, currentState, phaseHints);
    result = processTurn(currentState, chosen, { turnSequenceRealMoves });
    phases.push(...result.metadata.phasesTraversed);
    currentState = { ...result.nextState, moveHistory: [...currentState.moveHistory, chosen] };
    progress.push(computeProgressSnapshot(currentState).S);
    // Track chosen move if it's a real action
    if (!isBookkeepingMoveType(chosen.type)) {
      turnSequenceRealMoves.push(chosen);
    }
  }

  return { result: { ...result, nextState: currentState }, phases, decisionTypes, progress };
}

function isBookkeepingMoveType(type: string): boolean {
  return (
    type === 'no_line_action' ||
    type === 'no_territory_action' ||
    type === 'no_placement_action' ||
    type === 'skip_capture' ||
    type === 'skip_territory_processing'
  );
}

describe('Multi-phase turn contract vectors (line → territory across boards)', () => {
  const vectors = loadMultiPhaseVectors();

  it('executes the capture sequence that lands on an own marker', () => {
    // Filter vectors with initialMove AND without skip flag
    const initialMoveVectors = vectors.filter((v: any) => v.input?.initialMove && !v.skip);
    expect(initialMoveVectors.length).toBeGreaterThan(0);

    for (const vector of initialMoveVectors) {
      const { result, phases, progress } = driveInitialMoveVector(vector);
      if (vector.id === 'multi_phase.placement_capture_line') {
        expect(progress).toEqual([3, 4, 5, 5, 5]);
        expect([...result.nextState.board.markers.keys()].sort()).toEqual([
          '0,3',
          '2,3',
          '5,3',
          '6,3',
        ]);
        expect(result.nextState.moveHistory.slice(-4).map((m) => m.type)).toEqual([
          'overtaking_capture',
          'continue_capture_segment',
          'no_line_action',
          'no_territory_action',
        ]);
      }

      expect(result.status).toBe('complete');

      const validation = validateAgainstAssertions(
        result.nextState,
        vector.expectedOutput.assertions,
        deserializeGameState(vector.input.state)
      );
      if (!validation.valid) {
        throw new Error(`Vector ${vector.id} failed assertions: ${validation.failures.join('; ')}`);
      }

      const expectedPhases = (vector.input as any).expectedPhaseSequence ?? [];
      for (const phase of expectedPhases) {
        expect(phases).toContain(phase);
      }

      expect(phases).toContain('territory_processing');
    }
  });

  it('runs multi-region line → territory sequences across square8/19/hex using recorded moves', () => {
    // Filter by tag AND exclude vectors with skip flag
    const multiRegionSequences = vectors.filter(
      (v: any) =>
        !v.skip &&
        (v.tags ?? []).some((t: string) =>
          t.startsWith('sequence:turn.line_then_territory.multi_region')
        )
    );
    const sequencesById = new Map<string, ContractTestVector[]>();

    for (const vector of multiRegionSequences) {
      const seqTag = (vector.tags ?? []).find((t) =>
        t.startsWith('sequence:turn.line_then_territory.multi_region')
      );
      if (!seqTag) continue;
      const seqId = seqTag.replace('sequence:', '');
      const arr = sequencesById.get(seqId) ?? [];
      arr.push(vector);
      sequencesById.set(seqId, arr);
    }

    expect(sequencesById.size).toBe(4);
    const boards = new Set<string>();
    for (const [seqId, seqVectors] of sequencesById.entries()) {
      const ordered = seqVectors.sort((a, b) => a.id.localeCompare(b.id));

      expect(ordered.map((v) => v.input.move.type)).toEqual([
        'process_line',
        'eliminate_rings_from_stack',
        'no_line_action',
        'choose_territory_option',
        'eliminate_rings_from_stack',
        'choose_territory_option',
        'eliminate_rings_from_stack',
      ]);
      ordered.forEach((vector, idx) => {
        const startState = deserializeGameState(vector.input.state);
        boards.add(startState.boardType);
        const move = convertVectorMove(vector.input.move);
        const result = processTurn(startState, move);
        expect(result.nextState.currentPlayer).toBe(idx === 6 ? 2 : 1);
        expect(result.nextState.players[0].eliminatedRings).toBe([0, 1, 1, 2, 4, 5, 6][idx]);
        expect(!!result.nextState.pendingLineRewardElimination).toBe(idx === 0);
        expect(result.status).toBe(vector.expectedOutput.status);

        const validation = validateAgainstAssertions(
          result.nextState,
          vector.expectedOutput.assertions,
          startState
        );
        if (!validation.valid) {
          throw new Error(
            `Sequence ${seqId}, step ${idx} (${vector.id}) failed assertions: ${validation.failures.join(
              '; '
            )}`
          );
        }
      });
    }
    expect([...boards].sort()).toEqual(['hex8', 'hexagonal', 'square19', 'square8']);
  });
});
