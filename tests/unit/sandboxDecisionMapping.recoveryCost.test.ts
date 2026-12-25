import {
  mapPendingDecisionToPlayerChoice,
  type DecisionMappingContext,
} from '../../src/client/sandbox/sandboxDecisionMapping';
import type { BoardState, Move, PendingDecision, RingStack } from '../../src/shared/engine';
import type { RingEliminationChoice } from '../../src/shared/types/game';

function createContextWithStack(capHeight: number, stackHeight: number): DecisionMappingContext {
  const stack: RingStack = {
    position: { x: 2, y: 2 },
    rings: [1, 1, 1, 2, 2].slice(0, stackHeight),
    stackHeight,
    capHeight,
    controllingPlayer: 1,
  };
  const board: BoardState = {
    stacks: new Map([['2,2', stack]]),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: { 1: 0, 2: 0 },
    size: 8,
    type: 'square8',
  };
  return { gameId: 'sandbox-recovery-test', board };
}

function makeEliminationMove(
  overrides: Partial<Move> & { eliminationContext?: Move['eliminationContext'] }
): Move {
  return {
    id: 'elim-1',
    type: 'eliminate_rings_from_stack',
    player: 1,
    to: { x: 2, y: 2 },
    eliminationFromStack: {
      position: { x: 2, y: 2 },
      capHeight: 3,
      totalHeight: 5,
    },
    timestamp: new Date('2026-01-01T00:00:00.000Z'),
    thinkTime: 0,
    moveNumber: 12,
    ...overrides,
  };
}

describe('sandboxDecisionMapping recovery elimination cost regression (RR152-1)', () => {
  it('maps eliminationContext=recovery to 1 buried ring and recovery prompt instead of full-cap territory cost', () => {
    const context = createContextWithStack(3, 5);
    const decision: PendingDecision = {
      type: 'elimination_target',
      player: 1,
      options: [makeEliminationMove({ eliminationContext: 'recovery' })],
      context: { description: '' },
    };

    const choice = mapPendingDecisionToPlayerChoice(decision, context) as RingEliminationChoice;

    expect(choice.type).toBe('ring_elimination');
    expect(choice.eliminationContext).toBe('recovery');
    expect(choice.options).toHaveLength(1);
    // Fails on unpatched origin/main (d375d1ffe): returns capHeight (3) and territory prompt.
    expect(choice.options[0].ringsToEliminate).toBe(1);
    expect(choice.prompt).toMatch(/recovery/i);
    expect(choice.prompt).not.toMatch(/territory|entire cap/i);
  });

  it('preserves 1-ring line cost and full-cap territory and forced elimination costs', () => {
    const context = createContextWithStack(3, 5);

    const lineChoice = mapPendingDecisionToPlayerChoice(
      {
        type: 'elimination_target',
        player: 1,
        options: [makeEliminationMove({ eliminationContext: 'line' })],
        context: { description: '' },
      },
      context
    ) as RingEliminationChoice;
    expect(lineChoice.eliminationContext).toBe('line');
    expect(lineChoice.options[0].ringsToEliminate).toBe(1);
    expect(lineChoice.prompt).toMatch(/line reward cost/i);

    const territoryChoice = mapPendingDecisionToPlayerChoice(
      {
        type: 'elimination_target',
        player: 1,
        options: [makeEliminationMove({ eliminationContext: 'territory' })],
        context: { description: '' },
      },
      context
    ) as RingEliminationChoice;
    expect(territoryChoice.eliminationContext).toBe('territory');
    expect(territoryChoice.options[0].ringsToEliminate).toBe(3);
    expect(territoryChoice.prompt).toMatch(/territory cost/i);

    const forcedChoice = mapPendingDecisionToPlayerChoice(
      {
        type: 'elimination_target',
        player: 1,
        options: [
          makeEliminationMove({ type: 'forced_elimination', eliminationContext: 'forced' }),
        ],
        context: { description: '' },
      },
      context
    ) as RingEliminationChoice;
    expect(forcedChoice.eliminationContext).toBe('forced');
    expect(forcedChoice.options[0].ringsToEliminate).toBe(3);
    expect(forcedChoice.prompt).toMatch(/forced elimination/i);
  });
});
