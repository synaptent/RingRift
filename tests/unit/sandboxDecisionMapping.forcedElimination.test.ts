/**
 * A blocked sandbox player who must sacrifice a cap gets a forced-elimination
 * decision made of 'forced_elimination' moves. The mapper kept only
 * 'eliminate_rings_from_stack' moves, so the prompt had zero options and the
 * game could not continue.
 */
import { mapPendingDecisionToPlayerChoice } from '../../src/client/sandbox/sandboxDecisionMapping';

describe('sandbox forced-elimination prompt', () => {
  it('lists every stack the blocked player can sacrifice from', () => {
    const pos = { x: 3, y: 4 };
    const decision: any = {
      type: 'elimination_target',
      player: 1,
      options: [
        {
          id: 'forced-elim-3,4',
          type: 'forced_elimination',
          player: 1,
          to: pos,
          eliminatedRings: [{ player: 1, count: 2 }],
          eliminationFromStack: { position: pos, capHeight: 2, totalHeight: 3 },
        },
      ],
      context: {
        description: 'Choose which stack to eliminate from (forced elimination)',
        extra: { reason: 'forced_elimination' },
      },
    };
    const board: any = { stacks: new Map() };
    const choice: any = mapPendingDecisionToPlayerChoice(decision, { gameId: 'g', board } as any);
    expect(choice.type).toBe('ring_elimination');
    expect(choice.eliminationContext).toBe('forced');
    expect(choice.options).toHaveLength(1);
    expect(choice.options[0]).toMatchObject({
      stackPosition: pos,
      capHeight: 2,
      totalHeight: 3,
      ringsToEliminate: 2,
      moveId: 'forced-elim-3,4',
    });
  });
});
