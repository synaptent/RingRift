import type { BoardState, RingStack } from '../../../src/shared/engine';
import { applyCaptureSegmentOnBoard } from '../../../src/client/sandbox/sandboxCaptures';

function makeBoard(stacks: Array<[string, RingStack]>): BoardState {
  return {
    type: 'square8',
    size: 8,
    stacks: new Map(stacks),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
  };
}

describe('sandboxCaptures edge cases', () => {
  it('does not mutate path markers when target or attacker stack has zero rings', () => {
    const from = { x: 0, y: 0 };
    const target = { x: 2, y: 0 };
    const landing = { x: 4, y: 0 };
    const board = makeBoard([
      ['0,0', { position: from, rings: [1], stackHeight: 1, capHeight: 1, controllingPlayer: 1 }],
      ['2,0', { position: target, rings: [], stackHeight: 0, capHeight: 0, controllingPlayer: 2 }],
    ]);
    const applyMarkerEffectsAlongPath = jest.fn();

    applyCaptureSegmentOnBoard(board, from, target, landing, 1, { applyMarkerEffectsAlongPath });
    expect(applyMarkerEffectsAlongPath).not.toHaveBeenCalled();
    expect(board.stacks.has('0,0')).toBe(true);
    expect(board.stacks.has('4,0')).toBe(false);
  });
});
