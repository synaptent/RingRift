import { createTestGameState } from '../utils/fixtures';
import type { Position } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import * as placement from '../../src/shared/engine/aggregates/PlacementAggregate';
import { validatePlacementOnBoard } from '../../src/shared/engine/validators/PlacementValidator';
import {
  applyPlacementMove,
  evaluateSkipPlacementEligibility,
} from '../../src/shared/engine/placementHelpers';
import {
  getValidMoves,
  processTurn,
  validateMove,
} from '../../src/shared/engine/orchestration/turnOrchestrator';

const axial = { x: 0, y: 0 };
const cube = { ...axial, z: 0 };
const skip = { type: 'SKIP_PLACEMENT', playerId: 1 } as const;

function stack(position: Position, player: number) {
  return { position, rings: [player], stackHeight: 1, capHeight: 1, controllingPlayer: player };
}

describe.each(['hex8', 'hexagonal'] as const)('%s placements on axial saves', (boardType) => {
  const ctx = { boardType, player: 1, ringsInHand: 10, ringsPerPlayerCap: 18 };

  it.each(['marker', 'collapsed'])('keeps a %s cell out of legal moves', (kind) => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    if (kind === 'marker') {
      state.board.markers.set('0,0', { position: axial, player: 2, type: 'regular' });
    } else {
      state.board.collapsedSpaces.set('0,0', 2);
    }
    const validation = placement.validatePlacementOnBoard(state.board, cube, 1, ctx);
    expect(validation.code).toBe(kind === 'marker' ? 'MARKER_BLOCKED' : 'COLLAPSED_SPACE');
    const moves = getValidMoves(state);
    expect(moves.some((m) => m.type === 'place_ring')).toBe(true);
    expect(moves.some((m) => m.type === 'place_ring' && m.to.x === 0 && m.to.y === 0)).toBe(false);
  });

  it('allows one ring on the saved stack and rejects two through the orchestrator', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    state.board.stacks.set('0,0', stack(axial, 2));
    const center = placement
      .enumeratePlacementOptions(state, 1)
      .find((o) => positionToString(o.position) === '0,0,0');
    expect(center?.counts).toEqual([1]);
    const move = getValidMoves(state).find(
      (m) => m.type === 'place_ring' && m.to.x === 0 && m.to.y === 0
    );
    if (!move) throw new Error('Missing legal placement on the saved stack');
    expect(move.placedOnStack).toBe(true);
    const applied = applyPlacementMove(state, move);
    expect(applied.placedOnStack).toBe(true);
    expect(applied.nextState.board.stacks.get('0,0,0')?.position).toEqual(move.to);
    expect(validateMove(state, move).valid).toBe(true);
    expect(validateMove(state, { ...move, placementCount: 2 }).valid).toBe(false);
  });

  it('lets the player move the stack just placed on through the orchestrator', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    state.board.stacks.set('0,0', stack(axial, 2));
    const move = getValidMoves(state).find(
      (m) => m.type === 'place_ring' && m.to.x === 0 && m.to.y === 0
    );
    if (!move) throw new Error('Missing placement');
    const placed = processTurn(state, move).nextState;
    expect(placed.currentPhase).toBe('movement');
    expect(placed.mustMoveFromStackKey).toBe('0,0,0');
    const follow = getValidMoves(placed).find(
      (m) => m.type === 'move_stack' && m.from?.x === 0 && m.from.y === 0
    );
    if (!follow) throw new Error('Cannot move the newly placed stack');
    expect(validateMove(placed, follow).valid).toBe(true);
    const moved = processTurn(placed, follow).nextState;
    expect(moved.board.stacks.get(positionToString(follow.to))?.rings).toEqual([1, 2]);
    expect(placed.board.stacks.size).toBe(1);
  });

  it('updates one stack without mutating the saved board', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    state.board.stacks.set('0,0', stack(axial, 2));
    const next = placement.mutatePlacement(state, {
      type: 'PLACE_RING',
      position: cube,
      count: 1,
      playerId: 1,
    });
    expect([...next.board.stacks.keys()]).toEqual(['0,0,0']);
    expect(next.board.stacks.get('0,0,0')).toEqual({
      ...stack(cube, 1),
      rings: [1, 2],
      stackHeight: 2,
    });
    expect(state.board.stacks.get('0,0')).toEqual(stack(axial, 2));
    expect(next.players[0].ringsInHand).toBe(state.players[0].ringsInHand - 1);
  });

  it('finds no placement when every cell is collapsed under its axial key', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    const radius = (state.board.size - 1) / 2;
    for (let x = -radius; x <= radius; x++) {
      for (let y = -radius; y <= radius; y++) {
        if (Math.abs(x + y) <= radius)
          state.board.collapsedSpaces.set(positionToString({ x, y }), 2);
      }
    }
    expect(placement.hasAnyPlacementOption(state, 1)).toBe(false);
    expect(placement.enumeratePlacementOptions(state, 1)).toEqual([]);
    expect(placement.validateSkipPlacement(state, skip)).toMatchObject({
      valid: false,
      code: 'NO_LEGAL_PLACEMENT',
    });
  });

  it('sees axial blockers in both dead placement and voluntary skip decisions', () => {
    const state = createTestGameState({ boardType, currentPlayer: 1 });
    for (const key of ['0,1', '1,0', '1,-1', '0,-1', '-1,0', '-1,1']) {
      state.board.collapsedSpaces.set(key, 2);
    }
    expect(placement.validatePlacementOnBoard(state.board, cube, 1, ctx).code).toBe(
      'NO_LEGAL_MOVES'
    );
    state.board.stacks.set('0,0,0', stack(cube, 1));
    expect(placement.hasAnyPlacementOption(state, 1)).toBe(true);
    expect(placement.validateSkipPlacement(state, skip)).toMatchObject({
      valid: false,
      code: 'NO_LEGAL_ACTIONS',
    });
    expect(placement.evaluateSkipPlacementEligibility(state, 1).eligible).toBe(false);
    expect(evaluateSkipPlacementEligibility(state, 1).canSkip).toBe(false);
    state.board.collapsedSpaces.delete('0,1');
    expect(placement.validateSkipPlacement(state, skip).valid).toBe(true);
    expect(evaluateSkipPlacementEligibility(state, 1).canSkip).toBe(true);
  });
});

it('rejects fractional and non-finite counts through both board APIs', () => {
  const { board } = createTestGameState();
  const ctx = { boardType: board.type, player: 1, ringsInHand: 10, ringsPerPlayerCap: 18 };
  for (const count of [1.5, NaN]) {
    for (const validate of [placement.validatePlacementOnBoard, validatePlacementOnBoard]) {
      expect(validate(board, axial, count, ctx).code).toBe('INVALID_COUNT');
    }
  }
});
