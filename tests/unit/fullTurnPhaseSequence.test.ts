import { addMarker, addStack, createTestGameState } from '../utils/fixtures';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GamePhase, Move, MoveType } from '../../src/shared/types/game';

// Same legal turn as Python tests/parity/test_full_turn_phase_sequence_parity.py.
it('records the full capture, exact line, payment and empty phases before changing seats', () => {
  let state = createTestGameState({
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    gameStatus: 'active',
  });
  addStack(state.board, { x: 3, y: 4 }, 2);
  state.players[1].ringsInHand--;
  for (let x = 0; x < 3; x++) addMarker(state.board, { x, y: 3 }, 1);
  const expected: [MoveType, GamePhase, number?][] = [
    ['place_ring', 'movement', 1],
    ['move_stack', 'capture', 3],
    ['overtaking_capture', 'line_processing', 5],
    ['process_line', 'line_processing'],
    ['eliminate_rings_from_stack', 'line_processing'],
    ['no_line_action', 'territory_processing'],
    ['no_territory_action', 'ring_placement'],
  ];
  for (const [type, after, y] of expected) {
    const choices = getValidMoves(state);
    const move: Move | undefined =
      type.startsWith('no_') && choices.length === 0
        ? {
            type,
            player: 1,
            to: { x: 0, y: 0 },
            id: type,
            moveNumber: state.moveHistory.length + 1,
            thinkTime: 0,
            timestamp: new Date(0),
          }
        : choices.find(
            (m) =>
              m.type === type &&
              (y === undefined || (m.to.x === 3 && m.to.y === y)) &&
              (type !== 'place_ring' || (m.placementCount ?? 1) === 1)
          );
    if (!move) throw new Error('Missing ' + type);
    expect(state.currentPlayer).toEqual(1);
    const { nextState } = processTurn(state, move);
    state = { ...nextState, moveHistory: [...state.moveHistory, move] };
    expect([type, state.currentPhase]).toEqual([type, after]);
  }
  expect(state.players[0]).toMatchObject({ territorySpaces: 4, eliminatedRings: 1 });
  expect(state.currentPlayer).toBe(2);
});
