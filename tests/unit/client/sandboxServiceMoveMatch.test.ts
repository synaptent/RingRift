import { moveMatchKey } from '../../../src/client/sandbox/sandboxAI';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import type { Move } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

function localPlacement(x: number, y: number): Move {
  return {
    id: `place-${x},${y}`,
    type: 'place_ring',
    player: 1,
    to: { x, y },
    timestamp: new Date(),
    thinkTime: 0,
    moveNumber: 1,
  } as Move;
}

function servicePlacement(x: number, y: number, count: number): Move {
  return {
    ...localPlacement(x, y),
    id: 'simulated',
    to: { x, y, z: null },
    placementCount: count,
  } as unknown as Move;
}

describe('sandbox service move matching', () => {
  it('matches a service placement with z: null and a ring count to the local move', () => {
    expect(moveMatchKey(servicePlacement(3, 3, 3))).toBe(
      moveMatchKey({ ...localPlacement(3, 3), placementCount: 3 })
    );
  });

  it('still tells different squares apart', () => {
    expect(moveMatchKey(servicePlacement(3, 3, 1))).not.toBe(moveMatchKey(localPlacement(3, 4)));
  });

  it('matches hex moves whose z is a number on both sides', () => {
    const local = {
      ...localPlacement(1, -1),
      placementCount: 2,
      to: { x: 1, y: -1, z: 0 },
    } as Move;
    const service = { ...servicePlacement(1, -1, 2), to: { x: 1, y: -1, z: 0 } } as Move;
    expect(moveMatchKey(service)).toBe(moveMatchKey(local));
  });

  it('matches a chain continuation the service labels as an overtaking capture', () => {
    const seg = {
      player: 1,
      from: { x: 0, y: 0 },
      captureTarget: { x: 0, y: 4 },
      to: { x: 0, y: 7 },
    };
    const local = { ...seg, type: 'continue_capture_segment' } as Move;
    const service = { ...seg, type: 'overtaking_capture' } as Move;
    expect(moveMatchKey(service)).toBe(moveMatchKey(local));
    const elsewhere = { ...service, to: { x: 0, y: 6 } } as Move;
    expect(moveMatchKey(elsewhere)).not.toBe(moveMatchKey(local));
  });

  it('requires the requested count on the same square, even when other counts are legal', () => {
    const state = createTestGameState({
      currentPhase: 'ring_placement',
      currentPlayer: 1,
      gameStatus: 'active',
    });
    const actions = getValidMoves(state);
    for (const n of [1, 2, 3, 0, 4, 9, 1.5]) {
      const matches = actions.filter(
        (m) => moveMatchKey(m) === moveMatchKey(servicePlacement(3, 3, n))
      );
      expect(matches.map((m) => m.placementCount)).toEqual([1, 2, 3].includes(n) ? [n] : []);
    }
  });

  it('matches legacy process_territory_region service moves to canonical choose_territory_option candidates', () => {
    const spaces = [
      { x: 0, y: 0 },
      { x: 0, y: 1 },
    ];
    const local = {
      id: 'terr-local',
      type: 'choose_territory_option',
      player: 1,
      to: { x: 0, y: 0 },
      disconnectedRegions: [{ spaces, controllingPlayer: 2, isDisconnected: true }],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 12,
    } as unknown as Move;
    const service = {
      id: 'terr-service',
      type: 'process_territory_region',
      player: 1,
      to: { x: 0, y: 1, z: null },
      disconnectedRegions: [
        { spaces: [...spaces].reverse(), controllingPlayer: 1, isDisconnected: true },
      ],
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 12,
    } as unknown as Move;

    expect(moveMatchKey(service)).toBe(moveMatchKey(local));
  });
});
