import { evaluateHeuristicStateWithBreakdown } from '../../src/shared/engine/heuristicEvaluation';
import { detectTerritoryMiniRegions } from '../../src/shared/engine/victoryExplanation';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import type {
  BoardState,
  GameState,
  Player,
  Position,
  RingStack,
} from '../../src/shared/types/game';

function makeHex8State(): GameState {
  const players: Player[] = [
    {
      id: 'p1',
      username: 'P1',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'P2',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
  return createInitialGameState('hex8-test', 'hex8', players, {
    initialTime: 600,
    increment: 0,
    type: 'rapid',
  });
}

function addStack(state: GameState, pos: Position, player: number, rings?: number[]): void {
  const stackRings = rings ?? [player];
  const key = pos.z !== undefined ? `${pos.x},${pos.y},${pos.z}` : `${pos.x},${pos.y}`;
  const stack: RingStack = {
    position: pos,
    rings: stackRings,
    stackHeight: stackRings.length,
    capHeight: stackRings.length,
    controllingPlayer: player,
  };
  state.board.stacks.set(key, stack);
}

describe('hex8 geometry fixes in heuristicEvaluation and victoryExplanation', () => {
  it('evaluateCenterControl recognizes hex8 center (0,0,0) and ring-1 neighbors', () => {
    const state = makeHex8State();
    addStack(state, { x: 0, y: 0, z: 0 }, 1);
    const breakdown = evaluateHeuristicStateWithBreakdown(state, 1);
    expect(breakdown.centerControl).toBeGreaterThan(0);
  });

  it('evaluateMobility and evaluateOpponentThreats recognize negative hex8 coordinates', () => {
    const state = makeHex8State();
    // Place P1 stack at (-2, 1, 1) and an adjacent stronger P2 stack at (-3, 1, 2)
    // Both coordinates are negative in x and valid within hex8 radius=4.
    addStack(state, { x: -2, y: 1, z: 1 }, 1, [1]);
    addStack(state, { x: -3, y: 1, z: 2 }, 2, [2, 2]);

    const breakdown = evaluateHeuristicStateWithBreakdown(state, 1);
    // P1 at (-2,1,1) has 5 empty adjacent hex cells -> positive mobility vs P2's 3-5
    // And P2 at (-3,1,2) with capHeight=2 adjacent to P1 capHeight=1 -> negative opponentThreat!
    expect(breakdown.opponentThreats).toBeLessThan(0);
    // Isolated P1 stack at (-2,-1,3) must have positive mobility (was 0 under square bounds!)
    const stateSolo = makeHex8State();
    addStack(stateSolo, { x: -2, y: -1, z: 3 }, 1, [1]);
    const soloBreakdown = evaluateHeuristicStateWithBreakdown(stateSolo, 1);
    expect(soloBreakdown.mobility).toBeGreaterThan(0);
  });

  it('addDirection and isWithinBounds support 2D hex positions without z', () => {
    const state = makeHex8State();
    // Stack stored under canonical 3D key, with a 2D Position object (z omitted)
    state.board.stacks.set('-1,0,1', {
      position: { x: -1, y: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });
    state.board.stacks.set('-2,0,2', {
      position: { x: -2, y: 0, z: 2 },
      rings: [2, 2],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 2,
    });

    const breakdown = evaluateHeuristicStateWithBreakdown(state, 1);
    expect(breakdown.opponentThreats).toBeLessThan(0);
  });

  it('detectTerritoryMiniRegions groups contiguous hex8 collapsed spaces into a single region', () => {
    const state = makeHex8State();
    const board: BoardState = state.board;
    // 6 contiguous collapsed hex8 cells: (0,0,0) + 5 neighbors (> MINI_REGION_SIZE_THRESHOLD=4)
    const contiguousKeys = ['0,0,0', '1,0,-1', '1,-1,0', '0,-1,1', '-1,0,1', '-1,1,0'];
    for (const k of contiguousKeys) {
      board.collapsedSpaces.set(k, 1);
    }

    const result = detectTerritoryMiniRegions(board, 1);
    expect(result.regionCount).toBe(1);
    expect(result.hasMiniRegion).toBe(false);
    expect(result.isMiniRegionVictory).toBe(false);
  });

  it('detectTerritoryMiniRegions detects two disconnected regions on hex8 accurately', () => {
    const state = makeHex8State();
    const board: BoardState = state.board;
    // Region 1: 2 adjacent cells around (0,0,0)
    board.collapsedSpaces.set('0,0,0', 1);
    board.collapsedSpaces.set('1,0,-1', 1);
    // Region 2: 2 adjacent cells at (-3,0,3) and (-3,1,2)
    board.collapsedSpaces.set('-3,0,3', 1);
    board.collapsedSpaces.set('-3,1,2', 1);

    const result = detectTerritoryMiniRegions(board, 1);
    expect(result.regionCount).toBe(2);
    expect(result.hasMiniRegion).toBe(true);
    expect(result.isMiniRegionVictory).toBe(true);
  });
});

it('gives identical hex8 evaluations for axial and cube keys without mutating the maps', () => {
  const axial = makeHex8State();
  const cube = makeHex8State();
  addStack(axial, { x: 0, y: 0 }, 1);
  addStack(axial, { x: 1, y: 0 }, 2, [2, 2]);
  addStack(cube, { x: 0, y: 0, z: 0 }, 1);
  addStack(cube, { x: 1, y: 0, z: -1 }, 2, [2, 2]);
  axial.board.collapsedSpaces.set('0,1', 2);
  cube.board.collapsedSpaces.set('0,1,-1', 2);
  expect(evaluateHeuristicStateWithBreakdown(axial, 1)).toEqual(
    evaluateHeuristicStateWithBreakdown(cube, 1)
  );
  expect([...axial.board.stacks.keys()]).toEqual(['0,0', '1,0']);
});
