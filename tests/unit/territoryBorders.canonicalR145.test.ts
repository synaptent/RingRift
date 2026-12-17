/**
 * RR-CANON-R145 step 2 (and RULES_CANONICAL_SPEC.md §12.2): when a
 * disconnected region R is processed, only the markers of the single border
 * colour B that lie on the border of R collapse. The border is the set of
 * cells territory-adjacent to R (Von Neumann on square boards, hex adjacency
 * on hex8 and hexagonal). Markers further along a chain, markers that touch
 * the border only diagonally, and markers of other colours stay.
 *
 * These cases failed on the pre-Dec-2026 helper, which flood-filled from the
 * border across every Moore-adjacent marker of any colour on square and hex8
 * boards (but not on hexagonal).
 */
import { findDisconnectedRegions } from '../../src/shared/engine/territoryDetection';
import { applyTerritoryRegion } from '../../src/shared/engine/territoryProcessing';
import { applyTerritoryRegion as applyTerritoryRegionAggregate } from '../../src/shared/engine/aggregates/TerritoryAggregate';
import type { BoardState, BoardType, Position, Territory } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { createTestGameState, createTestBoard, addMarker, addStack, pos } from '../utils/fixtures';

const keys = (ps: Position[]) => ps.map(positionToString).sort();

function findRegion(board: BoardState, spaces: Position[]): Territory {
  const want = keys(spaces).join('|');
  const region = findDisconnectedRegions(board).find((r) => keys(r.spaces).join('|') === want);
  if (!region) throw new Error(`region ${want} not detected as disconnected`);
  return region;
}

function claim(board: BoardState, region: Territory, player: number) {
  const shared = applyTerritoryRegion(board, region, { player });
  const aggregate = applyTerritoryRegionAggregate(board, region, { player });
  // Both TS implementations must agree.
  expect(keys(aggregate.borderMarkers)).toEqual(keys(shared.borderMarkers));
  expect(aggregate.territoryGainedByPlayer).toEqual(shared.territoryGainedByPlayer);
  return shared;
}

describe('RR-CANON-R145 border-only marker collapse', () => {
  it('square8: corner region collapses its 2 border markers, not the chain or a P3 marker', () => {
    const board = createTestBoard('square8');
    // P2 markers (1,0),(0,1) enclose (0,0); a P2 chain runs along the top
    // edge away from the region; a P3 marker touches the chain diagonally.
    addMarker(board, pos(1, 0), 2);
    addMarker(board, pos(0, 1), 2);
    for (let x = 2; x < 8; x++) addMarker(board, pos(x, 0), 2);
    addMarker(board, pos(2, 1), 3);
    addMarker(board, pos(5, 5), 1);
    addStack(board, pos(6, 6), 1, 1);
    addStack(board, pos(6, 3), 2, 1);
    addStack(board, pos(3, 6), 3, 1);

    const region = findRegion(board, [pos(0, 0)]);
    expect(region.controllingPlayer).toBe(2);

    const out = claim(board, region, 1);
    expect(keys(out.borderMarkers)).toEqual(keys([pos(1, 0), pos(0, 1)]));
    expect(out.territoryGainedByPlayer[1]).toBe(3);
    // Chain and P3 marker are untouched.
    for (let x = 2; x < 8; x++) {
      expect(out.board.markers.get(positionToString(pos(x, 0)))?.player).toBe(2);
    }
    expect(out.board.markers.get('2,1')?.player).toBe(3);
    expect(out.board.collapsedSpaces.size).toBe(3);
  });

  it('square8: diagonal corners of a marker ring around a 2x2 block stay as markers', () => {
    const board = createTestBoard('square8');
    const block = [pos(2, 2), pos(3, 2), pos(2, 3), pos(3, 3)];
    const border = [
      pos(2, 1),
      pos(3, 1),
      pos(1, 2),
      pos(4, 2),
      pos(1, 3),
      pos(4, 3),
      pos(2, 4),
      pos(3, 4),
    ];
    const corners = [pos(1, 1), pos(4, 1), pos(1, 4), pos(4, 4)];
    [...border, ...corners].forEach((p) => addMarker(board, p, 1));
    block.forEach((p) => addStack(board, p, 2, 1));
    addStack(board, pos(7, 7), 1, 2);
    addStack(board, pos(6, 7), 3, 1);

    const region = findRegion(board, block);
    const out = claim(board, region, 1);

    expect(keys(out.borderMarkers)).toEqual(keys(border));
    expect(out.territoryGainedByPlayer[1]).toBe(4 + 8);
    for (const c of corners) {
      expect(out.board.collapsedSpaces.has(positionToString(c))).toBe(false);
      expect(out.board.markers.get(positionToString(c))?.player).toBe(1);
    }
  });

  const hexRing = [
    pos(1, 0, -1),
    pos(1, -1, 0),
    pos(0, -1, 1),
    pos(-1, 0, 1),
    pos(-1, 1, 0),
    pos(0, 1, -1),
  ];

  function buildHexBoard(type: BoardType): BoardState {
    const board = createTestBoard(type);
    hexRing.forEach((p) => addMarker(board, p, 2));
    // (2,0,-2) is a P2 marker hex-adjacent to the ring but not to the
    // region; (1,1,-2) is a P3 marker likewise. The old hex8 path reached
    // both through square-Moore steps on hex coordinates.
    addMarker(board, pos(2, 0, -2), 2);
    addMarker(board, pos(1, 1, -2), 3);
    addStack(board, pos(-3, 3, 0), 1, 2);
    addStack(board, pos(3, -3, 0), 2, 1);
    addStack(board, pos(0, 3, -3), 3, 1);
    return board;
  }

  it.each<BoardType>(['hex8', 'hexagonal'])(
    '%s: single-cell region collapses exactly its 6 border markers',
    (type) => {
      const board = buildHexBoard(type);
      const region = findRegion(board, [pos(0, 0, 0)]);
      expect(region.controllingPlayer).toBe(2);

      const out = claim(board, region, 1);
      expect(keys(out.borderMarkers)).toEqual(keys(hexRing));
      expect(out.territoryGainedByPlayer[1]).toBe(7);
      expect(out.board.markers.get('2,0,-2')?.player).toBe(2);
      expect(out.board.markers.get('1,1,-2')?.player).toBe(3);
    }
  );
});

describe('R142–143 claims bounded by collapsed cells and edges alone', () => {
  it.each([
    { inside: [] as number[], outside: 1, allowed: true },
    { inside: [2, 3], outside: 1, allowed: true },
    { inside: [1, 2], outside: 1, allowed: false }, // all active colors represented
    { inside: [1], outside: 2, allowed: false }, // no outside payment
  ])('inside $inside, outside $outside', ({ inside, outside, allowed }) => {
    const board = createTestBoard('square8');
    const state = createTestGameState({
      board,
      numPlayers: 3,
      currentPlayer: 1,
      currentPhase: 'territory_processing',
      gameStatus: 'active',
    });
    for (const key of ['0,1', '1,1', '2,0']) board.collapsedSpaces.set(key, 1);
    inside.forEach((p, x) => addStack(board, pos(x, 0), p));
    addStack(board, pos(5, 5), outside);
    const moves = getValidMoves(state);
    const options = moves.filter(
      (m) =>
        m.type === 'choose_territory_option' &&
        keys(m.disconnectedRegions![0].spaces).join('|') === '0,0|1,0'
    );
    expect(options).toHaveLength(allowed ? 1 : 0);
    if (!allowed) return;
    expect(options[0].disconnectedRegions![0].controllingPlayer).toBe(1);
    expect(moves.some((m) => m.type === 'skip_territory_processing')).toBe(true);
    const result = claim(board, options[0].disconnectedRegions![0], 1);
    expect(result.territoryGainedByPlayer[1]).toBe(2);
    expect(result.borderMarkers).toEqual([]);
  });
});
