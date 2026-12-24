/**
 * Safety & correctness regression tests for sandboxPlacement,
 * sandboxCaptureSearch, and sandboxElimination.
 */

import {
  createHypotheticalBoardWithPlacement,
  enumerateLegalRingPlacements,
  type PlacementBoardView,
} from '../../../src/client/sandbox/sandboxPlacement';
import { findMaxCaptureChains } from '../../../src/client/sandbox/sandboxCaptureSearch';
import { forceEliminateCapOnBoard } from '../../../src/client/sandbox/sandboxElimination';
import type {
  CaptureApplyAdapters,
  CaptureBoardAdapters,
} from '../../../src/client/sandbox/sandboxCaptures';
import { createTestBoard, createTestPlayer, pos, posStr } from '../../utils/fixtures';
import { BOARD_CONFIGS, isValidPosition } from '../../../src/shared/engine';
import type { BoardState, Position, RingStack } from '../../../src/shared/types/game';

describe('sandboxPlacement safety invariants', () => {
  it('handles NaN, Infinity, and fractional count in createHypotheticalBoardWithPlacement without RangeError', () => {
    const board = createTestBoard('square8');

    const nanBoard = createHypotheticalBoardWithPlacement(board, pos(2, 2), 1, Number.NaN);
    expect(nanBoard.stacks.get(posStr(2, 2))?.rings).toEqual([1]);

    const infBoard = createHypotheticalBoardWithPlacement(
      board,
      pos(2, 2),
      1,
      Number.POSITIVE_INFINITY
    );
    expect(infBoard.stacks.get(posStr(2, 2))?.rings).toEqual([1]);

    const fracBoard = createHypotheticalBoardWithPlacement(board, pos(2, 2), 1, 2.7);
    expect(fracBoard.stacks.get(posStr(2, 2))?.rings).toEqual([1, 1]);
  });

  it('honors view.isCollapsedSpace and view.getMarkerOwner in legacy enumerateLegalRingPlacements', () => {
    const board = createTestBoard('square8');
    const config = BOARD_CONFIGS.square8;
    const view: PlacementBoardView = {
      isValidPosition: (p: Position) => isValidPosition(p, 'square8', config.size),
      // Mark (0,0) collapsed and (0,1) occupied by a marker purely via the view adapter
      isCollapsedSpace: (p: Position, b: BoardState) =>
        (p.x === 0 && p.y === 0) || b.collapsedSpaces.has(posStr(p.x, p.y, p.z)),
      getMarkerOwner: (p: Position, b: BoardState) =>
        p.x === 0 && p.y === 1 ? 2 : b.markers.get(posStr(p.x, p.y, p.z))?.player,
    };

    const legal = enumerateLegalRingPlacements('square8', board, 1, view);
    expect(legal.some((p) => p.x === 0 && p.y === 0)).toBe(false);
    expect(legal.some((p) => p.x === 0 && p.y === 1)).toBe(false);
  });
});

describe('sandboxCaptureSearch safety invariants', () => {
  const createAdapters = (): CaptureBoardAdapters & CaptureApplyAdapters => {
    const config = BOARD_CONFIGS.square8;
    return {
      isValidPosition: (p: Position) => isValidPosition(p, 'square8', config.size),
      isCollapsedSpace: (p: Position, b: BoardState) =>
        b.collapsedSpaces.has(posStr(p.x, p.y, p.z)),
      getMarkerOwner: (p: Position, b: BoardState) => b.markers.get(posStr(p.x, p.y, p.z))?.player,
      applyMarkerEffectsAlongPath: jest.fn(),
    };
  };

  it('rejects opponent-controlled start stacks immediately without running capture enumeration', () => {
    const board = createTestBoard('square8');
    board.stacks.set(posStr(2, 3), {
      position: pos(2, 3),
      rings: [2, 2, 2],
      stackHeight: 3,
      capHeight: 3,
      controllingPlayer: 2,
    });
    const isValidSpy = jest.fn(() => true);
    const adapters: CaptureBoardAdapters & CaptureApplyAdapters = {
      ...createAdapters(),
      isValidPosition: isValidSpy,
    };

    const results = findMaxCaptureChains('square8', board, pos(2, 3), 1, adapters);
    expect(results).toEqual([]);
    expect(isValidSpy).not.toHaveBeenCalled();
  });

  it('handles NaN and negative maxDepth safely without bypassing depth cap', () => {
    const board = createTestBoard('square8');
    board.stacks.set(posStr(1, 3), {
      position: pos(1, 3),
      rings: [1, 1, 1],
      stackHeight: 3,
      capHeight: 3,
      controllingPlayer: 1,
    });
    board.stacks.set(posStr(2, 3), {
      position: pos(2, 3),
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const adapters = createAdapters();
    // Negative maxDepth clamps to 0 -> no capture segments explored
    expect(
      findMaxCaptureChains('square8', board, pos(1, 3), 1, adapters, { maxDepth: -5 })
    ).toEqual([]);
    // NaN maxDepth falls back to default finite cap (32) rather than unbounded recursion
    expect(() =>
      findMaxCaptureChains('square8', board, pos(1, 3), 1, adapters, { maxDepth: Number.NaN })
    ).not.toThrow();
    // Fractional maxDepth 0.5 clamps to 0 -> no segments explored
    expect(
      findMaxCaptureChains('square8', board, pos(1, 3), 1, adapters, { maxDepth: 0.5 })
    ).toEqual([]);
  });
});

describe('sandboxElimination safety invariants', () => {
  it('selects player-controlled stack with stale capHeight=0 over an opponent stack with capHeight>0', () => {
    const board = createTestBoard('square8');
    const players = [createTestPlayer(1), createTestPlayer(2)];

    const opponentStack: RingStack = {
      position: pos(0, 0),
      rings: [2, 2],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 2,
    };
    const ownStaleCapStack: RingStack = {
      position: pos(3, 3),
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 0, // stale stored capHeight, real cap is 2
      controllingPlayer: 1,
    };

    board.stacks.set(posStr(0, 0), opponentStack);
    board.stacks.set(posStr(3, 3), ownStaleCapStack);

    const result = forceEliminateCapOnBoard(board, players, 1, [opponentStack, ownStaleCapStack]);
    expect(result.totalRingsEliminatedDelta).toBe(2);
    expect(result.board.stacks.has(posStr(3, 3))).toBe(false);
    expect(result.board.stacks.has(posStr(0, 0))).toBe(true);
  });
});
