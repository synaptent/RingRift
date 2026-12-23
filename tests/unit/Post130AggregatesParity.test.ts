import {
  validateRecoverySlide,
  applyRecoverySlide,
  RecoverySlideMove,
} from '../../src/shared/engine/aggregates/RecoveryAggregate';
import {
  canProcessTerritoryRegion,
  applyTerritoryRegion,
  mutateEliminateStack,
} from '../../src/shared/engine/aggregates/TerritoryAggregate';
import { evaluateVictory } from '../../src/shared/engine/aggregates/VictoryAggregate';
import { validatePlacementOnBoard } from '../../src/shared/engine/validators/PlacementValidator';
import {
  applyPlacementMove,
  evaluateSkipPlacementEligibility,
} from '../../src/shared/engine/placementHelpers';
import type {
  BoardState,
  BoardType,
  GameState,
  Move,
  Territory,
} from '../../src/shared/types/game';

function makeState(boardType: BoardType = 'hex8', numPlayers = 2): GameState {
  const size =
    boardType === 'square19' ? 19 : boardType === 'hexagonal' ? 25 : boardType === 'hex8' ? 9 : 8;
  const board: BoardState = {
    type: boardType,
    size,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    formedLines: [],
    territories: new Map(),
    eliminatedRings: Object.fromEntries(Array.from({ length: numPlayers }, (_, i) => [i + 1, 0])),
  };
  const players = Array.from({ length: numPlayers }, (_, idx) => ({
    id: `p${idx + 1}`,
    username: `P${idx + 1}`,
    type: 'human' as const,
    playerNumber: idx + 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  return {
    id: 'test-w18',
    boardType,
    board,
    players,
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(0),
    lastMoveAt: new Date(0),
    isRated: false,
    maxPlayers: numPlayers,
    totalRingsInPlay: numPlayers * 5,
    totalRingsEliminated: 0,
    victoryThreshold: 18,
    territoryVictoryThreshold: 31,
  } as unknown as GameState;
}

describe('Wave 18 post-#130 aggregates & placement helpers parity', () => {
  it('RecoveryAggregate: validateRecoverySlide accepts valid 2D hex recovery slide along z-varying axis', () => {
    const state = makeState('hex8', 2);
    // Player 1 has 0 rings in hand, 0 controlled stacks, 1 buried ring in P2 stack, and markers forming a line after sliding (1,1) -> (1,0)
    state.players[0].ringsInHand = 0;
    state.board.stacks.set('-2,0,2', {
      position: { x: -2, y: 0, z: 2 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    // Store markers under 2D keys; sliding (1,1) -> (1,0) completes 4-line (0,0)-(1,0)-(2,0)-(3,0)
    state.board.markers.set('0,0', { player: 1, position: { x: 0, y: 0 }, type: 'regular' });
    state.board.markers.set('1,1', { player: 1, position: { x: 1, y: 1 }, type: 'regular' });
    state.board.markers.set('2,0', { player: 1, position: { x: 2, y: 0 }, type: 'regular' });
    state.board.markers.set('3,0', { player: 1, position: { x: 3, y: 0 }, type: 'regular' });

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: { x: 1, y: 1 },
      to: { x: 1, y: 0 },
      option: 1,
      extractionStacks: ['-2,0,2'],
      recoveryMode: 'line',
    };

    const res = validateRecoverySlide(state, move);
    expect(res.valid).toBe(true);
  });

  it('RecoveryAggregate: sliding 2D-keyed hex marker does not leave ghost clone at from or double-count collapsed spaces', () => {
    const state = makeState('hex8', 2);
    state.players[0].ringsInHand = 0;
    state.board.stacks.set('-2,0,2', {
      position: { x: -2, y: 0, z: 2 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    // Only 3 markers total on the board (stored under 2D keys): (0,0), (1,0), (2,0).
    // Sliding (0,0) -> (3,0) is not adjacent, so slide (1,0) -> (2,0) isn't empty;
    // instead place 3 markers at (0,0), (1,0), (2,0) and slide (2,0) -> (3,0) (adjacent!).
    // After sliding (2,0) -> (3,0), markers are at (0,0), (1,0), (3,0) — NO 4-line!
    // Bug: if tempMarkers.delete("2,0,-2") fails to delete "2,0", ghost clone leaves (0,0),(1,0),(2,0),(3,0) = fake 4-line!
    state.board.markers.set('0,0', { player: 1, position: { x: 0, y: 0 }, type: 'regular' });
    state.board.markers.set('1,0', { player: 1, position: { x: 1, y: 0 }, type: 'regular' });
    state.board.markers.set('2,0', { player: 1, position: { x: 2, y: 0 }, type: 'regular' });

    const move: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: { x: 2, y: 0, z: -2 },
      to: { x: 3, y: 0, z: -3 },
      option: 1,
      extractionStacks: ['-2,0,2'],
      recoveryMode: 'line',
    };

    const res = validateRecoverySlide(state, move);
    expect(res.valid).toBe(false);

    // Also verify applyRecoverySlide removes 2D-keyed marker at `from` in fallback mode without leaving ghost
    const fallbackMove: RecoverySlideMove = {
      type: 'recovery_slide',
      player: 1,
      from: { x: 2, y: 0, z: -2 },
      to: { x: 3, y: 0, z: -3 },
      extractionStacks: ['-2,0,2'],
      recoveryMode: 'fallback',
    };
    const applied = applyRecoverySlide(state, fallbackMove);
    expect(applied.nextState.board.markers.has('2,0')).toBe(false);
    expect(applied.nextState.board.markers.has('2,0,-2')).toBe(false);
  });

  it('TerritoryAggregate: canProcessTerritoryRegion treats 2D-keyed hex interior stack as inside (not outside)', () => {
    const state = makeState('hex8', 2);
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    const region: Territory = {
      spaces: [{ x: 1, y: 0, z: -1 }],
      controllingPlayer: 1,
      isDisconnected: true,
    };

    expect(canProcessTerritoryRegion(state.board, region, { player: 1 })).toBe(false);
  });

  it('TerritoryAggregate: applyTerritoryRegion eliminates 2D-keyed hex interior stacks and avoids double-counting', () => {
    const state = makeState('hex8', 2);
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [2, 2],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 2,
    });
    state.board.collapsedSpaces.set('0,0,0', 1);

    const region: Territory = {
      spaces: [
        { x: 0, y: 0, z: 0 }, // already collapsed
        { x: 1, y: 0, z: -1 },
        { x: 1, y: 0, z: -1 }, // duplicate
      ],
      controllingPlayer: 1,
      isDisconnected: true,
    };

    const outcome = applyTerritoryRegion(state.board, region, { player: 1 });
    expect(outcome.eliminatedRingsByPlayer[1]).toBe(2);
    expect(outcome.board.stacks.size).toBe(0);
    expect(outcome.territoryGainedByPlayer[1]).toBe(1);
  });

  it('TerritoryAggregate: mutateEliminateStack does not mutate input stack in-place and guards undefined totalRingsEliminated', () => {
    const state = makeState('hex8', 2);
    (state as unknown as { totalRingsEliminated?: number }).totalRingsEliminated = undefined;
    const origStack = {
      position: { x: 1, y: 0, z: -1 },
      rings: [1, 2],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 1,
    };
    state.board.stacks.set('1,0', origStack);

    const next = mutateEliminateStack(state, {
      type: 'ELIMINATE_STACK',
      playerId: 1,
      stackPosition: { x: 1, y: 0, z: -1 },
      eliminationContext: 'line',
    });

    // Input stack must NOT be mutated
    expect(origStack.rings).toEqual([1, 2]);
    expect(origStack.stackHeight).toBe(2);
    // Next state must have valid finite totalRingsEliminated
    expect(next.totalRingsEliminated).toBe(1);
  });

  it('VictoryAggregate: R185 departed player holding sole stack does not win Early LPS', () => {
    const state = makeState('square8', 3);
    state.rulesOptions = { departureProtocol: 'r185-v1' };
    state.players[0].ringsInHand = 0;
    state.players[1].ringsInHand = 0;
    state.players[2].ringsInHand = 0;
    // Player 1 departed (resigned), leaving a stack on board; P2 and P3 have no stacks/rings
    state.moveHistory = [
      {
        id: 'm1',
        type: 'resign',
        player: 1,
        to: { x: 0, y: 0 },
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      } as Move,
    ];
    state.board.stacks.set('3,3', {
      position: { x: 3, y: 3 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });

    const verdict = evaluateVictory(state);
    expect(verdict.winner).not.toBe(1);
  });

  it('VictoryAggregate: bare-board stalemate recognizes 2D-keyed hex collapsedSpaces', () => {
    const state = makeState('hex8', 2);
    state.board.size = 3; // radius 1 (7 cells)
    // Collapse all 7 hex cells using 2D keys (no legal placement possible!)
    for (let q = -1; q <= 1; q++) {
      for (let r = Math.max(-1, -q - 1); r <= Math.min(1, -q + 1); r++) {
        state.board.collapsedSpaces.set(`${q},${r}`, q === 0 && r === 0 ? 1 : 2);
      }
    }

    const verdict = evaluateVictory(state);
    expect(verdict.isGameOver).toBe(true);
    expect(verdict.winner).toBe(2);
  });

  it('PlacementValidator: validatePlacementOnBoard rejects placement on 2D-keyed hex collapsed space, marker, or >1 ring on stack', () => {
    const state = makeState('hex8', 2);
    state.board.collapsedSpaces.set('1,0', 1);
    state.board.markers.set('0,1', { player: 1, position: { x: 0, y: 1 }, type: 'regular' });
    state.board.stacks.set('-1,1', {
      position: { x: -1, y: 1 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const ctx = {
      boardType: 'hex8' as BoardType,
      player: 1,
      ringsInHand: 5,
      ringsPerPlayerCap: 18,
    };

    expect(validatePlacementOnBoard(state.board, { x: 1, y: 0, z: -1 }, 1, ctx).valid).toBe(false);
    expect(validatePlacementOnBoard(state.board, { x: 0, y: 1, z: -1 }, 1, ctx).valid).toBe(false);
    expect(validatePlacementOnBoard(state.board, { x: -1, y: 1, z: 0 }, 2, ctx).valid).toBe(false);
  });

  it('placementHelpers: evaluateSkipPlacementEligibility allows recovery-eligible skip and applyPlacementMove merges 2D/3D hex stacks cleanly', () => {
    const state = makeState('hex8', 2);
    state.currentPhase = 'ring_placement';
    state.players[0].ringsInHand = 2;
    // Player 1 controls 0 stacks, has a marker and a buried ring in P2 stack => recovery-eligible!
    state.board.markers.set('0,0,0', {
      player: 1,
      position: { x: 0, y: 0, z: 0 },
      type: 'regular',
    });
    state.board.stacks.set('2,0,-2', {
      position: { x: 2, y: 0, z: -2 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const skipRes = evaluateSkipPlacementEligibility(state, 1);
    expect(skipRes.canSkip).toBe(true);

    // applyPlacementMove with 3D hex `to` onto a 2D-keyed existing stack must merge (not duplicate)
    state.board.stacks.set('1,0', {
      position: { x: 1, y: 0 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const move = {
      id: 'place-1',
      type: 'place_ring',
      player: 1,
      to: { x: 1, y: 0, z: -1 },
      placementCount: 1,
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;
    const outcome = applyPlacementMove(state, move);
    expect(outcome.placedOnStack).toBe(true);
    expect(outcome.nextState.board.stacks.has('1,0')).toBe(false);
    expect(outcome.nextState.board.stacks.get('1,0,-1')?.rings).toEqual([1, 2]);
  });
});
