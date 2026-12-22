import { computeFSMOrchestration } from '../../src/shared/engine/fsm/FSMAdapter';
import {
  transition,
  LineProcessingState,
  TerritoryProcessingState,
  GameContext,
} from '../../src/shared/engine/fsm/TurnStateMachine';
import {
  finalizeCompletedLpsRound,
  evaluateLpsVictory,
  createLpsTrackingState,
} from '../../src/shared/engine/lpsTracking';
import {
  playerControlsAnyStack,
  isEligibleForRecovery,
} from '../../src/shared/engine/playerStateHelpers';
import {
  shouldOfferSwapSides,
  validateSwapSidesMove,
} from '../../src/shared/engine/swapSidesHelpers';
import type { BoardState, BoardType, GameState, Move } from '../../src/shared/types/game';

function makeState(boardType: BoardType = 'square8', numPlayers = 2): GameState {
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
    id: 'test-w19',
    boardType,
    board,
    players,
    currentPhase: 'line_processing',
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

describe('Wave 19 FSM, LPS, playerState & swapSides parity', () => {
  it('FSMAdapter: computeFSMOrchestration surfaces line_elimination_required (not line_order_required) after choose_line_option eliminate', () => {
    const state = makeState('square8', 2);
    state.currentPhase = 'line_processing';
    state.currentPlayer = 1;
    // 5-marker overlength line for Player 1
    const linePositions = [0, 1, 2, 3, 4].map((x) => ({ x, y: 0 }));
    for (const p of linePositions) {
      state.board.markers.set(`${p.x},${p.y}`, { player: 1, position: p, type: 'regular' });
    }
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });

    const move = {
      id: 'line-opt-all',
      type: 'choose_line_option',
      player: 1,
      to: { x: 0, y: 0 },
      formedLines: [{ player: 1, length: 5, positions: linePositions, direction: { x: 1, y: 0 } }],
      collapsedMarkers: linePositions,
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const result = computeFSMOrchestration(state, move);
    expect(result.success).toBe(true);
    expect(result.nextPhase).toBe('line_processing');
    expect(result.pendingDecisionType).toBe('line_elimination_required');
    expect(result.decisionSurface?.pendingLineElimination).toBe(true);
  });

  it('FSMAdapter: computeFSMOrchestration skips permanently eliminated player on turn_end after no_territory_action in 3p game', () => {
    const state = makeState('square8', 3);
    state.currentPhase = 'territory_processing';
    state.currentPlayer = 1;
    // Player 1 & Player 3 have rings; Player 2 has 0 rings in hand and 0 on board (permanently eliminated)
    state.players[0].ringsInHand = 3;
    state.players[1].ringsInHand = 0;
    state.players[2].ringsInHand = 3;

    const move = {
      id: 'no-terr-1',
      type: 'no_territory_action',
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const result = computeFSMOrchestration(state, move);
    expect(result.success).toBe(true);
    expect(result.nextPhase).toBe('ring_placement');
    expect(result.nextPlayer).toBe(3);
  });

  it('FSMAdapter: computeFSMOrchestration detects post-move_stack overtaking capture on hex8 when move.to is 2D', () => {
    const state = makeState('hex8', 2);
    state.currentPhase = 'movement';
    state.currentPlayer = 1;
    // Post-move board: P1 stack landed at (0,0,0), P2 target at (1,0,-1), empty landing at (2,0,-2)
    const postMoveState = makeState('hex8', 2);
    postMoveState.currentPhase = 'movement';
    postMoveState.currentPlayer = 1;
    postMoveState.board.stacks.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    postMoveState.board.stacks.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    // move_stack carries 2D hex coordinates (z omitted)
    const move = {
      id: 'move-hex',
      type: 'move_stack',
      player: 1,
      from: { x: -1, y: 0 },
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const result = computeFSMOrchestration(state, move, {
      postMoveStateForChainCheck: postMoveState,
    });
    expect(result.success).toBe(true);
    expect(result.nextPhase).toBe('capture');
  });

  it('TurnStateMachine: rejects negative lineIndex/regionIndex and out-of-bounds CHOOSE_LINE_REWARD with GUARD_FAILED instead of throwing', () => {
    const ctx: GameContext = {
      boardType: 'square8',
      numPlayers: 2,
      ringsPerPlayer: 18,
      lineLength: 4,
    };

    const lineState: LineProcessingState = {
      phase: 'line_processing',
      player: 1,
      detectedLines: [
        {
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          player: 1,
          requiresChoice: false,
        },
      ],
      currentLineIndex: 0,
      awaitingReward: false,
    };
    const negLine = transition(lineState, { type: 'PROCESS_LINE', lineIndex: -1 }, ctx);
    expect(negLine.ok).toBe(false);
    if (!negLine.ok) expect(negLine.error.code).toBe('GUARD_FAILED');

    const badRewardState: LineProcessingState = {
      ...lineState,
      currentLineIndex: 5,
      awaitingReward: true,
    };
    const badReward = transition(
      badRewardState,
      { type: 'CHOOSE_LINE_REWARD', choice: 'eliminate' },
      ctx
    );
    expect(badReward.ok).toBe(false);
    if (!badReward.ok) expect(badReward.error.code).toBe('GUARD_FAILED');

    const territoryState: TerritoryProcessingState = {
      phase: 'territory_processing',
      player: 1,
      disconnectedRegions: [
        { positions: [{ x: 0, y: 0 }], controllingPlayer: 1, eliminationsRequired: 1 },
      ],
      currentRegionIndex: 0,
      eliminationsPending: [],
    };
    const negRegion = transition(territoryState, { type: 'PROCESS_REGION', regionIndex: -1 }, ctx);
    expect(negRegion.ok).toBe(false);
    if (!negRegion.ok) expect(negRegion.error.code).toBe('GUARD_FAILED');
  });

  it('lpsTracking: finalizeCompletedLpsRound deduplicates duplicate player IDs in activePlayers', () => {
    const actorMask = new Map<number, boolean>([
      [1, true],
      [2, false],
    ]);
    expect(finalizeCompletedLpsRound([1, 1, 2], actorMask)).toBe(1);
  });

  it('lpsTracking: evaluateLpsVictory does not award LPS victory to a departed player under R185', () => {
    const state = makeState('square8', 3);
    state.currentPhase = 'ring_placement';
    state.currentPlayer = 1;
    state.rulesOptions = { departureProtocol: 'r185-v1' };
    state.moveHistory = [
      {
        id: 'r1',
        type: 'resign',
        player: 1,
        to: { x: 0, y: 0 },
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      } as Move,
    ];

    const lps = createLpsTrackingState();
    lps.consecutiveExclusiveRounds = 3;
    lps.consecutiveExclusivePlayer = 1;

    const res = evaluateLpsVictory({
      gameState: state,
      lps,
      hasAnyRealAction: (p) => p === 1,
      hasMaterial: () => true,
    });
    expect(res.isVictory).toBe(false);
  });

  it('playerStateHelpers: ignores empty 0-height stacks in playerControlsAnyStack and isEligibleForRecovery', () => {
    const state = makeState('square8', 2);
    // Stale 0-height stack with controllingPlayer=1
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [],
      stackHeight: 0,
      capHeight: 0,
      controllingPlayer: 1,
    });
    // Player 1 has a marker and a buried ring in P2 stack => should be recovery-eligible!
    state.board.markers.set('1,0', { player: 1, position: { x: 1, y: 0 }, type: 'regular' });
    state.board.stacks.set('2,2', {
      position: { x: 2, y: 2 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });

    expect(playerControlsAnyStack(state.board, 1)).toBe(false);
    expect(isEligibleForRecovery(state, 1)).toBe(true);
  });

  it('swapSidesHelpers: handles undefined moveHistory gracefully without throwing', () => {
    const state = makeState('square8', 2);
    state.rulesOptions = { swapRuleEnabled: true };
    state.currentPhase = 'ring_placement';
    state.currentPlayer = 2;
    (state as unknown as { moveHistory?: Move[] }).moveHistory = undefined;

    expect(shouldOfferSwapSides(state)).toBe(false);
    expect(validateSwapSidesMove(state, 2).valid).toBe(false);
  });
});
