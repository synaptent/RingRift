/**
 * processTurn judges victory before the host appends the move, so it must count
 * the move being processed in the RR-CANON-R173 last-turn-action tie-break.
 * Only the evaluation sees it: the returned moveHistory is unchanged.
 */
import * as VictoryAggregate from '../../src/shared/engine/aggregates/VictoryAggregate';
import * as globalActions from '../../src/shared/engine/globalActions';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Move, MoveType } from '../../src/shared/types/game';

const at = { x: 7, y: 7 };

function record(player: number, type: MoveType, moveNumber: number) {
  return {
    id: `m${moveNumber}`,
    type,
    player,
    to: at,
    timestamp: '2026-01-01T00:00:00.000Z',
    thinkTime: 0,
    moveNumber,
  };
}

/** P1's one ring is the only stack; after it goes, P1 and P2 are fully tied. */
function position(
  currentPhase: string,
  history: Array<[number, MoveType]>,
  opts: { stack?: boolean; eliminated?: [number, number] } = {}
): GameState {
  const { stack = true, eliminated = [4, 5] } = opts;
  return deserializeGameState({
    gameId: 'ending-move',
    board: {
      type: 'square8',
      size: 8,
      stacks: stack
        ? {
            '0,0': {
              position: { x: 0, y: 0 },
              rings: [1],
              stackHeight: 1,
              capHeight: 1,
              controllingPlayer: 1,
            },
          }
        : {},
      markers: {},
      // Walls the stack in, so forced elimination is P1's only action.
      collapsedSpaces: { '1,0': 1, '0,1': 2, '1,1': 1, '7,7': 2 },
      eliminatedRings: {},
    },
    players: eliminated.map((eliminatedRings, i) => ({
      playerNumber: i + 1,
      ringsInHand: 0,
      eliminatedRings,
      territorySpaces: 0,
    })),
    currentPlayer: 1,
    currentPhase,
    turnNumber: 3,
    moveHistory: history.map(([player, type], i) => record(player, type, i + 1)),
    gameStatus: 'active',
    victoryThreshold: 18,
    territoryVictoryThreshold: 33,
  } as never);
}

const earlier: Array<[number, MoveType]> = [
  [1, 'place_ring'],
  [2, 'move_stack'],
];

function validMove(state: GameState, type: MoveType): Move {
  const move = getValidMoves(state).find((m) => m.type === type);
  if (!move) throw new Error(`no ${type} move`);
  return move;
}

/** The move types of every history victory was judged on. */
function judgedHistories(spy: jest.SpyInstance): string[][] {
  return spy.mock.calls.map(([s]) =>
    (s as GameState).moveHistory.map((m) => `${m.player}:${m.type}`)
  );
}

describe('processTurn counts the ending move in the stalemate tie-break', () => {
  afterEach(() => jest.restoreAllMocks());

  it('forced elimination after the opponent moved: the eliminating player wins', () => {
    const state = position('forced_elimination', earlier);
    const result = processTurn(state, validMove(state, 'forced_elimination'));
    expect(result.nextState.gameStatus).toBe('completed');
    expect(result.nextState.winner).toBe(1);
    expect(result.victoryResult?.winner).toBe(1);
    expect(result.nextState.moveHistory).toEqual(state.moveHistory);
    expect(state.moveHistory).toHaveLength(2);
  });

  it('the ending move may be the only turn action on record', () => {
    const state = position('forced_elimination', []);
    const result = processTurn(state, validMove(state, 'forced_elimination'));
    expect(result.nextState.winner).toBe(1);
    expect(result.nextState.moveHistory).toEqual([]);
  });

  it('territory self-elimination is judged with the elimination counted', () => {
    const state = position('territory_processing', [...earlier, [1, 'choose_territory_option']]);
    state.moveHistory[2].disconnectedRegions = [
      { spaces: [{ x: 7, y: 6 }], controllingPlayer: 1, isDisconnected: true },
    ];
    const spy = jest.spyOn(VictoryAggregate, 'evaluateVictory');
    const result = processTurn(state, validMove(state, 'eliminate_rings_from_stack'));
    expect(result.nextState.winner).toBe(1);
    expect(judgedHistories(spy)[0]).toEqual([
      '1:place_ring',
      '2:move_stack',
      '1:choose_territory_option',
      '1:eliminate_rings_from_stack',
    ]);
    expect(result.nextState.moveHistory).toEqual(state.moveHistory);
  });

  it('a bookkeeping ending move does not count', () => {
    const state = position('territory_processing', earlier, { stack: false, eliminated: [5, 5] });
    const move = { ...record(1, 'no_territory_action', 3), timestamp: new Date() } as Move;
    const result = processTurn(state, move);
    expect(result.nextState.winner).toBe(2);
    expect(result.nextState.moveHistory).toEqual(state.moveHistory);
  });

  // In a real position ANM excludes an available forced elimination, so the
  // loop's elimination branch is reached here only through stubs.
  it('the ANM loop counts the ending move and then its own elimination', () => {
    const state = position('ring_placement', [
      [2, 'place_ring'],
      [1, 'place_ring'],
    ]);
    state.players[0].ringsInHand = 1;
    state.board.stacks.clear();
    state.board.collapsedSpaces.clear();
    const bare = position('ring_placement', [], { stack: false, eliminated: [5, 5] });
    jest.spyOn(globalActions, 'isANMState').mockReturnValue(true);
    jest.spyOn(globalActions, 'applyForcedEliminationForPlayer').mockImplementation((s) => ({
      nextState: { ...s, board: bare.board, players: bare.players },
      eliminatedPlayer: s.currentPlayer,
      eliminatedFrom: { x: 0, y: 0 },
      eliminatedCount: 1,
    }));
    const spy = jest.spyOn(VictoryAggregate, 'evaluateVictory');

    const move = { ...record(1, 'place_ring', 3), to: { x: 3, y: 3 }, placementCount: 1 };
    const result = processTurn(state, { ...move, timestamp: new Date() } as Move);

    expect(result.nextState.gameStatus).toBe('completed');
    expect(judgedHistories(spy).pop()).toEqual([
      '2:place_ring',
      '1:place_ring',
      '1:place_ring',
      `${result.nextState.currentPlayer}:forced_elimination`,
    ]);
    expect(result.nextState.moveHistory).toEqual(state.moveHistory);
  });
});
