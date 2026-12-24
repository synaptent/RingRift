/** Updates to clients must stay small: see toClientState. */
import { GameSession } from '../../src/server/game/GameSession';
import { toClientState } from '../../src/server/game/clientState';
import { rememberDeletedUser } from '../../src/server/utils/deletedUsers';
import { createHistoryEntry } from '../../src/shared/engine/historyHelpers';
import type { GameState, Move } from '../../src/shared/types/game';
import { addMarker, addStack, createTestGameState, pos } from '../utils/fixtures';

jest.mock('../../src/server/database/connection', () => ({ getDatabaseClient: jest.fn() }));

const LISTINGS = [
  'boardBeforeSummary',
  'boardAfterSummary',
  'stateHashBefore',
  'stateHashAfter',
] as const;

/** A crowded square19 board after `moves` recorded moves. */
function longGame(moves: number): GameState {
  const state = createTestGameState({ boardType: 'square19' });
  for (let x = 0; x < 19; x++)
    for (let y = 0; y < 19; y++) {
      if ((x + y) % 3 === 0) addStack(state.board, pos(x, y), (x % 2) + 1, 2);
      else addMarker(state.board, pos(x, y), (y % 2) + 1);
    }
  for (let n = 1; n <= moves; n++) {
    const move = {
      id: `move-${n}`,
      type: 'move_stack',
      player: ((n - 1) % 2) + 1,
      from: pos(0, 0),
      to: pos(3, 0),
      moveNumber: n,
      timestamp: new Date(0),
      thinkTime: 0,
    } as Move;
    state.moveHistory.push(move);
    state.history.push(createHistoryEntry(state, state, move));
  }
  return state;
}

describe('toClientState', () => {
  it('leaves out the board listings and nothing else', () => {
    const state = longGame(3);
    for (const key of LISTINGS) expect(state.history[0][key]).toBeDefined();
    const before = structuredClone(state.history);

    const sent = toClientState(state);

    expect(sent.history).toHaveLength(3);
    sent.history.forEach((entry, i) => {
      const rest = { ...before[i] };
      for (const key of LISTINGS) delete rest[key];
      expect(entry).toEqual(rest);
      for (const key of LISTINGS) expect(entry).not.toHaveProperty(key);
    });
    expect({ ...sent, board: null, history: null }).toEqual({
      ...state,
      board: null,
      history: null,
    });
    // The engine's own entries, which are saved, keep everything.
    expect(state.history).toEqual(before);
  });

  it('names deleted accounts only for clients and keeps their ids', () => {
    const state = longGame(0);
    state.players[0].username = 'DeletedPlayer_ab12cd34';
    state.players[1].username = 'DeletedPlayer_99887766';
    const before = structuredClone(state.players);

    const sent = toClientState(state);

    expect(sent.players).toEqual(
      before.map((player) => ({ ...player, username: 'Deleted Player' }))
    );
    expect(new Set(sent.players.map((player) => player.id)).size).toBe(2);
    // The engine's own players, which are saved, keep their names.
    expect(state.players).toEqual(before);
  });

  it('names an account deleted while the game is loaded, and no other', () => {
    const state = longGame(0);
    state.players[0].id = 'deleted-during-the-game';
    const before = structuredClone(state.players);
    expect(toClientState(state).players).toEqual(before);

    rememberDeletedUser('deleted-during-the-game');

    expect(toClientState(state).players).toEqual([
      { ...before[0], username: 'Deleted Player' },
      ...before.slice(1),
    ]);
    expect(state.players).toEqual(before);
  });

  it('adds under 1 KB per move on a full square19 board', () => {
    const size = (moves: number) => JSON.stringify(toClientState(longGame(moves))).length;
    expect((size(100) - size(0)) / 100).toBeLessThan(1024);
  });
});

describe('GameSession updates', () => {
  it.each([
    ['during the game', 'game_state', {}],
    ['at the end', 'game_over', { gameResult: { winner: 1, reason: 'ring_elimination' } }],
  ])('sends no board listings %s', async (_when, event, result) => {
    const state = longGame(2);
    const emit = jest.fn();
    const io = {
      to: () => ({ emit }),
      sockets: {
        adapter: { rooms: new Map([['g', new Set(['s'])]]) },
        sockets: new Map([['s', { id: 's', userId: 'viewer', emit }]]),
      },
    };
    const session = new GameSession('g', io as never, {} as never, new Map());
    Object.assign(session, { gameEngine: { getGameState: () => state, getValidMoves: () => [] } });
    try {
      await (
        session as unknown as { broadcastUpdate: (r: unknown) => Promise<void> }
      ).broadcastUpdate({ success: true, ...result });
    } finally {
      session.terminate();
    }

    const payload = emit.mock.calls.find(([name]) => name === event)?.[1];
    expect(payload.data.gameState.history).toHaveLength(2);
    for (const key of LISTINGS) expect(payload.data.gameState.history[0]).not.toHaveProperty(key);
  });
});
