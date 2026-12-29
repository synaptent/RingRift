import { act, renderHook } from '@testing-library/react';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { useSandboxPersistence } from '../../../src/client/hooks/useSandboxPersistence';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import {
  getGuestGame,
  storeGameLocally,
  type LocalGameRecord,
} from '../../../src/client/services/LocalGameStorage';
import { loadGuestReview } from '../../../src/client/services/gameReview';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  storeGameLocally: jest.fn(),
  getGuestGame: jest.fn(),
}));
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));

function start(boardType: 'square8' | 'hex8', numPlayers: number, legacy: boolean, ai = false) {
  const playerKinds = Array(numPlayers).fill('human');
  if (ai) playerKinds[1] = 'ai';
  const interactionHandler = {
    requestChoice: async () => {
      throw new Error('unexpected choice');
    },
  };
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers, playerKinds },
    interactionHandler,
  });
  if (legacy) {
    // Old multiplayer saves had no departure protocol. Replay those exact
    // rules, without turning the first timeout in a new game into a win.
    const opening = serializeGameState(engine.getGameState());
    delete opening.rulesOptions;
    engine.initFromSerializedState(opening, playerKinds, interactionHandler);
    expect(engine.getGameState().rulesOptions?.departureProtocol).toBeUndefined();
  }
  const hook = renderHook(() =>
    useSandboxPersistence({
      engine,
      numPlayers,
      playerTypes: playerKinds,
      serverPersistenceEnabled: false,
      defaultAutoSave: true,
    })
  );
  return { engine, hook };
}

async function save(boardType: 'square8' | 'hex8', numPlayers: number, ai = false) {
  const { engine, hook } = start(boardType, numPlayers, numPlayers > 2, ai);
  const saved = await saveTimeout(engine, hook, 1);
  expect(saved.moves).toEqual([]);
  expect(saved.finalState.moveHistory).toEqual([]);
  return saved;
}

async function saveTimeout(
  engine: ClientSandboxEngine,
  hook: ReturnType<typeof start>['hook'],
  seat: number
) {
  expect(engine.forfeitOnTime(seat)).toBe(true);
  await act(async () => {
    hook.rerender();
  });
  hook.unmount();
  expect(storeGameLocally).toHaveBeenCalledTimes(1);
  const [initialState, finalState, moves, metadata] = jest.mocked(storeGameLocally).mock.calls[0];
  expect(metadata.victoryReason).toBe('timeout');
  const saved: LocalGameRecord = {
    id: 'local',
    initialState,
    finalState,
    moves,
    metadata,
    createdAt: new Date(0).toISOString(),
    synced: false,
  };
  return saved;
}

beforeEach(() => {
  jest.clearAllMocks();
  jest.mocked(storeGameLocally).mockResolvedValue({ success: true, id: 'local' });
});

describe('opening timeout ends two-seat and legacy guest games', () => {
  it.each([
    ['square8', 2, false],
    ['hex8', 2, false],
    ['square8', 3, false],
    ['hex8', 4, false],
    ['square8', 2, true],
  ] as const)(
    'recovers only the opening on %s with %i players (AI opponent %s)',
    async (board, seats, ai) => {
      const saved = await save(board, seats, ai);
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      const review = await loadGuestReview(saved.id);
      expect(review.moves).toEqual([]);
      expect(review.boardAt(0)).toEqual(saved.initialState.board);
      for (const step of [-1, 0.5, 1]) expect(review.boardAt(step)).toBeNull();
      expect(saved.initialState.gameStatus).toBe('active');
      expect(saved.finalState.moveHistory).toEqual([]);
    }
  );
});

describe('the clock after a recorded move', () => {
  it.each([
    ['square8', 2, true],
    ['hex8', 2, false],
    ['square8', 3, true],
    ['hex8', 4, true],
  ] as const)(
    'checks the expired seat on %s with %i seats (finished the turn: %s)',
    async (board, seats, finishTurn) => {
      const { engine, hook } = start(board, seats, seats > 2);
      const cell = (y: number) => (board === 'hex8' ? { x: 0, y, z: -y } : { x: 0, y });
      await engine.handleHumanCellClick(cell(0));
      if (finishTurn) await engine.handleHumanCellClick(cell(1));
      const seat = finishTurn ? 2 : 1;
      const saved = await saveTimeout(engine, hook, seat);
      expect(saved.moves.length).toBeGreaterThan(0);
      const { finalState } = saved;
      expect(finalState).toMatchObject({ currentPlayer: seat, currentPhase: 'game_over' });
      jest.mocked(getGuestGame).mockResolvedValue(saved);
      const review = await loadGuestReview(saved.id);
      expect(review.stateAt?.(saved.moves.length)).toMatchObject({
        currentPlayer: seat,
        winner: finalState.winner,
      });

      // In older multiplayer games either seat 2 or 3 timing out awards
      // the win to seat 1. A matching winner alone cannot identify the clock.
      const wrongSeat = seats > 2 ? 3 : 3 - seat;
      jest.mocked(getGuestGame).mockResolvedValue({
        ...saved,
        finalState: { ...finalState, currentPlayer: wrongSeat },
      });
      await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/i);
    }
  );

  it('rejects an unfinished phase even when the expired seat agrees', async () => {
    const { engine, hook } = start('square8', 2, false);
    await engine.handleHumanCellClick({ x: 0, y: 0 });
    const saved = await saveTimeout(engine, hook, 1);
    jest.mocked(getGuestGame).mockResolvedValue({
      ...saved,
      finalState: { ...saved.finalState, currentPhase: 'movement' },
    });
    await expect(loadGuestReview(saved.id)).rejects.toThrow(/recorded/i);
  });
});

describe('zero actions do not excuse an inconsistent result', () => {
  async function reject(row: LocalGameRecord) {
    jest.mocked(getGuestGame).mockResolvedValue(row);
    await expect(loadGuestReview(row.id)).rejects.toThrow(/recorded|score|winner|timeout|replay/i);
  }

  it.each([
    { swapRuleEnabled: true },
    { ringsPerPlayer: 24 },
    { lpsRoundsRequired: 4 },
    { turnProtocol: 'explicit-v2' as const },
    { scoring: 'multiplier' as const },
    { territoryClaim: 'keep-a-stack' as const },
    { landTarget: 'alone' as const },
    { claimStacks: 'one-player' as const },
    { territoryRules: 'land-target' as const },
    { realMoves: 'played' as const },
    { leaveRing: 'either' as const },
    { boardEdges: 'joined' as const },
    { territoryJoins: 'corners' as const },
  ])('rejects different closing rules %j', async (change) => {
    const row = await save('square8', 2);
    const { finalState } = row;
    await reject({
      ...row,
      finalState: { ...finalState, rulesOptions: { ...finalState.rulesOptions, ...change } },
    });
  });

  it.each([{ lpsRoundsRequired: 4 }, { victoryThreshold: 24 }, { territoryVictoryMinimum: 12 }])(
    'rejects a changed threshold on the final state %j',
    async (change) => {
      const row = await save('hex8', 2);
      await reject({ ...row, finalState: { ...row.finalState, ...change } });
    }
  );

  it('honours a lowered legacy territory target but caps the old majority at the derived minimum', async () => {
    const row = await save('square8', 3);
    const initialState = { ...row.initialState };
    const finalState = { ...row.finalState };
    delete initialState.territoryVictoryMinimum;
    delete finalState.territoryVictoryMinimum;
    // A legacy majority of 33 is capped at the three-player minimum of 22.
    expect(initialState.territoryVictoryThreshold).toBe(33);
    jest.mocked(getGuestGame).mockResolvedValue({
      ...row,
      initialState,
      finalState: { ...finalState, territoryVictoryMinimum: 22 },
    });
    expect((await loadGuestReview(row.id)).boardAt(0)).toEqual(initialState.board);
    await reject({
      ...row,
      initialState,
      finalState: { ...finalState, territoryVictoryThreshold: 21 },
    });
  });

  it('allows the implicit zero score before play but rejects a missing seat or invented points', async () => {
    const row = await save('square8', 2);
    const rulesOptions = { scoring: 'multiplier' as const };
    const initialState = { ...row.initialState, rulesOptions };
    const finalState = { ...row.finalState, rulesOptions: { ...rulesOptions, pointsTarget: 36 } };
    jest.mocked(getGuestGame).mockResolvedValue({ ...row, initialState, finalState });
    expect((await loadGuestReview(row.id)).boardAt(0)).toEqual(initialState.board);
    for (const points of [[0], [0, 1], [0, 0, 0]]) {
      await reject({
        ...row,
        initialState,
        finalState: { ...finalState, turnPoints: { points, ringsAtTurnStart: 0 } },
      });
    }
  });

  it('accepts explicit defaults on an older recording', async () => {
    const row = await save('hex8', 2);
    const initialState = { ...row.initialState };
    delete initialState.rulesOptions;
    jest.mocked(getGuestGame).mockResolvedValue({
      ...row,
      initialState,
      finalState: {
        ...row.finalState,
        rulesOptions: { lpsRoundsRequired: 3, ringsPerPlayer: 18, swapRuleEnabled: false },
      },
    });
    expect((await loadGuestReview(row.id)).boardAt(0)).toEqual(row.initialState.board);
  });

  it('treats null optional settings in saved JSON like omitted ones', async () => {
    const row = await save('square8', 2);
    const rulesOptions = JSON.parse(
      '{"scoring":null,"territoryClaim":null,"boardEdges":null,"territoryJoins":null,"turnProtocol":null,"departureProtocol":null,"lpsRoundsRequired":null}'
    );
    jest.mocked(getGuestGame).mockResolvedValue({
      ...row,
      finalState: {
        ...row.finalState,
        board: { ...row.finalState.board, ...JSON.parse('{"edges":null,"territoryJoins":null}') },
        rulesOptions,
      },
    });
    expect((await loadGuestReview(row.id)).boardAt(0)).toEqual(row.initialState.board);
  });

  it.each([2, 3])('rejects the wrong clock or winner for %i seats', async (seats) => {
    const row = await save('square8', seats);
    const { finalState, metadata } = row;
    await reject({ ...row, finalState: { ...finalState, currentPlayer: 2 } });
    await reject({ ...row, metadata: { ...metadata, winnerPlayerNumber: 1 } });
    await reject({
      ...row,
      metadata: { ...metadata, winnerPlayerNumber: 1 },
      finalState: { ...finalState, winner: 1 },
    });
    const noWinner = { ...finalState };
    delete noWinner.winner;
    await reject({
      ...row,
      metadata: { ...metadata, winnerPlayerNumber: null },
      finalState: noWinner,
    });
  });

  it.each([
    ['square8', 3, 'r185-v1'],
    ['hex8', 4, 'r185-v1'],
    ['square8', 3, 'play-on-v1'],
    ['hex8', 4, 'play-on-v1'],
  ] as const)(
    'rejects an empty %s timeout for %i seats when the final snapshot switches to %s',
    async (board, seats, departureProtocol) => {
      const row = await save(board, seats);
      const { initialState, finalState } = row;
      const opening = {
        ...initialState,
        rulesOptions: { ...initialState.rulesOptions, departureProtocol },
      };
      const ending = {
        ...finalState,
        rulesOptions: { ...finalState.rulesOptions, departureProtocol },
      };
      await reject({ ...row, finalState: ending });
      await reject({ ...row, initialState: opening });
      // Matching headers still require an actual departure action.
      await reject({ ...row, initialState: opening, finalState: ending });
    }
  );

  it('requires explicit empty lists and a completed timeout', async () => {
    const row = await save('hex8', 2);
    const { finalState, metadata } = row;
    for (const victoryReason of [
      'ring_elimination',
      'last_player_standing',
      'game_completed',
      'draw',
      '',
    ]) {
      await reject({ ...row, metadata: { ...metadata, victoryReason } });
    }
    const missing = { ...metadata };
    delete missing.victoryReason;
    await reject({ ...row, metadata: missing });
    await reject({ ...row, moves: undefined } as unknown as LocalGameRecord);
    await reject({ ...row, moves: [{}] });
    for (const moveHistory of [undefined, { length: 0 }]) {
      await reject({
        ...row,
        finalState: { ...finalState, moveHistory },
      } as unknown as LocalGameRecord);
      await reject({
        ...row,
        initialState: { ...row.initialState, moveHistory },
      } as unknown as LocalGameRecord);
    }
    await reject({ ...row, initialState: { ...row.initialState, winner: 1 } });
    await reject({ ...row, finalState: { ...finalState, gameStatus: 'active' } });
    await reject({ ...row, finalState: { ...finalState, currentPhase: 'ring_placement' } });
  });

  it('rejects changed board, identity, holdings, score or AI clock', async () => {
    const row = await save('square8', 2);
    const { initialState, finalState } = row;
    const players = finalState.players;
    const first = players[0];
    const markers = new Map(finalState.board.markers);
    markers.set('0,0', { position: { x: 0, y: 0 }, player: 1, type: 'regular' });
    await reject({
      ...row,
      finalState: { ...finalState, board: { ...finalState.board, markers } },
    });
    await reject({ ...row, finalState: { ...finalState, id: 'other' } });
    await reject({ ...row, finalState: { ...finalState, boardType: 'hex8' } });
    for (const change of [{ ringsInHand: 0 }, { eliminatedRings: 1 }, { playerNumber: 2 }]) {
      await reject({
        ...row,
        finalState: { ...finalState, players: [{ ...first, ...change }, players[1]] },
      });
    }
    const ai = [{ ...first, type: 'ai' as const }, players[1]];
    await reject({
      ...row,
      initialState: { ...initialState, players: ai },
      finalState: { ...finalState, players: ai },
    });
  });
});

describe('new multiplayer saves before any placement', () => {
  it.each([
    ['square8', 3],
    ['hex8', 4],
  ] as const)('records all departures before saving %s for %i', async (board, seats) => {
    const { engine, hook } = start(board, seats, false);
    expect(engine.getGameState().rulesOptions?.departureProtocol).toBe('play-on-v1');
    for (let actor = 1; actor < seats; actor++) {
      expect(engine.forfeitOnTime(actor)).toBe(true);
      await act(async () => {
        hook.rerender();
      });
      if (actor < seats - 1) {
        expect(engine.getGameState()).toMatchObject({
          gameStatus: 'active',
          currentPlayer: actor + 1,
        });
        expect(storeGameLocally).not.toHaveBeenCalled();
      }
    }
    hook.unmount();
    expect(storeGameLocally).toHaveBeenCalledTimes(1);
    const [initialState, finalState, moves, metadata] = jest.mocked(storeGameLocally).mock.calls[0];
    const row = {
      id: 'local',
      initialState,
      finalState,
      moves,
      metadata,
      createdAt: new Date(0).toISOString(),
      synced: false,
    };
    const actors = Array.from({ length: seats - 1 }, (_, i) => i + 1);
    expect(moves).toMatchObject(actors.map((player) => ({ type: 'timeout', player })));
    expect(metadata).toMatchObject({ victoryReason: 'timeout', winnerPlayerNumber: seats });
    jest.mocked(getGuestGame).mockResolvedValue(row);
    const review = await loadGuestReview(row.id);
    expect(review.moves).toEqual(moves);
    for (const actor of actors) {
      expect(review.stateAt?.(actor - 1)).toMatchObject({
        gameStatus: 'active',
        currentPlayer: actor,
      });
    }
    expect(review.stateAt?.(actors.length)).toMatchObject({
      gameStatus: 'completed',
      winner: seats,
    });
    expect(review.boardAt(seats)).toBeNull();
    const legacyEnd = { ...finalState };
    delete legacyEnd.rulesOptions;
    jest.mocked(getGuestGame).mockResolvedValue({ ...row, finalState: legacyEnd });
    await expect(loadGuestReview(row.id)).rejects.toThrow(/recorded/i);

    jest.mocked(getGuestGame).mockResolvedValue({
      ...row,
      moves: [],
      finalState: { ...finalState, moveHistory: [], history: [] },
    });
    await expect(loadGuestReview(row.id)).rejects.toThrow();
  });
});
