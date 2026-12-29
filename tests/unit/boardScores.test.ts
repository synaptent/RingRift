import {
  boardPoints,
  sameBoardPoints,
  samePlaybackOwners,
  sameTerritory,
  territoryBySeat,
} from '../../src/client/utils/boardScores';
import { toHUDViewModel } from '../../src/client/adapters/gameViewModels';
import { addMarker, createTestGameState, createTestMove } from '../utils/fixtures';

function position(points?: number[], moved = true) {
  return Object.assign(createTestGameState({ numPlayers: 2, gameStatus: 'active' }), {
    rulesOptions: { scoring: 'multiplier' as const, pointsTarget: 48 },
    moveHistory: moved ? [createTestMove(1)] : [],
    ...(points && { turnPoints: { points, ringsAtTurnStart: 0 } }),
  });
}
function panelPoints(points?: number[], moved = true) {
  const hud = toHUDViewModel(position(points, moved), {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
  });
  return hud.players.map((player) => player.points);
}

describe('points in the live player panels', () => {
  it('starts at zero before any moves', () =>
    expect(panelPoints(undefined, false)).toEqual([0, 0]));
  it.each(['claim', 'board credit', 'player territory count'] as const)(
    'does not turn a missing score into zero after a %s survives a history gap',
    (evidence) => {
      const state = position(undefined, false);
      if (evidence === 'claim') state.board.collapsedSpaces.set('3,4', 1);
      if (evidence === 'board credit') state.board.eliminatedRings[1] = 2;
      if (evidence === 'player territory count') state.players[0].territorySpaces = 1;
      const totals = () =>
        toHUDViewModel(state, {
          connectionStatus: 'connected',
          lastHeartbeatAt: null,
          isSpectator: false,
        }).players.map((p) => p.points);
      expect(totals()).toEqual([undefined, undefined]);
      expect(sameBoardPoints(state, position([0, 0], false))).toBe(false);
      Object.assign(state, { turnPoints: { points: [0, 0], ringsAtTurnStart: 0 } });
      expect(totals()).toEqual([0, 0]);
    }
  );

  it('keeps a genuine zero after departures before play, but not after the first placed ring', () => {
    const state = createTestGameState({ numPlayers: 4, gameStatus: 'active', currentPlayer: 3 });
    Object.assign(state, {
      rulesOptions: { scoring: 'multiplier', departureProtocol: 'play-on-v1' },
    });
    state.moveHistory = [
      { ...createTestMove(1), type: 'timeout' },
      { ...createTestMove(2, { moveNumber: 2 }), type: 'resign' },
    ];
    expect(boardPoints(state)).toEqual([0, 0, 0, 0]);
    state.moveHistory.push({ ...createTestMove(3, { moveNumber: 3 }), type: 'place_ring' });
    expect(boardPoints(state)).toBeUndefined();
  });

  it('does not mistake a partial history row for a departure before play', () => {
    const state = position(undefined, false);
    Object.assign(state, { history: [{ moveNumber: 1 }] });
    expect(boardPoints(state)).toBeUndefined();
  });

  it('does not infer an opening score from a missing move in a restored timeline', () => {
    const state = position(undefined, false);
    Object.assign(state, { moveHistory: [null] });
    expect(boardPoints(state)).toBeUndefined();
  });

  it('preserves an earned score and a real zero', () =>
    expect(panelPoints([0, 15])).toEqual([0, 15]));
  it('does not invent a zero on a restored board missing the totals', () =>
    expect(panelPoints()).toEqual([undefined, undefined]));
  it.each([[7], [7, -1], [7, 2.5], [7, 0, 1]].map((points) => ({ points })))(
    'withholds incomplete or invalid totals %j',
    ({ points }) => {
      expect(panelPoints(points)).toEqual([undefined, undefined]);
    }
  );

  it('aligns a previous award with the displayed seat order without rewriting the record', () => {
    const state = position([9, 2]);
    expect(boardPoints(state, [...state.players].reverse())).toEqual([2, 9]);
    expect(state.turnPoints?.points).toEqual([9, 2]);
  });
  it('distinguishes reassigned points from a reordered roster', () => {
    const original = position([7, 2]);
    const reordered = position([2, 7]);
    expect(sameBoardPoints(original, reordered)).toBe(false);
    reordered.players = [...reordered.players].reverse();
    expect(sameBoardPoints(original, reordered)).toBe(true);
  });

  it('separates missing scores, real zeroes and the classic display', () => {
    expect(sameBoardPoints(position(), position())).toBe(true);
    expect(sameBoardPoints(position(), position([0, 0]))).toBe(false);
    expect(sameBoardPoints(position(undefined, false), position([0, 0]))).toBe(true);
    expect(sameBoardPoints(position(), createTestGameState())).toBe(false);
  });

  it('leaves a classic board on the rings display', () => {
    const classic = createTestGameState({ numPlayers: 2 });
    expect(boardPoints(classic)).toBeUndefined();
  });
});

it('keeps a late snapshot without move rows distinct from the opening', () => {
  const state = position(undefined, false);
  state.players[0].eliminatedRings = 5;
  state.totalRingsEliminated = 5;
  expect(boardPoints(state)).toBeUndefined();
});

describe('territory shared by the player panels and playback', () => {
  it('uses the saved counters only when a legacy board has no map of claims', () => {
    const state = position();
    state.players[0].territorySpaces = 7;
    expect(territoryBySeat(state).size).toBe(0);
    Reflect.deleteProperty(state.board, 'collapsedSpaces');
    expect(territoryBySeat(state).get(1)).toBe(7);
  });

  it('compares cells and owners independently of map order and saved counters', () => {
    const a = position();
    const b = position();
    a.board.collapsedSpaces = new Map([
      ['0,0', 1],
      ['0,1', 2],
    ]);
    b.board.collapsedSpaces = new Map([
      ['0,1', 2],
      ['0,0', 1],
    ]);
    b.players[0].territorySpaces = 9;
    expect(sameTerritory(a, b)).toBe(true);
    expect(territoryBySeat(b).get(1)).toBe(1);
    b.board.collapsedSpaces = new Map([
      ['0,0', 2],
      ['0,1', 1],
    ]);
    expect(sameTerritory(a, b)).toBe(false);
    b.board.collapsedSpaces.clear();
    expect(sameTerritory(a, b)).toBe(false);
    expect(territoryBySeat(b).size).toBe(0);
    expect(b.players[0].territorySpaces).toBe(9);
  });
});

describe('matching the recorded position after playing through a bundle', () => {
  it('matches by seat and ignores the roster order, clocks and cached territory', () => {
    const a = fourSeats();
    const b = fourSeats();
    b.players.reverse();
    b.players[0].timeRemaining = 1;
    b.players[0].territorySpaces = 3;
    expect(samePlaybackOwners(a, b)).toBe(true);
  });

  it('checks the seat that earned each elimination, including a fourth seat', () => {
    const changed = fourSeats();
    changed.players[3].eliminatedRings--;
    changed.players[2].eliminatedRings++;
    expect(samePlaybackOwners(fourSeats(), changed)).toBe(false);
  });

  it('checks the marker drawn on a hex even when the marker count is unchanged', () => {
    const changed = fourSeats();
    addMarker(changed.board, { x: 0, y: 1, z: -1 }, 2);
    expect(samePlaybackOwners(fourSeats(), changed)).toBe(false);
    addMarker(changed.board, { x: 0, y: 1, z: -1 }, 3, 'collapsed');
    expect(samePlaybackOwners(fourSeats(), changed)).toBe(false);
  });

  function fourSeats() {
    const state = createTestGameState({ numPlayers: 4, boardType: 'hex8' });
    addMarker(state.board, { x: 0, y: 1, z: -1 }, 3);
    state.players[3].eliminatedRings = 2;
    return state;
  }
});
