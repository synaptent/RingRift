import { act, renderHook } from '@testing-library/react';
import { useBoardPlayback } from '../../../src/client/hooks/useBoardPlayback';
import {
  IDLE,
  receive,
  skipAhead,
  type PlaybackOptions,
} from '../../../src/client/utils/boardPlayback';
import type { GameState, Move } from '../../../src/shared/types/game';
import {
  deserializeGameState,
  serializeGameState,
} from '../../../src/shared/engine/contracts/serialization';
import {
  addMarker,
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
} from '../../utils/fixtures';

// Isolate presentation from move generation. Each claim and payment has its own snapshot.
const mockStates = new Map<Move, GameState>();
jest.mock('../../../src/shared/engine/orchestration/turnOrchestrator', () => ({
  processTurn: (_before: GameState, move: Move) => ({ nextState: mockStates.get(move) }),
}));

function recording(areas: number, computer = true) {
  mockStates.clear();
  const moves: Move[] = [];
  const snapshot = () => {
    const board = createTestBoard('square8');
    const paid = Math.floor(moves.length / 2);
    const filled = [0, 14, 19, 23][Math.ceil(moves.length / 2)];
    for (let i = 0; i < filled; i++) board.collapsedSpaces.set(`${i % 8},${Math.floor(i / 8)}`, 1);
    for (let x = paid; x <= areas; x++) addStack(board, { x, y: 7 }, 1);
    return createTestGameState({
      board,
      currentPhase: 'ring_placement',
      currentPlayer: 2,
      moveHistory: [...moves],
      players: [
        createTestPlayer(1, {
          type: computer ? 'ai' : 'human',
          eliminatedRings: paid,
          territorySpaces: filled,
        }),
        createTestPlayer(2),
      ],
    });
  };
  const start = snapshot();
  for (let x = 0; x < areas; x++) {
    for (const type of ['choose_territory_option', 'eliminate_rings_from_stack'] as const) {
      const move = {
        player: 1,
        type,
        to: { x, y: type === 'choose_territory_option' ? 0 : 7 },
      } as Move;
      moves.push(move);
      mockStates.set(move, snapshot());
    }
  }
  return { start, end: snapshot() };
}

const watching: PlaybackOptions = { motion: true, isLocal: (seat) => seat === 2, rate: 1 };
const practice = { ...watching, practice: true };
function show(areas: number, options: PlaybackOptions, computer = true, over = false) {
  const { start, end } = recording(areas, computer);
  return receive(receive(IDLE, start, false, options), end, over, options);
}
const duration = ({ steps }: ReturnType<typeof show>) =>
  steps.reduce((ms, step) => ms + step.ms, 0);

describe('several claims in one computer turn', () => {
  it('keeps both payments when only the restored territory counter disagrees', () => {
    const { start, end } = recording(2);
    end.players[0].territorySpaces = 0;
    const playing = receive(receive(IDLE, start, false, practice), end, false, practice);
    expect(playing.steps.flatMap(({ claim }) => (claim ? [claim.cells.length] : []))).toEqual([
      14, 5,
    ]);
    expect(playing.steps.filter((step) => step.leaving)).toHaveLength(2);
  });

  it.each(['owner', 'cell'])('rejects a reconstructed claim with a different %s', (change) => {
    const { start, end } = recording(2);
    // Keep both the total and map size fixed. Only the recorded board should be shown.
    if (change === 'owner') end.board.collapsedSpaces.set('0,0', 2);
    else {
      end.board.collapsedSpaces.delete('0,0');
      end.board.collapsedSpaces.set('6,6', 1);
    }
    const playing = receive(receive(IDLE, start, false, practice), end, false, practice);
    expect(playing.steps.some(({ state }) => state.board.collapsedSpaces.get('0,0') === 1)).toBe(
      false
    );
    expect(playing.steps.at(-1)?.state.board.collapsedSpaces).toEqual(end.board.collapsedSpaces);
  });

  it.each(['owner', 'cell'])(
    'does not invent a marker with another %s during catch-up',
    (change) => {
      const { start, end } = recording(2);
      for (const state of mockStates.values()) addMarker(state.board, { x: 4, y: 4 }, 1);
      if (change === 'owner') addMarker(end.board, { x: 4, y: 4 }, 2);
      else addMarker(end.board, { x: 4, y: 5 }, 1);

      const playing = receive(receive(IDLE, start, false, practice), end, false, practice);
      const owners = playing.steps.map(({ state }) => state.board.markers.get('4,4')?.player);
      expect(owners).not.toContain(1);
      expect(playing.steps.at(-1)?.state.board.markers).toEqual(end.board.markers);
    }
  );

  it('sends the departing rings to the credited seat even when the combined score matches', () => {
    const { start, end } = recording(2);
    end.players[0].eliminatedRings = 0;
    end.players[1].eliminatedRings = 2;
    const playing = receive(receive(IDLE, start, false, practice), end, false, practice);
    const rings = playing.steps.flatMap((step) => step.leaving?.rings ?? []);
    expect(rings.map((ring) => ring.creditedTo)).toEqual([2, 2]);
    expect(playing.steps.map((step) => step.state.players[0].eliminatedRings)).not.toContain(1);
  });

  it('retains both claims when the same seats and markers arrive in a different order', () => {
    const { start, end } = recording(2);
    for (const state of mockStates.values()) {
      addMarker(state.board, { x: 4, y: 4 }, 1);
      addMarker(state.board, { x: 5, y: 5 }, 2);
    }
    addMarker(end.board, { x: 5, y: 5 }, 2);
    addMarker(end.board, { x: 4, y: 4 }, 1);
    end.players.reverse();
    // Restore the owners but keep the moves used as keys by the turn double.
    const { board, players } = deserializeGameState(serializeGameState(end));
    const playing = receive(
      receive(IDLE, start, false, practice),
      { ...end, board, players },
      false,
      practice
    );
    expect(playing.steps.flatMap(({ claim }) => (claim ? [claim.cells.length] : []))).toEqual([
      14, 5,
    ]);
  });

  it('settles on the recorded board and credits after a correction with reduced motion', () => {
    const { start, end } = recording(2);
    end.players[0].eliminatedRings = 0;
    end.players[1].eliminatedRings = 2;
    const reduced = { ...practice, motion: false };
    const playing = receive(receive(IDLE, start, false, reduced), end, false, reduced);
    expect(playing.steps.map((step) => step.state.players[0].eliminatedRings)).not.toContain(1);
    expect(playing.steps.at(-1)?.state).toBe(end);
  });

  it('does not animate a marker correction as a recovery before a question', () => {
    const snapshot = () =>
      createTestGameState({ currentPlayer: 1, currentPhase: 'territory_processing' });
    const before = snapshot();
    const after = snapshot();
    addMarker(before.board, { x: 0, y: 0 }, 1);
    addMarker(after.board, { x: 7, y: 7 }, 1);
    const playback = receive(receive(IDLE, before, false, watching), after, false, watching);
    expect(playback.steps.some((step) => step.slide)).toBe(false);
    expect(playback.latest).toBe(after);
  });

  it('lets the player follow each payment, with time to see all 14 cells fill', () => {
    const playing = show(2, practice);
    const fills = playing.steps.flatMap(({ claim }) =>
      claim ? [claim.cells.length * claim.cellMs] : []
    );
    expect(fills).toHaveLength(2);
    expect(fills[0]).toBeCloseTo(1800);
    expect(fills[1]).toBe(800);
    expect(playing.steps.flatMap(({ leaving }) => (leaving ? [leaving.flightMs] : []))).toEqual([
      750, 750,
    ]);
    expect(duration(playing)).toBeGreaterThan(4500);
    expect(duration(playing)).toBeLessThanOrEqual(9000);
    expect(skipAhead(playing)).toMatchObject({ steps: [], latest: playing.latest });
  });

  it('bounds even three areas and keeps their payments in order', () => {
    const playing = show(3, practice);
    expect(duration(playing)).toBeCloseTo(9000);
    expect(
      playing.steps.flatMap(({ leaving }) => (leaving ? [leaving.rings[0].from.x] : []))
    ).toEqual([0, 1, 2]);
  });

  it('preserves ordinary, timed, fast, reduced-motion and final playback', () => {
    expect(duration(show(2, watching))).toBeCloseTo(4500);
    expect(duration(show(2, practice, false))).toBeCloseTo(4500);
    expect(duration(show(2, { ...practice, rate: 2.5 }))).toBeCloseTo(4500);
    const online = show(2, { ...watching, turnLimitMs: 600 });
    expect(duration(online) * online.rush).toBeCloseTo(600);
    expect(duration(show(2, { ...practice, turnLimitMs: 600 }))).toBeCloseTo(4500);
    expect(duration(show(1, practice))).toEqual(duration(show(1, watching)));
    expect(duration(show(2, { ...practice, motion: false }))).toEqual(
      duration(show(2, { ...watching, motion: false }))
    );
    expect(duration(show(2, practice, true, true))).toEqual(
      duration(show(2, watching, true, true))
    );
  });

  it('passes the practice pace through to the board only for the computer', () => {
    jest.useFakeTimers();
    try {
      const { start, end } = recording(2);
      const { result, rerender } = renderHook(
        (state: GameState) =>
          useBoardPlayback(state, { over: false, localSeats: [2], practice: true }),
        { initialProps: start }
      );
      rerender(end);
      act(() => {
        jest.advanceTimersToNextTimer();
      });
      expect(result.current.mover).toBe(1);
      expect(result.current.claim?.highlightMs).toBe(550);
    } finally {
      jest.useRealTimers();
    }
  });
});
