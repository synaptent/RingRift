/**
 * Unit tests for useGameSoundEffects.
 *
 * Only useGameSounds is mocked: it returns four jest.fn()s with stable
 * identities that all push to one shared call log (mockCallLog). The real
 * getGameEndSoundType and the real hook run. No audio is created.
 *
 * NOTE(owner): the move-sound effect carries the comment "Play sound for each
 * new move" (src/client/hooks/useGameSoundEffects.ts:165), but it reads only
 * moveHistory[currentLength - 1] (:168). The test "plays one sound, for the
 * last move only, when three moves arrive in one render" shows that a history
 * that grows by three in one render plays exactly one sound, for the last
 * move. Whether that is intended was not established here.
 *
 * NOTE(owner): on first mount with a non-empty moveHistory the hook plays the
 * sound of the last move, because the length memory starts at 0 (:108, :163).
 * Likewise state -> null -> same state plays it again, because the null state
 * resets the memory to 0 (:158). Both are pinned below as observed.
 *
 * NOTE(owner): the game-end effect's dependency list is
 * [victoryState, currentUserId, playGameEndSound] (:202). myPlayerNumber, which
 * the body passes to getGameEndSoundType (:197), is not in it, and
 * currentUserId, which the body never reads, is. With ordinary (unmutated)
 * results, changing either alone plays nothing in the cases run: a sound
 * already played, or a result with no winner. Mutating a no-winner result in
 * place to add a winner makes the difference visible: changing only
 * myPlayerNumber then plays nothing, while changing only currentUserId plays
 * the sound (two tests below). Whether a caller ever mutates a result in place
 * was not checked.
 *
 * NOTE(owner): a new result object with the same content as one already
 * sounded plays nothing, because gameEndSoundPlayedRef stays true until
 * victoryState is null (:193-195, :188). Pinned below as observed.
 *
 * @jest-environment jsdom
 */

import { renderHook } from '@testing-library/react';
import { useGameSoundEffects } from '../../src/client/hooks/useGameSoundEffects';
import type {
  GamePhase,
  GameResult,
  GameState,
  GameStatus,
  Move,
  MoveType,
} from '../../src/shared/types/game';

// One log for every sound call, in the order the hook made them.
const mockCallLog: unknown[][] = [];

function makeSounds() {
  return {
    playMoveSound: jest.fn((...args: unknown[]) => {
      mockCallLog.push(['move', ...args]);
    }),
    playTurnStartSound: jest.fn((...args: unknown[]) => {
      mockCallLog.push(['turn', ...args]);
    }),
    playGameEndSound: jest.fn((...args: unknown[]) => {
      mockCallLog.push(['end', ...args]);
    }),
    playPhaseChangeSound: jest.fn((...args: unknown[]) => {
      mockCallLog.push(['phase', ...args]);
    }),
  };
}

let mockActiveSounds = makeSounds();

jest.mock('../../src/client/hooks/useGameSounds', () => ({
  ...jest.requireActual('../../src/client/hooks/useGameSounds'),
  useGameSounds: () => mockActiveSounds,
}));

type Props = {
  gameState: GameState | null;
  victoryState: GameResult | null;
  currentUserId: string | undefined;
  myPlayerNumber: number | undefined;
};

type StateFields = Pick<
  GameState,
  'id' | 'currentPhase' | 'currentPlayer' | 'gameStatus' | 'moveHistory'
>;

function makeMove(type: MoveType): Move {
  return {
    id: 'move-1',
    type,
    player: 1,
    to: { x: 2, y: 3 },
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  };
}

// The hook reads only id, currentPhase, currentPlayer, gameStatus and moveHistory
// from the state. A full GameState needs a board, players and many fields that
// play no part here, so the fields are built as a typed Pick and widened
// with a cast.
function makeState(overrides: Partial<StateFields> = {}): GameState {
  const fields: StateFields = {
    id: 'game-a',
    currentPhase: 'movement',
    currentPlayer: 1,
    gameStatus: 'active',
    moveHistory: [],
    ...overrides,
  };
  return fields as GameState;
}

// Same as makeState but with moveHistory missing at runtime. The cast goes through
// unknown because GameState.moveHistory is a required array in the type; the hook
// guards against it being absent (useGameSoundEffects.ts:157), so the test builds
// that shape on purpose.
function makeStateWithoutHistory(): GameState {
  const fields: Omit<StateFields, 'moveHistory'> = {
    id: 'game-a',
    currentPhase: 'movement',
    currentPlayer: 1,
    gameStatus: 'active',
  };
  return fields as unknown as GameState;
}

// The hook reads only reason and winner from the result. finalScore is filled
// with empty literals to satisfy the type.
function makeResult(reason: GameResult['reason'], winner?: number): GameResult {
  const result: GameResult = {
    reason,
    finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
  };
  if (winner !== undefined) {
    result.winner = winner;
  }
  return result;
}

const BASE_PROPS: Props = {
  gameState: makeState(),
  victoryState: null,
  currentUserId: undefined,
  myPlayerNumber: 2,
};

function setup(overrides: Partial<Props> = {}) {
  const initialProps: Props = { ...BASE_PROPS, ...overrides };
  // The hook's options type does not accept an explicit undefined for the two optional
  // fields (exactOptionalPropertyTypes), so an undefined value is passed as an absent key.
  const hook = renderHook(
    (props: Props) =>
      useGameSoundEffects({
        gameState: props.gameState,
        victoryState: props.victoryState,
        ...(props.currentUserId !== undefined ? { currentUserId: props.currentUserId } : {}),
        ...(props.myPlayerNumber !== undefined ? { myPlayerNumber: props.myPlayerNumber } : {}),
      }),
    { initialProps }
  );
  return { initialProps, ...hook };
}

beforeEach(() => {
  mockCallLog.length = 0;
  mockActiveSounds = makeSounds();
});

describe('useGameSoundEffects', () => {
  describe('game identity', () => {
    it('does not announce a change of phase or turn across different games', () => {
      const { initialProps, rerender } = setup();
      const next = makeState({ id: 'game-b', currentPhase: 'capture', currentPlayer: 2 });
      rerender({ ...initialProps, gameState: next });
      expect(mockCallLog).toStrictEqual([]);

      rerender({ ...initialProps, gameState: makeState({ id: next.id }) });
      rerender({ ...initialProps, gameState: next });
      expect(mockCallLog).toStrictEqual([['phase'], ['phase'], ['turn']]);
    });

    it('tracks the new game even when only its id and moves changed', () => {
      const { initialProps, rerender } = setup({
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });
      const next = makeState({ id: 'game-b', moveHistory: [makeMove('move_stack')] });
      rerender({ ...initialProps, gameState: next });
      rerender({
        ...initialProps,
        gameState: { ...next, currentPhase: 'capture', currentPlayer: 2 },
      });
      expect(mockCallLog).toStrictEqual([
        ['move', 'place_ring', false],
        ['move', 'move_stack', false],
        ['phase'],
        ['turn'],
      ]);
    });

    it('plays one result per finished game even with the same winner', () => {
      const { initialProps, rerender } = setup({
        gameState: makeState({ gameStatus: 'completed' }),
        victoryState: makeResult('ring_elimination', 2),
      });
      const next = makeState({ id: 'game-b', gameStatus: 'completed' });
      rerender({ ...initialProps, gameState: next });
      rerender({ ...initialProps, gameState: null });
      rerender({
        ...initialProps,
        gameState: next,
        victoryState: makeResult('ring_elimination', 2),
      });
      expect(mockCallLog).toStrictEqual([
        ['end', 'victory'],
        ['end', 'victory'],
      ]);
    });
  });

  describe('phase change sound', () => {
    it('plays nothing on first mount with a state', () => {
      setup();

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays one phase sound with no arguments when currentPhase changes', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'capture' }) });

      expect(mockCallLog).toStrictEqual([['phase']]);
    });

    it('plays one phase sound per change across two changes in a row', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'capture' }) });
      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'line_processing' }) });

      expect(mockCallLog).toStrictEqual([['phase'], ['phase']]);
    });

    it('plays nothing for a new state object with the same phase', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'movement' }) });
      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'movement' }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing when the state goes to null and comes back with a different phase', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: null });
      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'capture' }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays again on the first change after the state came back from null', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: null });
      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'capture' }) });
      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'line_processing' }) });

      expect(mockCallLog).toStrictEqual([['phase']]);
    });

    it('plays nothing when mounted with a null state and the first state arrives', () => {
      const { rerender, initialProps } = setup({ gameState: null });

      rerender({ ...initialProps, gameState: makeState({ currentPhase: 'capture' }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it.each<GamePhase>([
      'ring_placement',
      'capture',
      'chain_capture',
      'line_processing',
      'territory_processing',
      'forced_elimination',
      'game_over',
    ])('plays one phase sound for a change from movement to %s', (phase) => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPhase: phase }) });

      expect(mockCallLog).toStrictEqual([['phase']]);
    });
  });

  describe('turn start sound', () => {
    // One row per GameStatus member (src/shared/types/game.ts:85, six members).
    // The Record type makes the compiler reject a missing member. The value is
    // the literal number of turn sounds expected when the player changes to
    // myPlayerNumber while the status is that member.
    const TURN_SOUNDS_BY_STATUS: Record<GameStatus, number> = {
      waiting: 0,
      active: 1,
      finished: 0,
      paused: 0,
      abandoned: 0,
      completed: 0,
    };

    it('lists six statuses in the table', () => {
      expect(Object.keys(TURN_SOUNDS_BY_STATUS).sort()).toStrictEqual([
        'abandoned',
        'active',
        'completed',
        'finished',
        'paused',
        'waiting',
      ]);
    });

    it.each(Object.entries(TURN_SOUNDS_BY_STATUS))(
      'when the player changes to mine and the status is %s, plays %i turn sounds',
      (status, expectedCount) => {
        const { rerender, initialProps } = setup();

        rerender({
          ...initialProps,
          gameState: makeState({ currentPlayer: 2, gameStatus: status as GameStatus }),
        });

        const expected = expectedCount === 1 ? [['turn']] : [];
        expect(mockCallLog).toStrictEqual(expected);
      }
    );

    it('plays nothing on first mount even when it is already my turn', () => {
      setup({ gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing when the player changes to someone other than me', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 3 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing when a new state keeps the same player', () => {
      const { rerender, initialProps } = setup({ gameState: makeState({ currentPlayer: 2 }) });

      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });
      rerender({
        ...initialProps,
        gameState: makeState({ currentPlayer: 2, gameStatus: 'paused' }),
      });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing when the status goes from paused to active with the same player', () => {
      const { rerender, initialProps } = setup({
        gameState: makeState({ currentPlayer: 2, gameStatus: 'paused' }),
      });

      rerender({
        ...initialProps,
        gameState: makeState({ currentPlayer: 2, gameStatus: 'active' }),
      });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays one turn sound each time the turn comes back to me', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });
      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 1 }) });
      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([['turn'], ['turn']]);
    });

    it('plays nothing when the state goes to null and comes back on my turn', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, gameState: null });
      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing without a myPlayerNumber, whatever the player does', () => {
      const { rerender, initialProps } = setup({ myPlayerNumber: undefined });

      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });
      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 1 }) });
      rerender({ ...initialProps, gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('forgets the previous player when myPlayerNumber becomes undefined', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, myPlayerNumber: undefined });
      rerender({
        ...initialProps,
        myPlayerNumber: undefined,
        gameState: makeState({ currentPlayer: 2 }),
      });
      rerender({ ...initialProps, myPlayerNumber: 2, gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays nothing when myPlayerNumber arrives on a different player than the one seen while it was undefined', () => {
      const { rerender, initialProps } = setup({ myPlayerNumber: undefined });

      rerender({ ...initialProps, myPlayerNumber: 2, gameState: makeState({ currentPlayer: 2 }) });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('first sounds when the turn comes back after myPlayerNumber was set while it was already my turn', () => {
      const { rerender, initialProps } = setup({
        myPlayerNumber: undefined,
        gameState: makeState({ currentPlayer: 2 }),
      });

      rerender({ ...initialProps, myPlayerNumber: 2 });
      expect(mockCallLog).toStrictEqual([]);

      rerender({ ...initialProps, myPlayerNumber: 2, gameState: makeState({ currentPlayer: 1 }) });
      expect(mockCallLog).toStrictEqual([]);

      rerender({ ...initialProps, myPlayerNumber: 2, gameState: makeState({ currentPlayer: 2 }) });
      expect(mockCallLog).toStrictEqual([['turn']]);
    });
  });

  describe('move sound', () => {
    // One row per member of MoveType: 21 CanonicalMoveType members
    // (src/shared/types/game.ts:106-160) plus 6 LegacyMoveType members
    // (:96-104) = 27, counted by hand from those lines. Typing the table as
    // Record<MoveType, ...> makes the compiler reject a missing member (and an
    // unknown one). Values are literals: the sound the hook should play (null
    // = silent) and the isCapture flag it should pass.
    const MOVE_TABLE: Record<MoveType, { sound: string | null; isCapture: boolean }> = {
      place_ring: { sound: 'place_ring', isCapture: false },
      skip_placement: { sound: null, isCapture: false },
      no_placement_action: { sound: null, isCapture: false },
      move_stack: { sound: 'move_stack', isCapture: false },
      overtaking_capture: { sound: 'capture', isCapture: true },
      continue_capture_segment: { sound: 'chain_capture', isCapture: true },
      swap_sides: { sound: null, isCapture: false },
      process_line: { sound: 'process_line', isCapture: false },
      choose_line_option: { sound: 'process_line', isCapture: false },
      choose_territory_option: { sound: 'process_territory', isCapture: false },
      skip_territory_processing: { sound: null, isCapture: false },
      no_territory_action: { sound: null, isCapture: false },
      no_line_action: { sound: null, isCapture: false },
      eliminate_rings_from_stack: { sound: 'eliminate_ring', isCapture: false },
      no_movement_action: { sound: null, isCapture: false },
      skip_capture: { sound: null, isCapture: false },
      forced_elimination: { sound: 'eliminate_ring', isCapture: false },
      recovery_slide: { sound: null, isCapture: false },
      skip_recovery: { sound: null, isCapture: false },
      resign: { sound: null, isCapture: false },
      timeout: { sound: null, isCapture: false },
      move_ring: { sound: 'move_stack', isCapture: false },
      build_stack: { sound: 'move_stack', isCapture: false },
      choose_line_reward: { sound: 'process_line', isCapture: false },
      process_territory_region: { sound: 'process_territory', isCapture: false },
      line_formation: { sound: 'process_line', isCapture: false },
      territory_claim: { sound: 'process_territory', isCapture: false },
    };

    it('has 27 rows, one per MoveType member', () => {
      expect(Object.keys(MOVE_TABLE)).toHaveLength(27);
    });

    it.each(Object.entries(MOVE_TABLE))(
      'a single appended %s move plays the mapped sound (or none)',
      (type, expected) => {
        const { rerender, initialProps } = setup();

        rerender({
          ...initialProps,
          gameState: makeState({ moveHistory: [makeMove(type as MoveType)] }),
        });

        const expectedLog =
          expected.sound === null ? [] : [['move', expected.sound, expected.isCapture]];
        expect(mockCallLog).toStrictEqual(expectedLog);
      }
    );

    it('plays one sound, for the last move only, when three moves arrive in one render', () => {
      const { rerender, initialProps } = setup();

      rerender({
        ...initialProps,
        gameState: makeState({
          moveHistory: [
            makeMove('place_ring'),
            makeMove('move_stack'),
            makeMove('overtaking_capture'),
          ],
        }),
      });

      expect(mockCallLog).toStrictEqual([['move', 'capture', true]]);
    });

    it('plays nothing for three new moves when the last one is silent', () => {
      const { rerender, initialProps } = setup();

      rerender({
        ...initialProps,
        gameState: makeState({
          moveHistory: [makeMove('place_ring'), makeMove('move_stack'), makeMove('skip_capture')],
        }),
      });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays once per append across two appends in a row', () => {
      const { rerender, initialProps } = setup();

      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });
      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring'), makeMove('move_stack')] }),
      });

      expect(mockCallLog).toStrictEqual([
        ['move', 'place_ring', false],
        ['move', 'move_stack', false],
      ]);
    });

    it('plays nothing when the history shrinks, then once for the next single append', () => {
      const { rerender, initialProps } = setup();
      rerender({
        ...initialProps,
        gameState: makeState({
          moveHistory: [
            makeMove('place_ring'),
            makeMove('move_stack'),
            makeMove('overtaking_capture'),
          ],
        }),
      });
      expect(mockCallLog).toStrictEqual([['move', 'capture', true]]);

      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });
      expect(mockCallLog).toStrictEqual([['move', 'capture', true]]);

      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring'), makeMove('process_line')] }),
      });
      expect(mockCallLog).toStrictEqual([
        ['move', 'capture', true],
        ['move', 'process_line', false],
      ]);
    });

    it('plays nothing when the last move is replaced by a different one at the same length', () => {
      const { rerender, initialProps } = setup({
        gameState: makeState({ moveHistory: [] }),
      });
      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });
      expect(mockCallLog).toStrictEqual([['move', 'place_ring', false]]);

      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('move_stack')] }),
      });

      expect(mockCallLog).toStrictEqual([['move', 'place_ring', false]]);
    });

    it('plays the last move on first mount with a non-empty history', () => {
      setup({
        gameState: makeState({ moveHistory: [makeMove('place_ring'), makeMove('move_stack')] }),
      });

      expect(mockCallLog).toStrictEqual([['move', 'move_stack', false]]);
    });

    it('plays the last move again when the state goes to null and the same history returns', () => {
      const history = [makeMove('place_ring'), makeMove('move_stack')];
      const { rerender, initialProps } = setup({ gameState: makeState({ moveHistory: history }) });

      rerender({ ...initialProps, gameState: null });
      rerender({ ...initialProps, gameState: makeState({ moveHistory: history }) });

      expect(mockCallLog).toStrictEqual([
        ['move', 'move_stack', false],
        ['move', 'move_stack', false],
      ]);
    });

    it('plays nothing and does not throw for a state with no moveHistory', () => {
      expect(() => setup({ gameState: makeStateWithoutHistory() })).not.toThrow();

      expect(mockCallLog).toStrictEqual([]);
    });

    it('treats a state with no moveHistory like null: the memory resets to 0', () => {
      const { rerender, initialProps } = setup();
      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });

      rerender({ ...initialProps, gameState: makeStateWithoutHistory() });
      rerender({
        ...initialProps,
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });

      expect(mockCallLog).toStrictEqual([
        ['move', 'place_ring', false],
        ['move', 'place_ring', false],
      ]);
    });

    it('plays nothing new when the sound functions are replaced and the history is unchanged', () => {
      const { rerender, initialProps } = setup();
      rerender({
        ...initialProps,
        gameState: makeState({
          currentPhase: 'capture',
          currentPlayer: 2,
          moveHistory: [makeMove('place_ring'), makeMove('move_stack')],
        }),
        victoryState: makeResult('ring_elimination', 2),
      });
      expect(mockCallLog).toStrictEqual([
        ['phase'],
        ['turn'],
        ['move', 'move_stack', false],
        ['end', 'victory'],
      ]);

      mockActiveSounds = makeSounds();
      rerender({
        ...initialProps,
        gameState: makeState({
          currentPhase: 'capture',
          currentPlayer: 2,
          moveHistory: [makeMove('place_ring'), makeMove('move_stack')],
        }),
        victoryState: makeResult('ring_elimination', 2),
      });

      expect(mockCallLog).toStrictEqual([
        ['phase'],
        ['turn'],
        ['move', 'move_stack', false],
        ['end', 'victory'],
      ]);
    });
  });

  describe('game end sound', () => {
    it('plays victory when the winner is my player number', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 2) });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays defeat when the winner is another player', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 1) });

      expect(mockCallLog).toStrictEqual([['end', 'defeat']]);
    });

    it('plays draw for a draw result', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, victoryState: makeResult('draw') });

      expect(mockCallLog).toStrictEqual([['end', 'draw']]);
    });

    it('plays victory for any winner when there is no myPlayerNumber', () => {
      const { rerender, initialProps } = setup({ myPlayerNumber: undefined });

      rerender({ ...initialProps, victoryState: makeResult('territory_control', 1) });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing when there is no winner and the reason is not draw', () => {
      const { rerender, initialProps } = setup();

      rerender({ ...initialProps, victoryState: makeResult('abandonment') });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays when the hook is mounted with a result already present', () => {
      setup({ victoryState: makeResult('ring_elimination', 2) });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing more when the same result object is rendered again', () => {
      const result = makeResult('ring_elimination', 2);
      const { rerender, initialProps } = setup({ victoryState: result });

      rerender({ ...initialProps, victoryState: result });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing more for a new result object with equal content', () => {
      const { rerender, initialProps } = setup({
        victoryState: makeResult('ring_elimination', 2),
      });

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 2) });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing more for a new result object with a different winner', () => {
      const { rerender, initialProps } = setup({
        victoryState: makeResult('ring_elimination', 2),
      });

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 1) });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays again when the result goes to null and a result comes back', () => {
      const { rerender, initialProps } = setup({
        victoryState: makeResult('ring_elimination', 2),
      });

      rerender({ ...initialProps, victoryState: null });
      expect(mockCallLog).toStrictEqual([['end', 'victory']]);

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 1) });
      expect(mockCallLog).toStrictEqual([
        ['end', 'victory'],
        ['end', 'defeat'],
      ]);
    });

    it('plays when a winner result follows a no-winner result that played nothing', () => {
      const { rerender, initialProps } = setup({ victoryState: makeResult('abandonment') });
      expect(mockCallLog).toStrictEqual([]);

      rerender({ ...initialProps, victoryState: makeResult('ring_elimination', 1) });

      expect(mockCallLog).toStrictEqual([['end', 'defeat']]);
    });

    it('plays nothing more when only myPlayerNumber changes after the sound played', () => {
      const { rerender, initialProps } = setup({
        victoryState: makeResult('ring_elimination', 2),
      });

      rerender({ ...initialProps, myPlayerNumber: 1 });
      rerender({ ...initialProps, myPlayerNumber: undefined });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing more when only currentUserId changes after the sound played', () => {
      const { rerender, initialProps } = setup({
        victoryState: makeResult('ring_elimination', 2),
      });

      rerender({ ...initialProps, currentUserId: 'user-a' });
      rerender({ ...initialProps, currentUserId: 'user-b' });

      expect(mockCallLog).toStrictEqual([['end', 'victory']]);
    });

    it('plays nothing when myPlayerNumber alone changes after a no-winner result gained a winner in place', () => {
      const result = makeResult('abandonment');
      const { rerender, initialProps } = setup({ victoryState: result });
      result.winner = 1;

      rerender({ ...initialProps, victoryState: result, myPlayerNumber: 1 });

      expect(mockCallLog).toStrictEqual([]);
    });

    it('plays defeat when currentUserId alone changes after a no-winner result gained a winner in place', () => {
      const result = makeResult('abandonment');
      const { rerender, initialProps } = setup({ victoryState: result });
      result.winner = 1;

      rerender({ ...initialProps, victoryState: result, currentUserId: 'user-a' });

      expect(mockCallLog).toStrictEqual([['end', 'defeat']]);
    });

    it('plays nothing when only myPlayerNumber or currentUserId change under a no-winner result', () => {
      const { rerender, initialProps } = setup({ victoryState: makeResult('abandonment') });

      rerender({ ...initialProps, myPlayerNumber: 1 });
      rerender({ ...initialProps, myPlayerNumber: 1, currentUserId: 'user-a' });

      expect(mockCallLog).toStrictEqual([]);
    });
  });

  describe('several changes in one render', () => {
    it('calls phase, turn, move, then end, in that order', () => {
      const { rerender, initialProps } = setup();

      rerender({
        ...initialProps,
        gameState: makeState({
          currentPhase: 'capture',
          currentPlayer: 2,
          moveHistory: [makeMove('overtaking_capture')],
        }),
        victoryState: makeResult('ring_elimination', 2),
      });

      expect(mockCallLog).toStrictEqual([
        ['phase'],
        ['turn'],
        ['move', 'capture', true],
        ['end', 'victory'],
      ]);
    });
  });

  describe('return value and unmount', () => {
    it('returns undefined', () => {
      const { result } = setup();

      expect(result.current).toBeUndefined();
    });

    it('makes no sound call on unmount', () => {
      const { unmount } = setup({
        gameState: makeState({ moveHistory: [makeMove('place_ring')] }),
      });
      expect(mockCallLog).toStrictEqual([['move', 'place_ring', false]]);

      unmount();

      expect(mockCallLog).toStrictEqual([['move', 'place_ring', false]]);
    });
  });
});
