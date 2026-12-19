import type { GameState } from '../../src/shared/types/game';
import type { LpsTrackingState } from '../../src/shared/engine/lpsTracking';
import { buildActionDelegates, checkReplayVictory } from '../../src/shared/replay/replayVictory';
import { evaluateVictory, hasAnyRealAction, playerHasMaterial } from '../../src/shared/engine';
import { evaluateLpsVictory, updateLpsTracking } from '../../src/shared/engine/lpsTracking';
import {
  hasAnyPlacementForPlayer,
  hasAnyMovementForPlayer,
  hasAnyCaptureForPlayer,
} from '../../src/shared/engine/turnDelegateHelpers';

// The rules engine is NOT under test here. Every collaborator of replayVictory.ts is mocked, and
// the engine barrel is replaced by a factory listing only the three functions this file imports,
// so the real barrel is never loaded. The states below are narrow literal casts holding only the
// fields replayVictory.ts reads: gameStatus, currentPhase, currentPlayer, mustMoveFromStackKey
// and players[].playerNumber. Extra fields (round, tag) exist only to see them copied.
jest.mock('../../src/shared/engine', () => ({
  evaluateVictory: jest.fn(),
  hasAnyRealAction: jest.fn(),
  playerHasMaterial: jest.fn(),
}));
jest.mock('../../src/shared/engine/lpsTracking', () => ({
  evaluateLpsVictory: jest.fn(),
  updateLpsTracking: jest.fn(),
}));
jest.mock('../../src/shared/engine/turnDelegateHelpers', () => ({
  hasAnyPlacementForPlayer: jest.fn(),
  hasAnyMovementForPlayer: jest.fn(),
  hasAnyCaptureForPlayer: jest.fn(),
}));

// NOTE(owner): importers found with `grep -rn "replayVictory" src scripts tests` (before this
// file existed): src/shared/replay/recordedActions.ts:6 (imports checkReplayVictory, called at
// :116) and scripts/selfplay-db-ts-replay.ts:57 (imports buildActionDelegates, called at :972 and
// :1318). No test imported it.

const mEvaluateVictory = evaluateVictory as jest.Mock;
const mHasAnyRealAction = hasAnyRealAction as jest.Mock;
const mPlayerHasMaterial = playerHasMaterial as jest.Mock;
const mEvaluateLps = evaluateLpsVictory as jest.Mock;
const mUpdateLps = updateLpsTracking as jest.Mock;
const mPlacement = hasAnyPlacementForPlayer as jest.Mock;
const mMovement = hasAnyMovementForPlayer as jest.Mock;
const mCapture = hasAnyCaptureForPlayer as jest.Mock;

const ALL_MOCKS = [
  mEvaluateVictory,
  mHasAnyRealAction,
  mPlayerHasMaterial,
  mEvaluateLps,
  mUpdateLps,
  mPlacement,
  mMovement,
  mCapture,
];

type StateOverrides = Record<string, unknown>;

function makeState(overrides: StateOverrides = {}): GameState {
  return {
    gameStatus: 'active',
    currentPhase: 'ring_placement',
    currentPlayer: 3,
    mustMoveFromStackKey: undefined,
    players: [{ playerNumber: 1 }, { playerNumber: 2 }, { playerNumber: 3 }],
    round: 17,
    tag: 'orig',
    ...overrides,
  } as unknown as GameState;
}

const BEFORE = makeState({ currentPhase: 'movement' });
const LPS = { marker: 'lps-object' } as unknown as LpsTrackingState;

function noCollaboratorCalled(): void {
  for (const m of ALL_MOCKS) expect(m).not.toHaveBeenCalled();
}

describe('checkReplayVictory', () => {
  beforeEach(() => {
    for (const m of ALL_MOCKS) m.mockReset();
  });

  describe('early returns', () => {
    // GameStatus (src/shared/types/game.ts:85) is 'waiting' | 'active' | 'finished' | 'paused' |
    // 'abandoned' | 'completed'; every member except 'active' must return early.
    it.each(['waiting', 'finished', 'paused', 'abandoned', 'completed'])(
      'returns the same state and calls nothing when the game status is %s',
      (gameStatus) => {
        const state = makeState({ gameStatus });
        expect(checkReplayVictory(state, BEFORE, LPS)).toBe(state);
        noCollaboratorCalled();
      }
    );

    it('returns the same state and calls nothing when the phase is not ring_placement', () => {
      const state = makeState({ currentPhase: 'movement' });
      expect(checkReplayVictory(state, BEFORE, LPS)).toBe(state);
      noCollaboratorCalled();
    });

    it('returns the same state and calls nothing when the previous state was already in ring_placement', () => {
      const state = makeState();
      const before = makeState({ currentPhase: 'ring_placement' });
      expect(checkReplayVictory(state, before, LPS)).toBe(state);
      noCollaboratorCalled();
    });

    it('asks evaluateVictory exactly once, with the state, when all three guards pass', () => {
      const state = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: false });

      checkReplayVictory(state, BEFORE, LPS);

      expect(mEvaluateVictory.mock.calls).toStrictEqual([[state]]);
    });
  });

  describe('victory decided by evaluateVictory', () => {
    it('returns a new completed game_over state with winner 2 as current player', () => {
      const state = makeState();
      const snapshot = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: true, winner: 2 });

      const result = checkReplayVictory(state, BEFORE, LPS);

      expect(result).not.toBe(state);
      expect(result).toStrictEqual({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        currentPlayer: 2,
        winner: 2,
        mustMoveFromStackKey: undefined,
        players: [{ playerNumber: 1 }, { playerNumber: 2 }, { playerNumber: 3 }],
        round: 17,
        tag: 'orig',
      });
      expect(state).toStrictEqual(snapshot);
    });

    it('does not run the LPS functions or the material check when the game is over', () => {
      mEvaluateVictory.mockReturnValue({ isGameOver: true, winner: 2 });

      checkReplayVictory(makeState(), BEFORE, LPS);

      expect(mUpdateLps).not.toHaveBeenCalled();
      expect(mEvaluateLps).not.toHaveBeenCalled();
      expect(mPlayerHasMaterial).not.toHaveBeenCalled();
      expect(mHasAnyRealAction).not.toHaveBeenCalled();
    });

    it('completes a draw: winner undefined, current player unchanged, own winner key present', () => {
      const state = makeState({ currentPlayer: 3 });
      mEvaluateVictory.mockReturnValue({ isGameOver: true, winner: undefined });

      const result = checkReplayVictory(state, BEFORE, LPS);

      expect(result).not.toBe(state);
      expect(result.gameStatus).toBe('completed');
      expect(result.currentPhase).toBe('game_over');
      expect(result.winner).toBeUndefined();
      expect(result.currentPlayer).toBe(3);
      expect(Object.prototype.hasOwnProperty.call(result, 'winner')).toBe(true);
      expect(mEvaluateLps).not.toHaveBeenCalled();
    });
  });

  describe('victory decided by last-player-standing', () => {
    it('updates tracking before evaluating, with exactly the documented inputs', () => {
      const state = makeState({ currentPlayer: 2 });
      const log: string[] = [];
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mPlayerHasMaterial.mockImplementation((_s: unknown, pn: number) => pn !== 2);
      mHasAnyRealAction.mockReturnValue(true);
      mUpdateLps.mockImplementation(() => {
        log.push('update');
      });
      mEvaluateLps.mockImplementation(() => {
        log.push('evaluate');
        return { isVictory: true, winner: 1 };
      });

      const result = checkReplayVictory(state, BEFORE, LPS);

      expect(log).toStrictEqual(['update', 'evaluate']);
      expect(mUpdateLps).toHaveBeenCalledTimes(1);
      expect(mUpdateLps.mock.calls[0][0]).toBe(LPS);
      expect(mUpdateLps.mock.calls[0][1]).toStrictEqual({
        currentPlayer: 2,
        activePlayers: [1, 3],
        hasRealAction: true,
      });
      expect(mUpdateLps.mock.calls[0]).toHaveLength(2);
      expect(result).toStrictEqual({
        gameStatus: 'completed',
        currentPhase: 'game_over',
        currentPlayer: 1,
        winner: 1,
        mustMoveFromStackKey: undefined,
        players: [{ playerNumber: 1 }, { playerNumber: 2 }, { playerNumber: 3 }],
        round: 17,
        tag: 'orig',
      });
    });

    it('records hasRealAction false when the current player has no real action', () => {
      const state = makeState({ currentPlayer: 2 });
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mPlayerHasMaterial.mockReturnValue(true);
      mHasAnyRealAction.mockReturnValue(false);
      mEvaluateLps.mockReturnValue({ isVictory: false });

      checkReplayVictory(state, BEFORE, LPS);

      expect(mUpdateLps.mock.calls[0][1]).toStrictEqual({
        currentPlayer: 2,
        activePlayers: [1, 2, 3],
        hasRealAction: false,
      });
      expect(mHasAnyRealAction.mock.calls[0].slice(0, 2)).toStrictEqual([state, 2]);
    });

    it('hands evaluateLpsVictory the state, the tracking object and delegating callbacks', () => {
      const state = makeState({ currentPlayer: 2, mustMoveFromStackKey: '4,5' });
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: false });

      checkReplayVictory(state, BEFORE, LPS);
      mHasAnyRealAction.mockClear();
      mPlayerHasMaterial.mockClear();

      expect(mEvaluateLps).toHaveBeenCalledTimes(1);
      const arg = mEvaluateLps.mock.calls[0][0];
      expect(Object.keys(arg).sort()).toStrictEqual([
        'gameState',
        'hasAnyRealAction',
        'hasMaterial',
        'lps',
      ]);
      expect(arg.gameState).toBe(state);
      expect(arg.lps).toBe(LPS);

      mHasAnyRealAction.mockReturnValue('action-answer');
      expect(arg.hasAnyRealAction(3)).toBe('action-answer');
      expect(mHasAnyRealAction).toHaveBeenCalledTimes(1);
      const call = mHasAnyRealAction.mock.calls[0];
      expect(call).toHaveLength(3);
      expect(call[0]).toBe(state);
      expect(call[1]).toBe(3);
      // The delegates passed on are the ones built for this state.
      mMovement.mockReturnValue('movement-answer');
      expect(call[2].hasMovement(2)).toBe('movement-answer');
      expect(mMovement.mock.calls).toStrictEqual([
        [state, 2, { hasPlacedThisTurn: true, mustMoveFromStackKey: '4,5' }],
      ]);

      mPlayerHasMaterial.mockReturnValue('material-answer');
      expect(arg.hasMaterial(1)).toBe('material-answer');
      expect(mPlayerHasMaterial.mock.calls).toStrictEqual([[state, 1]]);
    });

    it('returns the same state object when last-player-standing finds no victory', () => {
      const state = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: false, winner: 2 });

      expect(checkReplayVictory(state, BEFORE, LPS)).toBe(state);
    });

    it('with isVictory true but no winner, returns the same state object', () => {
      // Line 62: `winner === undefined` while the game is not over returns the input state.
      const state = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: true, winner: undefined });

      expect(checkReplayVictory(state, BEFORE, LPS)).toBe(state);
    });

    it('ignores a winner field on a not-over verdict when last-player-standing finds no victory', () => {
      const state = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: false, winner: 2 });
      mEvaluateLps.mockReturnValue({ isVictory: false });

      expect(checkReplayVictory(state, BEFORE, LPS)).toBe(state);
    });

    it('gives each call its own result when called twice in a row with different verdicts', () => {
      const first = makeState({ tag: 'first' });
      const second = makeState({ tag: 'second' });
      mEvaluateVictory
        .mockReturnValueOnce({ isGameOver: true, winner: 1 })
        .mockReturnValueOnce({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: false });

      const r1 = checkReplayVictory(first, BEFORE, LPS);
      const r2 = checkReplayVictory(second, BEFORE, LPS);

      expect(r1).not.toBe(first);
      expect(r1.winner).toBe(1);
      expect(r2).toBe(second);
      expect(mEvaluateVictory.mock.calls).toStrictEqual([[first], [second]]);
      expect(mUpdateLps).toHaveBeenCalledTimes(1);
    });

    it('ignores a winner on a result whose isVictory is false', () => {
      const state = makeState();
      mEvaluateVictory.mockReturnValue({ isGameOver: false });
      mEvaluateLps.mockReturnValue({ isVictory: false, winner: 1 });

      const result = checkReplayVictory(state, BEFORE, LPS);

      expect(result.gameStatus).toBe('active');
      expect(result.winner).toBeUndefined();
    });
  });
});

describe('buildActionDelegates', () => {
  beforeEach(() => {
    for (const m of ALL_MOCKS) m.mockReset();
  });

  it('hasPlacement forwards (state, pn) only and returns the answer', () => {
    const state = makeState();
    mPlacement.mockReturnValue('placement-answer');

    expect(buildActionDelegates(state).hasPlacement(2)).toBe('placement-answer');

    expect(mPlacement.mock.calls).toStrictEqual([[state, 2]]);
    expect(mPlacement.mock.calls[0][0]).toBe(state);
  });

  it('current player with a stack key set gets hasPlacedThisTurn true and that key', () => {
    const state = makeState({ currentPlayer: 3, mustMoveFromStackKey: '7,8' });
    mMovement.mockReturnValue('movement-answer');
    mCapture.mockReturnValue('capture-answer');
    const delegates = buildActionDelegates(state);

    expect(delegates.hasMovement(3)).toBe('movement-answer');
    expect(delegates.hasCapture(3)).toBe('capture-answer');

    expect(mMovement.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: true, mustMoveFromStackKey: '7,8' }],
    ]);
    expect(mCapture.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: true, mustMoveFromStackKey: '7,8' }],
    ]);
    expect(mMovement.mock.calls[0][0]).toBe(state);
    expect(mCapture.mock.calls[0][0]).toBe(state);
  });

  it('current player with the stack key null gets hasPlacedThisTurn false and an undefined key', () => {
    const state = makeState({ currentPlayer: 3, mustMoveFromStackKey: null });
    const delegates = buildActionDelegates(state);

    delegates.hasMovement(3);
    delegates.hasCapture(3);

    expect(mMovement.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
    expect(mCapture.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
    expect(mMovement.mock.calls[0][2].mustMoveFromStackKey).toBeUndefined();
    expect(mCapture.mock.calls[0][2].mustMoveFromStackKey).toBeUndefined();
  });

  it('current player with an empty-string stack key gets hasPlacedThisTurn false and the empty string', () => {
    const state = makeState({ currentPlayer: 3, mustMoveFromStackKey: '' });
    const delegates = buildActionDelegates(state);

    delegates.hasMovement(3);
    delegates.hasCapture(3);

    expect(mMovement.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: false, mustMoveFromStackKey: '' }],
    ]);
    expect(mCapture.mock.calls).toStrictEqual([
      [state, 3, { hasPlacedThisTurn: false, mustMoveFromStackKey: '' }],
    ]);
  });

  it('another player with a stack key set still gets false and undefined', () => {
    const state = makeState({ currentPlayer: 3, mustMoveFromStackKey: '7,8' });
    const delegates = buildActionDelegates(state);

    delegates.hasMovement(1);
    delegates.hasCapture(2);

    expect(mMovement.mock.calls).toStrictEqual([
      [state, 1, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
    expect(mCapture.mock.calls).toStrictEqual([
      [state, 2, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
  });

  it('another player with the stack key unset gets false and undefined', () => {
    const state = makeState({ currentPlayer: 3, mustMoveFromStackKey: undefined });
    const delegates = buildActionDelegates(state);

    delegates.hasMovement(1);
    delegates.hasCapture(1);

    expect(mMovement.mock.calls).toStrictEqual([
      [state, 1, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
    expect(mCapture.mock.calls).toStrictEqual([
      [state, 1, { hasPlacedThisTurn: false, mustMoveFromStackKey: undefined }],
    ]);
  });

  it('keeps movement and capture separate: each delegate calls only its own helper', () => {
    const state = makeState();
    const delegates = buildActionDelegates(state);

    delegates.hasMovement(1);
    expect(mMovement).toHaveBeenCalledTimes(1);
    expect(mCapture).not.toHaveBeenCalled();
    expect(mPlacement).not.toHaveBeenCalled();

    delegates.hasCapture(1);
    expect(mMovement).toHaveBeenCalledTimes(1);
    expect(mCapture).toHaveBeenCalledTimes(1);
  });
});
