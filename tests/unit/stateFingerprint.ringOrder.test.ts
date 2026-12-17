import {
  fingerprintGameState,
  hashGameState,
  hashGameStateSHA256,
} from '../../src/shared/engine/core';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';

function position(rings: number[]) {
  const state = new CanonicalReplayEngine({
    gameId: 'mixed',
    numPlayers: 2,
    boardType: 'square8',
  }).getState();
  state.board.stacks.set('1,2', {
    position: { x: 1, y: 2 },
    rings,
    stackHeight: rings.length,
    capHeight: 1,
    controllingPlayer: 1,
  });
  return state;
}

it('different buried colours and permutations affect both readable and compact fingerprints', () => {
  for (const [first, second] of [
    [
      [1, 2, 1],
      [1, 2, 2],
    ],
    [
      [1, 2, 2, 1],
      [1, 2, 1, 2],
    ],
  ]) {
    const a = position(first),
      b = position(second);
    expect(hashGameStateSHA256(a)).not.toEqual(hashGameStateSHA256(b));
    expect(fingerprintGameState(a)).not.toEqual(fingerprintGameState(b));
    expect(hashGameState(a)).toEqual(fingerprintGameState(a));
  }
});

it('keeps a winning seat and required action cursors distinct', () => {
  const state = position([1, 2, 1, 2]);
  const movement = { ...state, currentPhase: 'movement' as const };
  const chain = { ...state, currentPhase: 'chain_capture' as const };
  const end = { ...state, currentPhase: 'game_over' as const, gameStatus: 'completed' as const };
  expect(hashGameStateSHA256(movement)).not.toBe(
    hashGameStateSHA256({ ...movement, mustMoveFromStackKey: '1,2' })
  );
  expect(hashGameStateSHA256(chain)).not.toBe(
    hashGameStateSHA256({ ...chain, chainCapturePosition: { x: 1, y: 2 } })
  );
  expect(hashGameStateSHA256({ ...end, winner: 1 })).not.toBe(
    hashGameStateSHA256({ ...end, winner: 2 })
  );
});

import { legacyCheckpointHash } from '../../src/shared/engine/core';
import { matchesCheckpoint } from '../../src/server/services/checkpointHash';

it('verifies full v1 stacks and prevents a v2 checkpoint falling back to v1', () => {
  const state = position([1, 2, 1]);
  const different = position([1, 2, 2]);
  const legacy = {
    _stateHash: legacyCheckpointHash(state),
    board: { stacks: Array.from(state.board.stacks) },
  };
  expect(legacy._stateHash).toBe(legacyCheckpointHash(different));
  expect(matchesCheckpoint(legacy, state)).toBe(true);
  expect(matchesCheckpoint(legacy, different)).toBe(false);
  expect(matchesCheckpoint({ _stateHash: legacy._stateHash }, state)).toBe(false);
  expect(matchesCheckpoint({ ...legacy, _stateHashVersion: 2 }, state)).toBe(false);
  const current = { _stateHashVersion: 2, _stateHash: hashGameStateSHA256(state) };
  expect(matchesCheckpoint(current, state)).toBe(true);
  expect(matchesCheckpoint(current, different)).toBe(false);
  expect(matchesCheckpoint({ ...current, _stateHashVersion: 3 }, state)).toBe(false);
});

it('matches the Python compact key for the initial two-seat square8 position', () => {
  const initial = new CanonicalReplayEngine({
    gameId: 'empty',
    numPlayers: 2,
    boardType: 'square8',
  }).getState();
  expect(hashGameStateSHA256(initial)).toBe('bf3ae9918eceb56e');
});
