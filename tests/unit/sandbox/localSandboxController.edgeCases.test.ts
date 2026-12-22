import {
  createInitialLocalSandboxState,
  handleLocalSandboxCellClick,
  type LocalSandboxState,
} from '../../../src/client/sandbox/localSandboxController';

describe('localSandboxController edge cases', () => {
  it('rejects ring placement on out-of-bounds positions and collapsed spaces', () => {
    const state = createInitialLocalSandboxState({ boardType: 'square8', numPlayers: 2 });
    state.board.collapsedSpaces.set('2,2', 1);

    const afterOutOfBounds = handleLocalSandboxCellClick(state, { x: -1, y: 0 });
    expect(afterOutOfBounds).toBe(state);
    expect(afterOutOfBounds.board.stacks.size).toBe(0);

    const afterOutOfBoundsHigh = handleLocalSandboxCellClick(state, { x: 8, y: 8 });
    expect(afterOutOfBoundsHigh).toBe(state);
    expect(afterOutOfBoundsHigh.board.stacks.size).toBe(0);

    const afterCollapsed = handleLocalSandboxCellClick(state, { x: 2, y: 2 });
    expect(afterCollapsed).toBe(state);
    expect(afterCollapsed.board.stacks.size).toBe(0);
  });

  it('skips exhausted players during ring placement so 3-player placement cannot stall', () => {
    const base = createInitialLocalSandboxState({ boardType: 'square8', numPlayers: 3 });
    const state: LocalSandboxState = {
      ...base,
      players: [
        { ...base.players[0], ringsInHand: 1 },
        { ...base.players[1], ringsInHand: 0 },
        { ...base.players[2], ringsInHand: 1 },
      ],
      currentPlayer: 1,
      currentPhase: 'ring_placement',
    };

    const next = handleLocalSandboxCellClick(state, { x: 0, y: 0 });
    expect(next.currentPhase).toBe('ring_placement');
    expect(next.currentPlayer).toBe(3);

    const afterP3 = handleLocalSandboxCellClick(next, { x: 1, y: 0 });
    expect(afterP3.currentPhase).toBe('movement');
  });

  it('rejects out-of-bounds and non-collinear movement clicks in movement phase', () => {
    const base = createInitialLocalSandboxState({ boardType: 'square8', numPlayers: 2 });
    base.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [1],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 1,
    });
    const state: LocalSandboxState = {
      ...base,
      currentPhase: 'movement',
      currentPlayer: 1,
      selectedStack: { x: 0, y: 0 },
    };

    // Knight-like non-collinear move must be rejected
    const afterKnight = handleLocalSandboxCellClick(state, { x: 1, y: 2 });
    expect(afterKnight).toBe(state);
    expect(afterKnight.board.stacks.has('0,0')).toBe(true);
    expect(afterKnight.board.stacks.has('1,2')).toBe(false);

    // Out-of-bounds orthogonal move must be rejected
    const afterOob = handleLocalSandboxCellClick(state, { x: 0, y: 9 });
    expect(afterOob).toBe(state);
    expect(afterOob.board.stacks.has('0,0')).toBe(true);

    // Valid diagonal unobstructed ray move succeeds
    const afterDiag = handleLocalSandboxCellClick(state, { x: 3, y: 3 });
    expect(afterDiag.board.stacks.has('0,0')).toBe(false);
    expect(afterDiag.board.stacks.has('3,3')).toBe(true);
    expect(afterDiag.currentPlayer).toBe(2);
  });

  it('handles zero-player state safely without throwing TypeError', () => {
    const emptyState = createInitialLocalSandboxState({ boardType: 'square8', numPlayers: 0 });
    expect(() => handleLocalSandboxCellClick(emptyState, { x: 0, y: 0 })).not.toThrow();
    expect(handleLocalSandboxCellClick(emptyState, { x: 0, y: 0 })).toBe(emptyState);
  });
});
