import {
  areasOnOffer,
  describeChain,
  describeRecovery,
  describeJumps,
  describePlacement,
  recoverySkip,
  describeLandings,
  describeLastTurn,
  getTurnGuide,
  whyClaimable,
  type TurnGuideInput,
} from '../../../src/client/components/game/turnGuide';
import { enumerateRecoveryMoves } from '../../../src/shared/engine/aggregates/RecoveryAggregate';
import type {
  BoardState,
  Move,
  PlayerChoice,
  Position,
  RingStack,
} from '../../../src/shared/types/game';
import { addMarker, addStack, createTestGameState, createTestMove } from '../../utils/fixtures';

const base: TurnGuideInput = {
  phase: 'ring_placement',
  actor: { name: 'You', kind: 'you' },
  canPlace: true,
  canMoveNow: false,
  mustSlide: false,
};

const picked = {
  height: 2,
  canLand: true,
  canJump: false,
  canLandOnMarker: false,
};

describe('describePlacement', () => {
  it('keeps a legal skip without promising a slide when a marker is surrounded', () => {
    const state = createTestGameState({ currentPlayer: 1, currentPhase: 'ring_placement' });
    const { board } = state;
    addMarker(board, { x: 0, y: 0 }, 1);
    board.stacks.set('5,2', {
      position: { x: 5, y: 2 },
      controllingPlayer: 2,
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
    });
    const place = { ...createTestMove(), type: 'place_ring' } as const;
    const skip = { ...createTestMove(), type: 'skip_placement' } as const;
    expect(recoverySkip(state, null)).toBeUndefined();
    expect(recoverySkip(state, [place])).toBeUndefined();
    expect(recoverySkip(state, [place, { ...skip, player: 2 }])).toBeUndefined();
    expect(describePlacement(state, [place, skip]).canSlideInstead).toBe(true);
    for (const [x, y] of [
      [0, 1],
      [1, 1],
      [1, 0],
    ] as const)
      addMarker(board, { x, y }, 2);
    expect(recoverySkip(state, [place, skip])).toBe(skip);
    const input = describePlacement(state, [place, skip]);
    expect(input.canSlideInstead).toBe(false);
    expect(getTurnGuide({ ...base, ...input, optionalStep: 'placement' }).text).toContain(
      'no marker move'
    );
    addStack(board, { x: 3, y: 4 }, 1);
    expect(recoverySkip(state, [place, skip])).toBeUndefined();
  });

  it('offers moving instead only with both a legal skip and a stack under your control', () => {
    const state = createTestGameState({ currentPlayer: 2, currentPhase: 'ring_placement' });
    const place = { type: 'place_ring' } as const;
    const skip = { type: 'skip_placement' } as const;
    addStack(state.board, { x: 2, y: 2 }, 1);
    expect(describePlacement(state, [place, skip])).toEqual({
      canPlace: true,
      canMoveNow: false,
      canSlideInstead: false,
    });

    addStack(state.board, { x: 4, y: 4 }, 2);
    expect(describePlacement(state, [place, { type: 'swap_sides' }]).canMoveNow).toBe(false);
    expect(describePlacement(state, [place, skip]).canMoveNow).toBe(true);
  });
});

describe('getTurnGuide', () => {
  it.each(['movement', 'capture', 'chain_capture'] as const)(
    'describes a marker after leaving the top ring behind in %s',
    (phase) => {
      const guide = getTurnGuide({
        ...base,
        phase,
        picked: { ...picked, canLandOnMarker: true },
        leaving: 'It leaves its top ring behind.',
        chain: { from: 'd5', over: ['d4'] },
        jumpOnMarker: true,
      });
      expect(guide.text).toContain('top ring of the stack that lands');
      expect(guide.text).not.toContain('costs your top ring');
    }
  );

  it('keeps the costs, distance and jump instructions with move marks off', () => {
    const hidden = { ...base, showValidTargets: false };
    const step = getTurnGuide({
      ...hidden,
      phase: 'movement',
      picked: { ...picked, canJump: true, canLandOnMarker: true },
    });
    expect(step.title).toContain('2 or more');
    expect(step.text).toContain('Landing on a marker costs your top ring.');
    expect(step.text).toContain('Jumping over a stack takes its top ring.');
    for (const guide of [
      step,
      getTurnGuide(hidden),
      getTurnGuide({ ...hidden, canMoveNow: true }),
      getTurnGuide({ ...hidden, phase: 'capture' }),
      getTurnGuide({ ...hidden, phase: 'chain_capture', chain: { from: 'b3', over: ['b4'] } }),
      getTurnGuide({ ...hidden, mustSlide: true, picked }),
    ]) {
      expect(guide.text).not.toMatch(/marked space/);
    }
    expect(getTurnGuide({ ...base, picked }).text).toBe('Press a marked space.');
  });

  it('asks for a ring when there is nothing to move yet', () => {
    expect(getTurnGuide(base).title).toBe('Your turn: place a ring');
  });

  it('offers both when placing is optional', () => {
    const guide = getTurnGuide({ ...base, canMoveNow: true });
    expect(guide.title).toBe('Your turn: place a ring or move a stack');
    expect(guide.text).toContain('To move instead');
  });

  it('asks for a stack once every ring is on the board', () => {
    const guide = getTurnGuide({ ...base, canPlace: false, canMoveNow: true });
    expect(guide.title).toBe('Your turn: pick a stack');
  });

  it('names the player when several people share the screen', () => {
    const guide = getTurnGuide({ ...base, actor: { name: 'Player 2', kind: 'local' } });
    expect(guide.title).toBe('Player 2: place a ring');
  });

  it('names the player moving a stack when Undo can hand the screen back', () => {
    const guide = getTurnGuide({
      ...base,
      actor: { name: 'Player 2', kind: 'local' },
      phase: 'movement',
      picked,
    });
    expect(guide.title).toBe('Player 2: move 2 or more spaces');
  });

  it('says how far the picked stack must move, and only the costs that apply', () => {
    const plain = getTurnGuide({ ...base, phase: 'movement', picked });
    expect(plain.title).toBe('Now move 2 or more spaces');
    expect(plain.text).toBe('Press a marked space.');

    const risky = getTurnGuide({
      ...base,
      phase: 'movement',
      picked: { ...picked, canJump: true, canLandOnMarker: true },
    });
    expect(risky.text).toContain('takes its top ring');
    expect(risky.text).toContain('costs your top ring');
  });

  it('never leaves a player who can still place without a next step', () => {
    const stuck = { ...picked, canLand: false };
    const addable = getTurnGuide({ ...base, picked: stuck, canAddRing: true });
    expect(addable.title).toBe('Press it again to add a ring');
    expect(addable.text).toMatch(/Or press any other marked space/);
    expect(getTurnGuide({ ...base, picked: stuck }).text).toMatch(/Press a marked space/);
    expect(getTurnGuide({ ...base, phase: 'movement', picked: stuck }).text).toBe(
      'Pick another one.'
    );
  });

  it('says a move is on its way before anything about the stack it left', () => {
    const sent = {
      ...base,
      phase: 'movement' as const,
      picked: { ...picked, canLand: false },
      isSending: true,
    };
    expect(getTurnGuide(sent).title).toBe('Sending your move');
    // Once it is somebody else's turn, or a question arrives, that comes first.
    expect(getTurnGuide({ ...sent, actor: { name: 'Robin', kind: 'remote' } }).title).toBe(
      'Waiting for Robin'
    );
    expect(getTurnGuide({ ...sent, owesRingsFor: 'line' }).title).toBe('Pay for your line');
  });

  it('says a jump is optional only while it is', () => {
    expect(getTurnGuide({ ...base, phase: 'capture', optionalStep: 'capture' }).title).toBe(
      'You can jump a stack'
    );
    expect(getTurnGuide({ ...base, phase: 'chain_capture' }).title).toBe('Keep jumping');
  });

  it('explains a choice of landings according to the phase', () => {
    const choice = { type: 'capture_direction', options: [] } as unknown as PlayerChoice;
    expect(getTurnGuide({ ...base, phase: 'capture', choice }).topic).toBe('capturing');
    expect(getTurnGuide({ ...base, phase: 'chain_capture', choice }).topic).toBe('chain_capture');
  });

  it('warns only for the offered hex jump landings, including with move marks off', () => {
    const state = createTestGameState({
      boardType: 'hex8',
      currentPhase: 'capture',
      currentPlayer: 1,
    });
    const to = { x: 1, y: 0, z: -1 };
    addMarker(state.board, { x: 1, y: 0 }, 1);
    const move = createTestMove(1, { type: 'overtaking_capture', to }) as Move;
    expect(describeJumps(state, [move]).jumpOnMarker).toBe(true);
    expect(describeJumps(state, [{ ...move, player: 2 }]).jumpOnMarker).toBe(false);
    expect(describeJumps(state, [{ ...move, type: 'skip_capture' }]).jumpOnMarker).toBe(false);
    const offer = (landingPosition: Position) => {
      const choice: PlayerChoice = {
        id: 'jump',
        gameId: state.id,
        type: 'capture_direction',
        playerNumber: 1,
        prompt: 'Where?',
        options: [{ targetPosition: { x: 0, y: 0, z: 0 }, landingPosition, capturedCapHeight: 1 }],
      };
      return getTurnGuide({
        ...base,
        phase: 'capture',
        choice,
        showValidTargets: false,
        ...describeJumps(state, [move], choice),
      }).text;
    };
    expect(offer(to)).toContain('Landing on a marker costs your top ring.');
    expect(offer(to)).not.toContain('marked space');
    expect(offer({ x: 2, y: 0, z: -2 })).not.toContain('costs');
  });

  it('names the stack that has to jump again and what it can jump', () => {
    const jump = (x: number, y: number) =>
      ({
        type: 'continue_capture_segment',
        from: { x: 7, y: 2 },
        captureTarget: { x, y },
        to: { x: 0, y: 0 },
      }) as Move;
    const board = { type: 'square8' } as BoardState;
    const text = (moves: Move[]) =>
      getTurnGuide({ ...base, phase: 'chain_capture', chain: describeChain(moves, board) }).text;
    expect(text([jump(4, 5), jump(4, 5)])).toBe(
      'Your stack on h6 has to jump again, over e3. Press a marked space to land there.'
    );
    expect(text([jump(4, 5), jump(7, 5)])).toContain('over e3 or h3.');
    expect(describeChain([], board)).toBeNull();
  });

  it.each([
    ['line', 'Pay for your line', 'top ring leaves'],
    ['territory', 'Pay for your territory', 'All your rings on top'],
    ['forced', 'You are stuck', 'All your rings on top'],
    ['recovery', 'Pay with a buried ring', 'One of your rings inside'],
  ] as const)('states the price of a %s decision', (eliminationContext, title, text) => {
    const choice = {
      type: 'ring_elimination',
      eliminationContext,
      options: [],
    } as unknown as PlayerChoice;
    const guide = getTurnGuide({ ...base, choice });
    expect(guide.title).toBe(title);
    expect(guide.text).toContain(text);
  });

  it('waits for the computer and for people elsewhere without giving orders', () => {
    const computer = getTurnGuide({ ...base, actor: { name: 'Computer', kind: 'computer' } });
    expect(computer).toEqual({ title: 'Computer is thinking', text: '', topic: null });
    const remote = getTurnGuide({ ...base, actor: { name: 'Robin', kind: 'remote' } });
    expect(remote.title).toBe('Waiting for Robin');
  });

  it('explains the marker slide to a player without stacks', () => {
    const guide = getTurnGuide({ ...base, phase: 'movement', canPlace: false, mustSlide: true });
    expect(guide.title).toBe('Your turn: slide a marker');
    expect(guide.topic).toBe('recovery_action');
  });
});

describe('the price of sliding a marker', () => {
  const from = { x: 3, y: 3 };
  const other = { x: 1, y: 2 };
  const slide: Move = {
    ...createTestMove(1, { from, to: { x: 4, y: 3 } }),
    type: 'recovery_slide',
    recoveryMode: 'fallback',
    extractionStacks: ['4,4'],
  };
  const price = (moves: Move[], selected: Position | undefined, showValidTargets = true) =>
    getTurnGuide({
      ...base,
      phase: 'movement',
      canPlace: false,
      showValidTargets,
      ...describeRecovery(moves, selected),
    });

  it('only warns about strikes available from the chosen marker', () => {
    const moves: Move[] = [slide, { ...slide, from: other, recoveryMode: 'stack_strike' }];
    const empty = price(moves, { ...from });
    expect(empty.title).toBe('Slide costs 1 ring');
    expect(empty.text).toContain('A slide costs one buried ring.');
    expect(empty.text).not.toContain('top ring');
    const strike = price(moves, other, false);
    expect(strike.text).toMatch(/one buried ring.*your marker.*top ring/);
    expect(strike.text).not.toContain('marked space');
    expect(price(moves, undefined).title).toBe('Your turn: slide a marker');
  });

  it('only offers a free part when that marker has an overlength line option', () => {
    const paid: Move = { ...slide, recoveryMode: 'line', recoveryOption: 1 };
    const free: Move = { ...paid, recoveryOption: 2, extractionStacks: [] };
    const moves = [paid, free, { ...paid, from: other }];
    expect(price(moves, from).title).toBe('Slide one space');
    expect(price(moves, from).text).toMatch(/part of a longer line for free.*one buried ring/);
    expect(price(moves, other).text).toContain('A slide costs one buried ring.');
    expect(price(moves, other).text).not.toContain('free');
  });

  it('warns when only some landings of the chosen marker have a free part', () => {
    const state = createTestGameState({ currentPlayer: 1, currentPhase: 'movement' });
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    // Four markers through (3,4) and five through (3,2).
    for (const [x, y] of [
      [3, 3],
      [1, 2],
      [2, 2],
      [4, 2],
      [5, 2],
      [1, 4],
      [2, 4],
      [4, 4],
    ] as const)
      addMarker(state.board, { x, y }, 1);
    state.players[0].ringsInHand = 0;
    const moves = enumerateRecoveryMoves(state, 1);
    const options = (y: number) =>
      moves
        .filter((move) => move.from?.x === 3 && move.from.y === 3 && move.to.y === y)
        .map((move) => move.recoveryOption);
    expect(options(4)).toEqual([1]);
    expect(new Set(options(2))).toEqual(new Set([1, 2]));

    const mixed = price(moves, from);
    expect(mixed.title).toBe('Slide costs 1 ring');
    expect(mixed.text).toMatch(/one buried ring, unless.*longer line.*part of it for free/);
    const longer = moves.filter((move) => move.to.y === 2);
    expect(price(longer, from).title).toBe('Slide one space');
  });
});

describe('describeLandings', () => {
  const board = (stacks: string[], markers: string[]) =>
    ({
      stacks: new Map(stacks.map((key) => [key, {}])),
      markers: new Map(markers.map((key) => [key, {}])),
    }) as unknown as Parameters<typeof describeLandings>[0];

  it.each([
    ['square8', { x: 0, y: 0 }, '1,0', { x: 2, y: 0 }, { x: 4, y: 0 }, 'b8 →'],
    ['hex8', { x: -4, y: 0, z: 4 }, '-3,0,3', { x: -2, y: 0, z: 2 }, { x: -1, y: 0, z: 1 }, 'e8 ↘'],
  ] as const)(
    'teaches the jump when every landing crosses the same stack on %s',
    (type, from, over, near, far, label) => {
      const state = { ...board([over], [type === 'square8' ? '4,0' : '-1,0,1']), type };
      const input = {
        ...base,
        phase: 'movement' as const,
        picked: { height: 1, ...describeLandings(state, from, [near, far]) },
      };
      const guide = getTurnGuide(input);
      expect(guide.title).toBe(`Jump over ${label}`);
      expect(guide.topic).toBe('capturing');
      expect(guide.text).toContain('Press a marked space beyond it');
      const hidden = getTurnGuide({ ...input, showValidTargets: false });
      expect(hidden.text).not.toContain('marked space');
      expect(hidden.text).toContain('beyond it');
      expect(hidden.text).toContain('Landing on a marker costs your top ring.');
    }
  );

  it('keeps both directions, distance and placement choices for a stack that can only jump', () => {
    const state = { ...board(['0,2', '2,0'], []), type: 'square8' as const };
    const guide = getTurnGuide({
      ...base,
      picked: {
        height: 3,
        ...describeLandings(state, { x: 0, y: 0 }, [
          { x: 0, y: 4 },
          { x: 4, y: 0 },
        ]),
      },
      canAddRing: true,
      leaving: 'It leaves a marker.',
      showValidTargets: false,
    });
    expect(guide.topic).toBe('capturing');
    expect(guide.text).toContain('a6 ↓ or c8 →');
    expect(guide.text).toContain('at least 3 spaces');
    expect(guide.text).toContain('It leaves a marker.');
    expect(guide.text).toContain('To add a ring instead');
  });

  it('points along the six visible hex rays when the pieces hide their labels', () => {
    const from = { x: 0, y: 0, z: 0 };
    const state = {
      ...board(['0,1,-1', '1,0,-1', '1,-1,0', '0,-1,1', '-1,0,1', '-1,1,0'], []),
      type: 'hex8' as const,
    };
    const options = describeLandings(state, from, [
      { x: 0, y: 2, z: -2 },
      { x: 2, y: 0, z: -2 },
      { x: 2, y: -2, z: 0 },
      { x: 0, y: -2, z: 2 },
      { x: -2, y: 0, z: 2 },
      { x: -2, y: 2, z: 0 },
    ]);
    expect(options.jumpOnlyOver).toEqual(['f5 →', 'e4 ↘', 'd4 ↙', 'd5 ←', 'e6 ↖', 'f6 ↗']);
  });

  it('does not infer a compulsory jump across joined edges or with no landings', () => {
    const from = { x: 0, y: 0 };
    const state = { ...board(['1,0'], []), type: 'square8' as const, edges: 'joined' as const };
    for (const landings of [[], [{ x: 7, y: 0 }]]) {
      const guide = getTurnGuide({
        ...base,
        phase: 'movement',
        picked: { height: 1, ...describeLandings(state, from, landings) },
      });
      expect(guide.topic).toBe('stack_movement');
    }
  });

  it('notices a jump and a marker on a square board', () => {
    const from = { x: 0, y: 0 };
    expect(describeLandings(board(['0,0', '2,2'], ['0,3']), from, [{ x: 0, y: 2 }])).toEqual({
      canLand: true,
      canJump: false,
      canLandOnMarker: false,
    });
    expect(
      describeLandings(board(['0,0', '2,2'], ['0,3']), from, [
        { x: 4, y: 4 },
        { x: 0, y: 3 },
      ])
    ).toEqual({ canLand: true, canJump: true, canLandOnMarker: true });
  });

  it('follows the lines of a hex board', () => {
    const from = { x: 0, y: 0, z: 0 };
    expect(
      describeLandings(board(['0,0,0', '1,-1,0'], []), from, [{ x: 3, y: -3, z: 0 }]).canJump
    ).toBe(true);
  });
});

describe('describeLastTurn', () => {
  const move = (player: number, type: Move['type'], extra: Partial<Move> = {}) =>
    ({ player, type, ...extra }) as Move;
  const nameOf = (player: number) => (player === 2 ? 'Computer' : 'You');

  it.each([
    [1, 2, 'You got stuck and lost rings.'],
    [2, 1, 'Computer got stuck and lost rings.'],
  ] as const)('explains forced elimination for seat %i', (player, acting, expected) => {
    expect(describeLastTurn([move(player, 'forced_elimination')], acting, nameOf)).toBe(expected);
  });

  it('says nothing before anybody has moved', () => {
    expect(describeLastTurn([], 1, nameOf)).toBeNull();
    expect(describeLastTurn([move(1, 'place_ring')], 1, nameOf)).toBeNull();
  });

  it('puts one whole turn into one sentence', () => {
    const moves = [
      move(1, 'place_ring'),
      move(1, 'move_stack'),
      move(2, 'place_ring', { placementCount: 2 }),
      move(2, 'move_stack'),
      move(2, 'overtaking_capture'),
      move(2, 'continue_capture_segment'),
      move(2, 'no_line_action'),
      move(2, 'no_territory_action'),
    ];
    expect(describeLastTurn(moves, 1, nameOf)).toBe(
      'Computer placed 2 rings, moved a stack and jumped 2 stacks.'
    );
  });

  it('names the chooser in the new first seat while the second colour is still to play', () => {
    const moves = [move(1, 'place_ring'), move(1, 'move_stack'), move(2, 'swap_sides')];
    expect(describeLastTurn(moves, 2, nameOf)).toBe('You swapped colours.');
    const passed = [...moves, move(2, 'no_placement_action')];
    expect(describeLastTurn(passed, 2, nameOf)).toBe('You swapped colours.');
    expect(describeLastTurn([...moves, move(2, 'place_ring')], 2, nameOf)).toBeNull();
  });

  it('reports the opening player’s reply after the swap, even though both actions use seat two', () => {
    const moves = [
      move(1, 'place_ring'),
      move(1, 'move_stack'),
      move(2, 'swap_sides'),
      move(2, 'place_ring', { placementCount: 2 }),
      move(2, 'move_stack'),
      move(2, 'no_line_action'),
      move(2, 'no_territory_action'),
    ];
    expect(describeLastTurn(moves, 1, nameOf)).toBe('Computer placed 2 rings and moved a stack.');
    expect(describeLastTurn([...moves, move(1, 'place_ring')], 1, nameOf)).toBeNull();
  });

  it('drops the last turn once the player has begun their own', () => {
    const moves = [move(2, 'skip_placement'), move(2, 'move_stack')];
    expect(describeLastTurn(moves, 1, nameOf)).toBe('Computer moved a stack.');
    expect(describeLastTurn([...moves, move(1, 'place_ring')], 1, nameOf)).toBeNull();
  });

  it('keeps the last turn when the player only had a step to pass over', () => {
    const moves = [move(2, 'move_stack'), move(1, 'no_placement_action')];
    expect(describeLastTurn(moves, 1, nameOf)).toBe('Computer moved a stack.');
  });

  it('explains a sacrificed marker even after the next player has passed a step', () => {
    const turn = [
      move(2, 'no_placement_action'),
      move(2, 'recovery_slide', { recoveryMode: 'stack_strike' }),
      move(2, 'no_line_action'),
      move(2, 'skip_territory_processing'),
      move(1, 'no_placement_action'),
    ];
    expect(describeLastTurn(turn, 1, nameOf)).toBe(
      'Computer sacrificed a marker and a buried ring to remove a top ring.'
    );
  });

  it('distinguishes a declined recovery from a forced pass', () => {
    const turn = [
      move(2, 'skip_recovery'),
      move(2, 'no_line_action'),
      move(2, 'no_territory_action'),
    ];
    expect(describeLastTurn(turn, 1, nameOf)).toBe('Computer declined recovery.');
  });

  it.each(['line', 'fallback'] as const)('keeps the marker slide for %s', (recoveryMode) => {
    const turn = [move(2, 'recovery_slide', { recoveryMode })];
    expect(describeLastTurn(turn, 1, nameOf)).toBe('Computer slid a marker.');
  });

  it('distinguishes skipping placement with no move left from a forced pass', () => {
    const rest = [
      move(2, 'no_movement_action'),
      move(2, 'no_line_action'),
      move(2, 'no_territory_action'),
    ];
    expect(describeLastTurn([move(2, 'skip_placement'), ...rest], 1, nameOf)).toBe(
      'Computer skipped placing and had no move left.'
    );
    expect(describeLastTurn([move(2, 'no_placement_action'), ...rest], 1, nameOf)).toBe(
      'Computer could not move.'
    );
  });

  it('reports a turn without any action', () => {
    expect(describeLastTurn([move(2, 'no_movement_action')], 1, nameOf)).toBe(
      'Computer could not move.'
    );
  });

  it('names a player who left, next to the turn before', () => {
    const name = (player: number) => `P${player}`;
    const turn = [move(1, 'place_ring'), move(1, 'move_stack')];
    // In their own turn, half done.
    const own = [...turn, move(2, 'place_ring'), move(2, 'timeout')];
    expect(describeLastTurn(own, 3, name)).toBe(
      'P1 placed 1 ring and moved a stack. P2 ran out of time.'
    );
    // During the turn of player 1, who is not to move next.
    const two = [...turn, move(3, 'resign'), move(2, 'resign')];
    expect(describeLastTurn(two, 4, name)).toBe(
      'P1 placed 1 ring and moved a stack. P3 left the game. P2 left the game.'
    );
    expect(describeLastTurn([...turn, move(2, 'resign')], 1, name)).toBe('P2 left the game.');
    expect(describeLastTurn([...own, move(3, 'place_ring')], 3, name)).toBeNull();
  });
});

describe('whyClaimable', () => {
  const names: Record<number, string> = { 1: 'You', 2: 'Computer 2', 3: 'Computer 3' };
  const nameOf = (player: number) => names[player];
  // Rings are listed from the top down.
  const boardWith = (stacks: Array<[string, number[]]>) => ({
    stacks: new Map(
      stacks.map(([key, rings]) => {
        const [x, y] = key.split(',').map(Number);
        const stack: RingStack = {
          position: { x, y },
          rings,
          stackHeight: rings.length,
          capHeight: 1,
          controllingPlayer: rings[0],
        };
        return [key, stack];
      })
    ),
  });
  const corner: Position[] = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
  ];
  const far: Position[] = [{ x: 7, y: 7 }];

  it('names the player with no stack inside', () => {
    const board = boardWith([
      ['0,0', [2]],
      ['5,5', [1]],
    ]);
    expect(whyClaimable(board, [corner], nameOf)).toBe(
      'This area can be claimed: it is walled off and you have no stack inside.'
    );
  });

  it('says so when nobody is inside', () => {
    const board = boardWith([
      ['5,5', [1]],
      ['4,4', [2]],
    ]);
    expect(whyClaimable(board, [corner, far], nameOf)).toBe(
      'These areas can be claimed: they are walled off and nobody has a stack inside.'
    );
  });

  it('explains a player whose rings are all buried', () => {
    // Players 1 and 2 are both inside, so only the buried player 3 makes this claimable.
    const board = boardWith([
      ['0,0', [2]],
      ['1,0', [1, 3]],
      ['5,5', [1]],
    ]);
    expect(whyClaimable(board, [corner], nameOf)).toBe(
      'This area can be claimed: it is walled off and Computer 3 has only buried rings.'
    );
  });

  it('states the rule when areas qualify for different reasons', () => {
    const board = boardWith([
      ['0,0', [2]],
      ['7,7', [1]],
    ]);
    expect(whyClaimable(board, [corner, far], nameOf)).toMatch(/somebody with rings on the board/);
  });

  it('gives no reason it cannot back up', () => {
    const everyoneInside = boardWith([
      ['0,0', [2]],
      ['1,0', [1]],
    ]);
    expect(whyClaimable(everyoneInside, [corner], nameOf)).toBeNull();
    expect(whyClaimable(everyoneInside, [], nameOf)).toBeNull();
    expect(whyClaimable(everyoneInside, [[]], nameOf)).toBeNull();
  });

  it('reaches the guide, and leaves the way out aside', () => {
    const choice = {
      type: 'region_order',
      options: [
        { regionId: 'a', size: 2, representativePosition: corner[0], moveId: 'a', spaces: corner },
        { regionId: 'skip', size: 0, representativePosition: corner[0], moveId: 'skip' },
      ],
    } as unknown as PlayerChoice;
    expect(areasOnOffer(choice)).toEqual([corner]);
    const guide = getTurnGuide({
      ...base,
      choice,
      optionalStep: 'territory',
      claimReason: 'Because.',
    });
    expect(guide.title).toBe('You can claim an area');
    expect(guide.text).toMatch(/^Because\. Press a marked area/);
  });
});
