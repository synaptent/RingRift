import {
  describeChain,
  describeLandings,
  describeLastTurn,
  getTurnGuide,
  type TurnGuideInput,
} from '../../../src/client/components/game/turnGuide';
import type { BoardState, Move, PlayerChoice } from '../../../src/shared/types/game';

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

describe('getTurnGuide', () => {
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

  it('says a jump is optional only while it is', () => {
    expect(getTurnGuide({ ...base, phase: 'capture', optionalStep: 'capture' }).title).toBe(
      'You can jump a stack'
    );
    expect(getTurnGuide({ ...base, phase: 'chain_capture' }).title).toBe('Keep jumping');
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

describe('describeLandings', () => {
  const board = (stacks: string[], markers: string[]) =>
    ({
      stacks: new Map(stacks.map((key) => [key, {}])),
      markers: new Map(markers.map((key) => [key, {}])),
    }) as unknown as Parameters<typeof describeLandings>[0];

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

  it('drops the last turn once the player has begun their own', () => {
    const moves = [move(2, 'skip_placement'), move(2, 'move_stack')];
    expect(describeLastTurn(moves, 1, nameOf)).toBe('Computer moved a stack.');
    expect(describeLastTurn([...moves, move(1, 'place_ring')], 1, nameOf)).toBeNull();
  });

  it('keeps the last turn when the player only had a step to pass over', () => {
    const moves = [move(2, 'move_stack'), move(1, 'no_placement_action')];
    expect(describeLastTurn(moves, 1, nameOf)).toBe('Computer moved a stack.');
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
