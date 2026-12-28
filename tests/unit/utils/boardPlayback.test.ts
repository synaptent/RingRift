/**
 * What the board plays between two game states: every space claimed and every ring
 * out is shown once, totals only move when the board shows why, and the board
 * always ends on the real position.
 */
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { boardPoints } from '../../../src/client/utils/boardScores';
import {
  IDLE,
  advance,
  receive,
  settle,
  skipAhead,
  type Playback,
  type PlaybackOptions,
  type PlaybackStep,
} from '../../../src/client/utils/boardPlayback';
import type { BoardType, GameState, PlayerChoice } from '../../../src/shared/types/game';

const watching: PlaybackOptions = { motion: true, isLocal: () => false, rate: 1 };

/** Every state of one game played at random. */
async function playGame(boardType: BoardType, numPlayers: number, seed: number) {
  let r = seed * 7919 + 17;
  const next = () => (r = (Math.imul(r, 1664525) + 1013904223) >>> 0) >>> 8;
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers, playerKinds: Array(numPlayers).fill('human') },
    interactionHandler: {
      requestChoice: async (choice: PlayerChoice) =>
        ({
          choiceId: choice.id,
          playerNumber: choice.playerNumber,
          choiceType: choice.type,
          selectedOption: choice.options[0],
        }) as never,
    },
    traceMode: false,
  });
  const states = [engine.getGameState()];
  for (let i = 0; i < 1500 && states[states.length - 1].gameStatus === 'active'; i++) {
    const moves = engine.getValidMoves(states[states.length - 1].currentPlayer);
    if (moves.length === 0) break;
    await engine.applyCanonicalMove(moves[next() % moves.length]);
    states.push(engine.getGameState());
  }
  return states;
}

/** Play a list of updates to the end, one at a time, and collect what was shown. */
function watch(updates: readonly GameState[], options = watching) {
  let playback: Playback = receive(IDLE, updates[0], false, options);
  return updates.slice(1).map((state) => {
    const before = playback.latest as GameState;
    playback = receive(playback, state, state.gameStatus !== 'active', options);
    const steps: (PlaybackStep & { scale: number })[] = [];
    while (playback.steps.length > 0) {
      steps.push({ ...playback.steps[0], scale: playback.scale });
      playback = advance(playback, playback.steps[0].id, options);
    }
    return { before, after: state, steps };
  });
}

const totals = (state: GameState) =>
  state.players.map((p) => [p.eliminatedRings, p.territorySpaces] as const);
const sum = (state: GameState, i: 0 | 1) => totals(state).reduce((n, t) => n + t[i], 0);

/** Whole turns, as a server or a person's own move delivers them. */
const byTurn = (states: readonly GameState[]) =>
  states.filter(
    (state, i) =>
      i === 0 || i === states.length - 1 || state.currentPlayer !== states[i - 1].currentPlayer
  );

const problems: string[] = [];
function check(states: readonly GameState[], label: string) {
  let claims = 0;
  let departures = 0;
  for (const { before, after, steps } of watch(states)) {
    const where = `${label} after ${after.moveHistory.length} moves`;
    const filled = steps.flatMap(({ claim }) => claim?.cells ?? []);
    const newSpaces = after.board.collapsedSpaces.size - before.board.collapsedSpaces.size;
    if (filled.length !== newSpaces)
      problems.push(`${where}: ${filled.length} of ${newSpaces} filled`);
    const left = steps.flatMap(({ leaving }) => leaving?.rings ?? []);
    const out = sum(after, 0) - sum(before, 0);
    if (left.length !== out) problems.push(`${where}: ${left.length} of ${out} rings left`);
    steps.forEach((step, i) => {
      for (const key of step.state.board.stacks.keys())
        if (step.state.board.markers.has(key)) problems.push(`${where}: a marker under a stack`);
      // Totals never run ahead of the board and never fall back.
      const earlier = i === 0 ? before : steps[i - 1].state;
      for (const kind of [0, 1] as const) {
        if (sum(step.state, kind) < sum(earlier, kind)) problems.push(`${where}: a total fell`);
      }
      if (
        step.kind === 'claim' &&
        sum(step.state, 1) > sum(after, 1) - (step.claim?.cells.length ?? 0)
      )
        problems.push(`${where}: territory counted before it was filled`);
      if (
        step.kind === 'leave' &&
        sum(step.state, 0) > sum(after, 0) - (step.leaving?.rings.length ?? 0)
      )
        problems.push(`${where}: rings counted before they left`);
    });
    claims += filled.length;
    departures += left.length;
  }
  return { claims, departures };
}

describe('a recovery that strikes a stack', () => {
  // The ring on top is struck out, and the lowest one pays for the recovery.
  it.each([
    ['the whole stack goes', [2, 1], undefined],
    ['part of the stack stays', [2, 2, 1], [2]],
  ])('draws no marker there when %s', async (_case, struck, left) => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: { requestChoice: jest.fn() },
    });
    const start = engine.getGameState();
    const markers = new Map(
      Object.entries({ '2,6': 1, '3,5': 1, '1,1': 1, '6,7': 1, '4,1': 2, '4,4': 2 }).map(
        ([key, player]) => {
          const [x, y] = key.split(',').map(Number);
          return [key, { player, position: { x, y }, type: 'regular' as const }];
        }
      )
    );
    const stacks = new Map(
      [
        { position: { x: 5, y: 6 }, rings: struck },
        { position: { x: 7, y: 3 }, rings: [2, 2] },
      ].map(({ position, rings }) => [
        `${position.x},${position.y}`,
        {
          position,
          rings,
          stackHeight: rings.length,
          capHeight: rings.filter((ring) => ring === 2).length,
          controllingPlayer: 2,
        },
      ])
    );
    engine['gameState'] = {
      ...start,
      players: start.players.map((player) => ({ ...player, ringsInHand: 0 })),
      board: { ...start.board, markers, stacks },
      currentPlayer: 1,
      currentPhase: 'movement',
    };
    const before = engine.getGameState();
    const move = engine
      .getValidMoves(1)
      .find(({ type, from, to }) => type === 'recovery_slide' && from?.x === 6 && to?.y === 6);
    expect(move?.to).toEqual({ x: 5, y: 6 });
    await engine.applyCanonicalMove(move!);
    const after = engine.getGameState();
    expect(after.board.stacks.get('5,6')?.rings).toEqual(left);

    const [{ steps }] = watch([before, after]);
    expect(steps.map((step) => step.kind)).toEqual(expect.arrayContaining(['slide', 'leave']));
    expect(steps.filter((step) => step.state.board.markers.has('5,6'))).toEqual([]);
    expect(steps[steps.length - 1].state.board.stacks.get('5,6')?.rings).toEqual(left);
  });
});

describe('a whole game on the board', () => {
  const boards: [BoardType, number][] = [
    ['square8', 2],
    ['square8', 3],
    ['hex8', 2],
    ['hex8', 4],
  ];
  it.each(boards)(
    'shows every claim and every ring out on %s with %i players',
    async (board, n) => {
      problems.length = 0;
      const states = await playGame(board, n, 3);
      expect(states[states.length - 1].gameStatus).not.toBe('active');
      const single = check(states, 'move by move');
      const turns = check(byTurn(states), 'turn by turn');
      expect(problems).toEqual([]);
      expect(turns).toEqual(single);
      expect(single.claims).toBeGreaterThan(0);
      expect(single.departures).toBeGreaterThan(0);

      // The turn that ended the game: the winning move at half speed, all of it within
      // six seconds, then the final position rests.
      const last = watch(byTurn(states)).at(-1)?.steps ?? [];
      expect(last.at(-1)).toMatchObject({ kind: 'rest', scale: 1 });
      const final = last.filter((step) => step.finalScale !== undefined && step.kind !== 'hold');
      expect(final.length).toBeGreaterThan(0);
      const time = final.reduce((ms, step) => ms + step.ms * step.scale, 0);
      expect(time).toBeLessThanOrEqual(6001);
      const winning = final.filter((step) => step.slide).at(-1);
      if (winning) expect(winning.scale).toBe(2);
    }
  );
});

describe('taking in new states', () => {
  let states: GameState[];
  beforeAll(async () => {
    states = await playGame('square8', 2, 1);
  });
  const idle = () => receive(IDLE, states[0], false, watching);

  it.each([true, false])(
    'keeps missing totals unknown across a bundled turn with motion %s',
    (motion) => {
      const [, first, second] = byTurn(states);
      const rulesOptions = {
        ...first.rulesOptions,
        scoring: 'multiplier' as const,
        pointsTarget: 48,
      };
      const before: GameState = { ...first, rulesOptions };
      delete before.turnPoints;
      const after: GameState = {
        ...second,
        rulesOptions,
        turnPoints: { points: [7, 3], ringsAtTurnStart: 0 },
      };
      const [{ steps }] = watch([before, after], { ...watching, motion });
      expect(steps.map(({ kind }) => kind)).toEqual(expect.arrayContaining(['place', 'slide']));
      for (const step of steps) expect(boardPoints(step.state)).toBeUndefined();
      expect(boardPoints(after)).toEqual([7, 3]);
    }
  );

  it('does not fall far behind when turns arrive all at once', async () => {
    for (const [board, n] of [
      ['square8', 2],
      ['hex8', 4],
    ] as const) {
      const turns = byTurn(await playGame(board, n, 2));
      let playback = receive(IDLE, turns[0], false, watching);
      for (const state of turns.slice(1)) {
        const [shown] = playback.steps;
        playback = receive(playback, state, state.gameStatus !== 'active', watching);
        const newest = playback.steps[playback.steps.length - 1];
        const from = playback.steps.map((step) => step.player !== newest.player).lastIndexOf(true);
        if (state.gameStatus !== 'active') break;
        const older = playback.steps.slice(playback.steps[0] === shown ? 1 : 0, from + 1);
        const time = older.reduce((ms, step) => ms + step.ms * (step.catchUp ?? 1), 0);
        expect(time).toBeLessThanOrEqual(3001);
      }
      // The turns before the one that ended the game, and then that turn.
      const { steps } = playback;
      const waiting = steps.slice(1).filter((step) => step.kind !== 'rest' && !step.finalScale);
      const time = waiting.reduce((ms, step) => ms + step.ms * (step.catchUp ?? 1), 0);
      expect(time).toBeLessThanOrEqual(1501);
    }
  });

  it('starts over instead of playing for another game, an undo or a branch', () => {
    const later = receive(idle(), states[1], false, watching);
    expect(later.steps.length).toBeGreaterThan(0);
    const undone = receive(later, states[0], false, watching);
    expect(undone).toMatchObject({ latest: states[0], steps: [] });
    const other = { ...states[2], id: 'another-game' };
    expect(receive(later, other, false, watching)).toMatchObject({ latest: other, steps: [] });
    const branch = {
      ...states[2],
      moveHistory: states[2].moveHistory.map((m) => ({ ...m, to: { x: 7, y: 7 } })),
    };
    expect(receive(later, branch, false, watching).steps).toEqual([]);
  });

  it('shows a game that is already over, and a long catch-up, straight away', () => {
    const last = states[states.length - 1];
    expect(receive(IDLE, last, true, watching).steps).toEqual([]);
    const caughtUp = receive(idle(), states[60], false, watching);
    expect(caughtUp.latest).toBe(states[60]);
    expect(caughtUp.steps).toEqual([]);
  });

  it('only rests on the position when a player resigns', () => {
    const state = states[20];
    const resigned = {
      ...state,
      gameStatus: 'completed' as const,
      moveHistory: [...state.moveHistory, { ...state.moveHistory[0], type: 'resign' as const }],
    };
    const { steps } = receive(receive(IDLE, state, false, watching), resigned, true, watching);
    expect(steps.map((step) => step.kind)).toEqual(['rest']);
  });

  it('plays faster when turns pile up, and drops the oldest when far behind', () => {
    let playback = idle();
    for (const state of byTurn(states).slice(1, 5)) {
      playback = receive(playback, state, false, watching);
    }
    const next = advance(playback, playback.steps[0].id, watching);
    expect(next.scale).toBeLessThan(1);
    for (const state of byTurn(states).slice(5, 20)) {
      playback = receive(playback, state, false, watching);
    }
    expect(new Set(playback.steps.map((step) => step.player)).size).toBeLessThanOrEqual(2);
    expect(playback.steps.length).toBeLessThan(40);
  });

  it('skips to the final position, then to the result', () => {
    const turns = byTurn(states);
    const last = turns[turns.length - 1];
    let playback = receive(IDLE, turns[turns.length - 2], false, watching);
    playback = skipAhead(receive(playback, last, true, watching));
    expect(playback.steps.map((step) => step.kind)).toEqual(['rest']);
    expect(playback.steps[0].state).toBe(last);
    expect(playback.trace?.settled).toBe(true);
    expect(skipAhead(playback).steps).toEqual([]);
  });

  it('keeps the pauses and leaves out the movement when motion is reduced', () => {
    for (const { steps } of watch(byTurn(states), { ...watching, motion: false })) {
      expect(steps.some((step) => step.leaving)).toBe(false);
      expect(steps.every((step) => !step.claim || step.claim.cellMs === 0)).toBe(true);
      expect(steps.every((step) => step.scale <= 1)).toBe(true);
    }
  });

  it('does not replay a ring that a person at this screen has just put down', () => {
    const mine = { ...watching, isLocal: () => true };
    expect(states[1].moveHistory[0].type).toBe('place_ring');
    expect(receive(receive(IDLE, states[0], false, mine), states[1], false, mine).steps).toEqual(
      []
    );
  });

  it('settles without steps while the board shows something else', () => {
    const later = receive(idle(), states[1], false, watching);
    const settled = settle(later, states[1], false);
    expect(settled.steps).toEqual([]);
    expect(settle(settled, states[1], false)).toBe(settled);
  });
});
