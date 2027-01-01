/**
 * A saved sandbox game that began with pieces on the board keeps its opening position,
 * so Undo, the history slider and the last-player-standing count work after a reload.
 */
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { restoreOpening } from '../../src/client/sandbox/sandboxHistoryManager';
import { getSerializedState } from '../../src/client/sandbox/sandboxStateManager';
import type { SerializedGameState } from '../../src/shared/engine/contracts/serialization';
import { positionToString, type GameState, type Move } from '../../src/shared/types/game';
import { addMarker, addStack } from '../utils/fixtures';

const handler: SandboxInteractionHandler = {
  async requestChoice(choice) {
    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type,
      selectedOption: choice.options[0],
    } as unknown as Awaited<ReturnType<SandboxInteractionHandler['requestChoice']>>;
  },
};
const engine = () =>
  new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: handler,
  });
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value));

/** A game that starts with one ring of player 2 already in the corner. */
function customGame(change?: (start: SerializedGameState) => void) {
  const game = engine();
  const start = game.getSerializedState();
  start.board.stacks['0,0'] = {
    position: { x: 0, y: 0 },
    rings: [2],
    controllingPlayer: 2,
    capHeight: 1,
    stackHeight: 1,
  };
  start.players[1].ringsInHand--;
  change?.(start);
  game.initFromSerializedState(start, ['human', 'human'], handler);
  return game;
}

function load(state: SerializedGameState, opening?: SerializedGameState | null, asLive = false) {
  const next = engine();
  next.initFromSerializedState(
    copy(state),
    ['human', 'human'],
    handler,
    undefined,
    undefined,
    opening ? copy(opening) : undefined,
    asLive
  );
  return next;
}
const reload = (game: ClientSandboxEngine) =>
  load(game.getSerializedState(), game.getSerializedOpening());

function undo(game: ClientSandboxEngine) {
  const index = game.getUndoIndex();
  const playback = index === null ? null : game.getPlaybackUntil(index);
  if (!playback) throw new Error('nothing to undo');
  const next = engine();
  next.resumeFrom(game, playback, handler);
  return next;
}

async function playRandomly(game: ClientSandboxEngine, seed: number, steps: number) {
  let random = seed;
  for (let n = 0; n < steps; n++) {
    const state = game.getGameState();
    const moves = game.getValidMoves(state.currentPlayer);
    if (state.gameStatus !== 'active' || moves.length === 0) return;
    random = (random * 48271) % 2147483647;
    await game.applyCanonicalMove(moves[random % moves.length]);
  }
}

/** A new game leaves out the count of eliminated rings while it is zero. A replay writes it. */
const boardOf = (state: GameState) => {
  const { board } = getSerializedState(state);
  const { 1: first = 0, 2: second = 0 } = board.eliminatedRings;
  return { ...board, eliminatedRings: { 1: first, 2: second } };
};
const boards = (game: ClientSandboxEngine) =>
  Array.from({ length: game.getGameState().moveHistory.length + 1 }, (_, index) => {
    const state = game.getStateAtMoveIndex(index);
    return state && boardOf(state);
  });

/** One turn by clicks: a new ring, then a slide or capture with it. The rest is automatic. */
async function playTurn(game: ClientSandboxEngine, seen: Map<number, unknown>) {
  const click = async (types: Move['type'][]) => {
    const { currentPlayer, board } = game.getGameState();
    const move = game
      .getValidMoves(currentPlayer)
      .find((m) => types.includes(m.type) && !(m.to && board.stacks.has(positionToString(m.to))));
    if (!move?.to) throw new Error(`no ${types.join(' or ')}`);
    await game.handleHumanCellClick(move.to);
    const state = game.getGameState();
    seen.set(state.moveHistory.length, boardOf(state));
    return move.to;
  };
  await click(['place_ring']);
  return click(['move_stack', 'overtaking_capture']);
}

/** A finished game: one more eliminated ring wins, so a short random game ends on the board. */
async function finishedGame() {
  for (let seed = 1; seed <= 20; seed++) {
    const game = customGame((start) => {
      const almost = start.victoryThreshold - 1;
      for (const player of start.players) player.eliminatedRings = almost;
      start.board.eliminatedRings = { '1': almost, '2': almost };
      start.totalRingsEliminated = 2 * almost;
    });
    await playRandomly(game, seed, 80);
    if (game.getVictoryResult()?.reason === 'ring_elimination') return game;
  }
  throw new Error('no game ended by elimination');
}

/** The sandbox opens a finished save this way, so that the player can try something else. */
const reopen = (finished: ClientSandboxEngine) =>
  load(finished.getSerializedState(), finished.getSerializedOpening(), true);

describe('the opening saved with a custom sandbox game', () => {
  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it('keeps the opening when saved at the first line choice', async () => {
    const start = customGame().getGameState();
    start.currentPhase = 'movement';
    for (const x of [0, 1, 3, 4]) addMarker(start.board, { x, y: 2 }, 1);
    addStack(start.board, { x: 2, y: 2 }, 1);
    start.players[0].ringsInHand--;

    const game = engine();
    const saves: ClientSandboxEngine[] = [];
    game.initFromSerializedState(getSerializedState(start), ['human', 'human'], {
      requestChoice(choice) {
        if (choice.type === 'line_reward_option') saves.push(reload(game));
        return handler.requestChoice(choice);
      },
    });
    await game.handleHumanCellClick({ x: 2, y: 2 });
    await game.handleHumanCellClick({ x: 2, y: 3 });

    expect(saves).toHaveLength(1);
    expect(saves[0].getGameState().currentPhase).toBe('line_processing');
    expect(saves[0].getStateAtMoveIndex(0)?.board.stacks.get('2,2')?.rings).toEqual([1]);
    expect(boardOf(undo(saves[0]).getGameState())).toEqual(boardOf(start));
    expect(boards(game)).toEqual(boards(reload(game)));
  });

  it('lets Undo go back to the opening after a reload', async () => {
    const original = customGame();
    await original.handleHumanCellClick({ x: 3, y: 4 });
    await original.handleHumanCellClick({ x: 3, y: 2 });

    const loaded = reload(original);
    expect(loaded.getGameState().currentPlayer).toBe(2);
    const beforeMove = undo(loaded);
    expect([...beforeMove.getGameState().board.stacks.keys()].sort()).toEqual(['0,0', '3,4']);
    const atStart = undo(beforeMove).getGameState();
    expect(atStart.moveHistory).toEqual([]);
    expect([...atStart.board.stacks.keys()]).toEqual(['0,0']);
    expect(atStart.players.map((p) => p.ringsInHand)).toEqual([18, 17]);
  });

  it('shows every earlier position, also after saving the loaded game again', async () => {
    const original = customGame();
    await playRandomly(original, 5, 30);
    const loaded = reload(original);
    expect(boards(loaded)).toEqual(boards(original));
    expect(boards(loaded)).not.toContain(null);
    expect(boards(reload(loaded))).toEqual(boards(original));
  });

  it('keeps the last-player-standing rounds', async () => {
    const original = customGame();
    await playRandomly(original, 7, 60);
    const live = original.getLpsTrackingState();
    expect(live.roundIndex).toBeGreaterThan(2);
    expect(reload(original).getLpsTrackingState()).toEqual(live);
  });

  it('can reduce a maximum placement after reload without recording another placement', async () => {
    const cell = { x: 3, y: 4 };
    const original = customGame();
    for (let i = 0; i < 3; i++) await original.handleHumanCellClick(cell);
    expect(original.getPlacementChoice()).toEqual({ counts: [1, 2, 3], current: 3 });
    expect(load(original.getSerializedState()).getPlacementChoice()).toBeNull();

    const loaded = reload(original);
    expect(loaded.getPlacementChoice()).toEqual(original.getPlacementChoice());
    expect(await loaded.changePlacementCount(4)).toBe(false);
    expect(await loaded.changePlacementCount(1)).toBe(true);
    const { board, players, moveHistory } = loaded.getGameState();
    expect(board.stacks.get('3,4')?.rings).toEqual([1]);
    expect(board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(players.map((p) => p.ringsInHand)).toEqual([17, 17]);
    expect(moveHistory).toMatchObject([{ type: 'place_ring', placementCount: 1 }]);
    expect(boardOf(undo(loaded).getGameState())).toEqual(boardOf(customGame().getGameState()));

    await loaded.handleHumanCellClick({ x: 3, y: 2 });
    expect(loaded.getGameState().board.stacks.get('3,2')?.rings).toEqual([1]);
    expect(loaded.getPlacementChoice()).toBeNull();
  });

  it('keeps the editor closed for a single legal amount on an existing stack', async () => {
    const original = customGame();
    const cell = { x: 0, y: 0 };
    expect(original.getLegalPlacementCounts(cell)).toEqual([1]);
    await original.handleHumanCellClick(cell);
    await original.handleHumanCellClick(cell);
    const loaded = reload(original);
    expect(loaded.getGameState().board.stacks.get('0,0')?.rings).toEqual([1, 2]);
    expect(loaded.getPlacementChoice()).toBeNull();
    expect(await loaded.changePlacementCount(2)).toBe(false);
  });

  it('keeps an unfinished placement editable', async () => {
    const cell = { x: 3, y: 4 };
    const original = customGame();
    await original.handleHumanCellClick(cell);
    const loaded = reload(original);
    expect(loaded.canAdjustPlacement(cell)).toBe(true);
    await loaded.handleHumanCellClick(cell);
    const { board, moveHistory } = loaded.getGameState();
    expect(board.stacks.get('3,4')?.rings).toEqual([1, 1]);
    expect(board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(moveHistory).toHaveLength(1);
  });

  it('opens a save without an opening as before', async () => {
    const original = customGame();
    await playRandomly(original, 5, 12);
    const loaded = load(original.getSerializedState());
    expect(getSerializedState(loaded.getGameState()).board).toEqual(
      original.getSerializedState().board
    );
    expect(loaded.getStateAtMoveIndex(0)).toBeNull();
    expect(loaded.getSerializedOpening()).toBeNull();
  });

  it.each<[string, (opening: SerializedGameState) => unknown]>([
    ['other pieces', (o) => ({ ...o, board: { ...o.board, stacks: {} } })],
    ['another board', (o) => ({ ...o, board: { ...o.board, type: 'hex8' } })],
    ['another number of players', (o) => ({ ...o, players: o.players.slice(0, 1) })],
    ['no position at all', () => ({ broken: true })],
  ])('ignores an opening with %s and keeps the saved position', async (_name, damage) => {
    const original = customGame();
    await playRandomly(original, 5, 12);
    const opening = original.getSerializedOpening();
    if (!opening) throw new Error('no opening');
    // A damaged file can hold anything.
    const loaded = load(original.getSerializedState(), damage(opening) as SerializedGameState);
    expect(getSerializedState(loaded.getGameState()).board).toEqual(
      original.getSerializedState().board
    );
    expect(loaded.getStateAtMoveIndex(0)).toBeNull();
  });

  it.each([
    ['the final landing', { x: 3, y: 2 }],
    ['an off-board cell', { x: 8, y: 0 }],
  ] as const)(
    'blocks Undo into a saved opening whose stack points to %s',
    async (_label, position) => {
      const original = customGame();
      await original.handleHumanCellClick({ x: 3, y: 4 });
      await original.handleHumanCellClick({ x: 3, y: 2 });
      const saved = original.getSerializedState();
      const opening = original.getSerializedOpening();
      if (!opening) throw new Error('no opening');
      expect(
        undo(undo(load(saved, opening)))
          .getGameState()
          .board.stacks.get('0,0')?.position
      ).toEqual({ x: 0, y: 0 });

      // A device save goes straight to the engine without the file import checks.
      opening.board.stacks['0,0'].position = position;
      const loaded = load(saved, opening);
      expect(loaded.getSerializedState().board).toEqual(saved.board);
      expect(loaded.getGameState().currentPlayer).toBe(2);
      const undoIndex = loaded.getUndoIndex();
      expect(undoIndex === null ? null : loaded.getPlaybackUntil(undoIndex)).toBeNull();
      expect(loaded.getStateAtMoveIndex(0)).toBeNull();
      expect(loaded.getSerializedOpening()).toBeNull();
    }
  );

  it('still rebuilds an ordinary game when its saved opening is damaged', async () => {
    const original = engine();
    await playRandomly(original, 5, 12);
    const loaded = load(original.getSerializedState(), {
      broken: true,
    } as unknown as SerializedGameState); // a damaged file can hold anything
    expect(boards(loaded)).toEqual(boards(original));
  });

  it('keeps the history of a finished game that is opened as a live one', async () => {
    const finished = await finishedGame();
    const loaded = reopen(finished);
    expect(loaded.getGameState().gameStatus).toBe('active');
    expect(boards(loaded)).toEqual(boards(finished));

    // Undo after playing on returns to the live position, not to the old ending.
    const reopened = loaded.getGameState();
    const place = loaded
      .getValidMoves(reopened.currentPlayer)
      .find((move) => move.type === 'place_ring');
    if (!place) throw new Error('no ring to place');
    await loaded.applyCanonicalMove(place);
    const length = reopened.moveHistory.length;
    expect(loaded.getGameState().moveHistory.length).toBeGreaterThan(length);
    expect(loaded.getStateAtMoveIndex(length)?.gameStatus).toBe('active');
    const back = undo(loaded);
    const { gameStatus, currentPlayer, currentPhase, winner, moveHistory } = back.getGameState();
    expect({ gameStatus, currentPlayer, currentPhase, winner }).toEqual({
      gameStatus: 'active',
      currentPlayer: reopened.currentPlayer,
      currentPhase: 'ring_placement',
      winner: undefined,
    });
    expect(moveHistory).toHaveLength(length);
    expect(getSerializedState(back.getGameState()).board).toEqual(
      getSerializedState(reopened).board
    );
    expect(back.getValidMoves(currentPlayer).length).toBeGreaterThan(0);
  });

  it('keeps every position right while a reopened game is played on', async () => {
    const loaded = reopen(await finishedGame());
    // This ending would come straight back after one move. Others do not, so let the game go on.
    for (const state of [loaded['gameState'], loaded['_reopened']]) {
      if (!state) throw new Error('not reopened');
      state.victoryThreshold = 1000;
    }
    const before = boards(loaded);
    const seen = new Map<number, unknown>();
    await playTurn(loaded, seen);
    const landing = await playTurn(loaded, seen);
    const check = (game: ClientSandboxEngine) => {
      const shown = boards(game);
      expect(shown).not.toContain(null);
      expect(shown.slice(0, before.length)).toEqual(before);
      for (const [index, board] of seen) expect(shown[index]).toEqual(board);
    };
    check(loaded);
    // If a move has no position of its own, all of them are worked out again from the moves.
    loaded['_stateSnapshots'].pop();
    check(loaded);

    // The same goes for the game that Undo makes.
    const back = undo(loaded);
    expect(back.getGameState().gameStatus).toBe('active');
    await back.handleHumanCellClick(landing);
    check(back);
    back['_stateSnapshots'].pop();
    check(back);
  });

  it('keeps absent game settings absent even if the opening supplies them', () => {
    const game = customGame();
    const opening = {
      ...game.getSerializedState(),
      rulesOptions: { swapRuleEnabled: true },
      lpsRoundsRequired: 1,
      territoryVictoryMinimum: 1,
    };
    const saved = { ...game.getGameState() };
    delete saved.rulesOptions;
    delete saved.lpsRoundsRequired;
    delete saved.territoryVictoryMinimum;

    const restored = restoreOpening(opening, saved);
    expect(restored).not.toBeNull();
    expect(restored).not.toHaveProperty('rulesOptions');
    expect(restored).not.toHaveProperty('lpsRoundsRequired');
    expect(restored).not.toHaveProperty('territoryVictoryMinimum');

    const settings = {
      rulesOptions: { swapRuleEnabled: false },
      lpsRoundsRequired: 3,
      territoryVictoryMinimum: 33,
    };
    expect(restoreOpening(opening, { ...saved, ...settings })).toMatchObject(settings);
    expect(opening.rulesOptions.swapRuleEnabled).toBe(true);
  });

  it('plays on by the rules of the saved game, not those in an edited opening', async () => {
    const original = customGame();
    await original.handleHumanCellClick({ x: 3, y: 4 });
    const opening = original.getSerializedOpening();
    if (!opening) throw new Error('no opening');
    const saved = original.getSerializedState();
    const atStart = undo(
      load(saved, {
        ...opening,
        victoryThreshold: 1,
        territoryVictoryThreshold: 1,
        lpsRoundsRequired: 1,
        rulesOptions: { ...opening.rulesOptions, ringsPerPlayer: 5 },
      })
    ).getSerializedState();
    expect(atStart.moveHistory).toEqual([]);
    expect(atStart.victoryThreshold).toBe(saved.victoryThreshold);
    expect(atStart.territoryVictoryThreshold).toBe(saved.territoryVictoryThreshold);
    expect(atStart.lpsRoundsRequired).toBe(saved.lpsRoundsRequired);
    expect(atStart.rulesOptions).toEqual(saved.rulesOptions);
  });

  it('puts the players back in their first seats if they swapped sides', () => {
    const game = customGame();
    const opening = game.getSerializedState();
    const state = game.getGameState();
    const [first, second] = state.players;
    const swapped = {
      ...state,
      moveHistory: [{ type: 'swap_sides', player: 2 } as Move], // only the type is read
      players: [
        { ...first, id: 'b', ringsInHand: 3 },
        { ...second, id: 'a', ringsInHand: 4 },
      ],
    };
    expect(
      restoreOpening(opening, swapped)?.players.map(({ id, ringsInHand }) => [id, ringsInHand])
    ).toEqual([
      ['a', 18],
      ['b', 17],
    ]);
  });
});
