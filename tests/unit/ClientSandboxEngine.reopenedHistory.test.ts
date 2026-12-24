/**
 * A finished game that is opened again as a live one and played on for a turn each:
 * every position in the history slider must be the one seen while playing, and Undo must work.
 */
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { getSerializedState } from '../../src/client/sandbox/sandboxStateManager';
import type { SerializedGameState } from '../../src/shared/engine/contracts/serialization';
import { positionToString, type Move } from '../../src/shared/types/game';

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

/** A game that starts with a ring of player 2 in the corner and four rings in each hand. */
function customGame() {
  const game = engine();
  const start = game.getSerializedState();
  start.board.stacks['0,0'] = {
    position: { x: 0, y: 0 },
    rings: [2],
    controllingPlayer: 2,
    capHeight: 1,
    stackHeight: 1,
  };
  for (const player of start.players) player.ringsInHand = 4;
  game.initFromSerializedState(start, ['human', 'human'], handler);
  return game;
}

async function playToTheEnd(game: ClientSandboxEngine, seed: number) {
  let random = seed;
  for (let n = 0; n < 1500; n++) {
    const state = game.getGameState();
    const moves = game.getValidMoves(state.currentPlayer);
    if (state.gameStatus !== 'active' || moves.length === 0) return;
    random = (random * 48271) % 2147483647;
    await game.applyCanonicalMove(moves[random % moves.length]);
  }
}

/** The sandbox page opens a finished save this way, so that the player can try something else. */
function reopen(finished: ClientSandboxEngine) {
  const state: SerializedGameState = {
    ...finished.getSerializedState(),
    gameStatus: 'active',
    currentPhase: 'ring_placement',
    chainCapturePosition: undefined,
    winner: undefined,
  };
  const game = engine();
  game.initFromSerializedState(
    JSON.parse(JSON.stringify(state)),
    ['human', 'human'],
    handler,
    undefined,
    undefined,
    finished.getSerializedOpening() ?? undefined
  );
  return game;
}

const CLICKS: Move['type'][] = [
  'place_ring',
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
];

/** Plays by clicks, as a person does, until both players have had a turn. */
async function playOn(game: ClientSandboxEngine) {
  const seen = new Map<number, unknown>();
  let turns = 0;
  for (let n = 0; n < 30 && turns < 2; n++) {
    const { gameStatus, currentPlayer, board, moveHistory } = game.getGameState();
    const moves = game.getValidMoves(currentPlayer);
    if (gameStatus !== 'active' || moves.length === 0) break;
    const click = CLICKS.flatMap((type) =>
      moves.filter((m) => m.type === type && m.to && !board.stacks.has(positionToString(m.to)))
    )[0];
    if (click?.to) await game.handleHumanCellClick(click.to);
    if (game.getGameState().moveHistory.length === moveHistory.length) {
      await game.applyCanonicalMove(click ?? moves[0]);
    }
    const after = game.getGameState();
    seen.set(after.moveHistory.length, getSerializedState(after).board);
    if (after.currentPlayer !== currentPlayer) turns++;
  }
  return { seen, turns };
}

/** The same text for the same board, in whatever order its spaces were filled. */
const text = (board: unknown) =>
  JSON.stringify(board, (_key, value) =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => (a < b ? -1 : 1)))
      : value
  );

function check(game: ClientSandboxEngine, seen: Map<number, unknown>) {
  const faults: string[] = [];
  for (const [index, board] of seen) {
    const shown = game.getStateAtMoveIndex(index);
    if (!shown) faults.push(`no position ${index}`);
    else if (text(getSerializedState(shown).board) !== text(board))
      faults.push(`wrong position ${index}`);
  }
  const index = game.getUndoIndex();
  if (index === null || !game.getPlaybackUntil(index)) faults.push('Undo refused');
  return faults;
}

describe('a finished game that is opened again and played on', () => {
  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it.each([
    ['an ordinary game', engine, 4],
    ['a custom game', customGame, 12],
  ] as const)(
    'keeps its history right: %s',
    async (_name, start, seeds) => {
      const faults: string[] = [];
      const games: string[] = [];
      let replayed = 0;
      for (let seed = 1; seed <= seeds; seed++) {
        const finished = start();
        await playToTheEnd(finished, seed);
        const reason = finished.getVictoryResult()?.reason ?? 'not finished';
        const length = finished.getGameState().moveHistory.length;
        const name = `seed ${seed}, ${length} moves, ${reason}`;
        if (reason === 'not finished') {
          games.push(name);
          continue;
        }
        const game = reopen(finished);
        const kept = game.getStateAtMoveIndex(0) !== null;
        const { seen, turns } = await playOn(game);
        const moves = game.getGameState().moveHistory.length;
        const snapshots = game['_stateSnapshots'].length;
        // Automatic steps have no snapshot, so only a replay can line the history up.
        if (kept && snapshots !== moves) replayed++;
        games.push(`${name}: kept ${kept}, ${turns} turns, ${snapshots} of ${moves} snapshots`);
        faults.push(...check(game, seen).map((fault) => `${name}: ${fault}`));
      }
      // The list of games is there to be read when this fails.
      expect({ faults, games, reached: replayed > 0 }).toEqual({
        faults: [],
        games,
        reached: true,
      });
    },
    240000
  );
});
