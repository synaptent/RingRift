/**
 * The last-player-standing count (RR-CANON-R172) in a finished game that is opened again as a
 * live one. Three play on a clock, two run out of time, and the last one plays on alone.
 */
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';

const requestChoice = jest.fn();
const handler: SandboxInteractionHandler = { requestChoice };
const engine = () =>
  new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 3, playerKinds: ['human', 'human', 'human'] },
    interactionHandler: handler,
  });

/** A turn: place a ring on the first space, then move it to the second. No stacks line up. */
type Turn = [x: number, y: number, toX: number, toY: number];
async function play(game: ClientSandboxEngine, [x, y, toX, toY]: Turn) {
  await game.handleHumanCellClick({ x, y });
  await game.handleHumanCellClick({ x: toX, y: toY });
}

/** Player 1 wins because the clocks of players 2 and 3 ran out. */
async function wonOnTime() {
  const game = engine();
  await play(game, [0, 1, 0, 0]);
  await play(game, [7, 4, 7, 3]);
  await play(game, [3, 7, 2, 7]);
  await play(game, [1, 5, 1, 4]);
  expect(game.forfeitOnTime(2)).toBe(true);
  expect(game.forfeitOnTime(3)).toBe(true);
  expect(game.getGameState()).toMatchObject({ gameStatus: 'completed', winner: 1 });
  return game;
}

/** The sandbox page opens a finished save this way, so that the player can try something else. */
function reopen(finished: ClientSandboxEngine) {
  const game = engine();
  game.initFromSerializedState(
    JSON.parse(
      JSON.stringify({
        ...finished.getSerializedState(),
        gameStatus: 'active',
        currentPhase: 'ring_placement',
        chainCapturePosition: undefined,
        winner: undefined,
      })
    ),
    ['human', 'human', 'human'],
    handler,
    undefined,
    undefined,
    finished.getSerializedOpening() ?? undefined
  );
  return game;
}

describe('the last-player-standing count in a finished game that is opened again', () => {
  beforeEach(() => {
    jest.spyOn(console, 'log').mockImplementation(() => {});
    jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => jest.restoreAllMocks());

  it('ends the game after three rounds, counting the turn it was opened at', async () => {
    const game = reopen(await wonOnTime());
    expect(game.getStateAtMoveIndex(1)?.board.stacks.size).toBe(1); // the history is there
    expect(game.getGameState()).toMatchObject({ gameStatus: 'active', currentPlayer: 1 });

    const turns: Turn[] = [
      [4, 3, 4, 2],
      [6, 0, 6, 1],
      [5, 7, 5, 6],
      [4, 5, 3, 5],
    ];
    let played = 0;
    for (const turn of turns) {
      if (game.getGameState().gameStatus !== 'active') break;
      const before = game.getGameState().moveHistory.length;
      await play(game, turn);
      expect(game.getGameState().moveHistory.length).toBeGreaterThan(before + 1);
      played++;
    }
    expect({ played, reason: game.getVictoryResult()?.reason }).toEqual({
      played: 3,
      reason: 'last_player_standing',
    });
    expect(game.getGameState().winner).toBe(1);
    expect(requestChoice).not.toHaveBeenCalled();
  });
});
