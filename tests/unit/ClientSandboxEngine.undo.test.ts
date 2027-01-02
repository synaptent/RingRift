/**
 * Undo in a game on this device: back to the person's last step, on a fresh
 * engine that plays on exactly as the first one would have from there.
 */
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../src/client/sandbox/ClientSandboxEngine';
import type { GameState, Move } from '../../src/shared/types/game';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';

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

const newEngine = (
  playerKinds: Array<'human' | 'ai'>,
  boardType: GameState['boardType'] = 'square8'
) =>
  new ClientSandboxEngine({
    config: { boardType, numPlayers: 2, playerKinds },
    interactionHandler: handler,
  });

function undo(engine: ClientSandboxEngine, gameId?: string) {
  const index = engine.getUndoIndex();
  if (index === null) throw new Error('nothing to undo');
  const playback = engine.getPlaybackUntil(index, gameId);
  if (!playback) throw new Error('no playback');
  const state = playback.final;
  const next = newEngine(
    state.players.map((p) => (p.type === 'ai' ? 'ai' : 'human')),
    state.boardType
  );
  next.resumeFrom(engine, playback, handler);
  return next;
}

const board = (state: GameState) => serializeGameState(state).board;
const choices = (engine: ClientSandboxEngine) =>
  engine
    .getValidMoves(engine.getGameState().currentPlayer)
    .map(({ type, from, to, captureTarget, placementCount }) =>
      JSON.stringify({ type, from, to, captureTarget, placementCount })
    )
    .sort();

describe('sandbox undo', () => {
  it('has nothing to take back at the start, or while only computers play', async () => {
    expect(newEngine(['human', 'ai']).getUndoIndex()).toBeNull();
    const watched = newEngine(['ai', 'ai']);
    watched.configureOpponents(true);
    await watched.maybeRunAITurn();
    expect(watched.getGameState().moveHistory.length).toBeGreaterThan(0);
    expect(watched.getUndoIndex()).toBeNull();
  });

  it('takes back a move, then the ring placed before it', async () => {
    const engine = newEngine(['human', 'human']);
    await engine.handleHumanCellClick({ x: 3, y: 4 });
    const placed = { board: board(engine.getGameState()), choices: choices(engine) };
    await engine.handleHumanCellClick({ x: 3, y: 2 });
    expect(engine.getGameState().currentPlayer).toBe(2);

    const beforeMove = undo(engine);
    const state = beforeMove.getGameState();
    expect(state.moveHistory.map((m) => m.type)).toEqual(['place_ring']);
    expect([state.currentPlayer, state.currentPhase]).toEqual([1, 'movement']);
    expect(board(state)).toEqual(placed.board);
    expect(choices(beforeMove)).toEqual(placed.choices);
    // The first game is left as it was.
    expect(engine.getGameState().moveHistory).toHaveLength(4);

    // A different move can follow.
    await beforeMove.handleHumanCellClick({ x: 5, y: 4 });
    expect([...beforeMove.getGameState().board.stacks.keys()]).toEqual(['5,4']);
    expect(beforeMove.getGameState().currentPlayer).toBe(2);

    const beforeRing = undo(undo(engine));
    expect(beforeRing.getGameState().moveHistory).toEqual([]);
    expect(beforeRing.getGameState().board.stacks.size).toBe(0);
    expect(beforeRing.getGameState().players[0].ringsInHand).toBe(18);
    expect(beforeRing.getUndoIndex()).toBeNull();
  });

  it.each([
    ['square8', 3],
    ['hex8', 0],
  ] as const)(
    '%s takes back each recovery decision without undoing the other player’s move',
    async (boardType, n) => {
      const game = newEngine(['human', 'human'], boardType);
      const play = async (type: Move['type'], x?: number, y?: number) => {
        const move = game
          .getValidMoves(game.getGameState().currentPlayer)
          .find(
            (m) =>
              m.type === type &&
              (x === undefined || (m.to?.x === x && m.to?.y === y)) &&
              (m.placementCount ?? 1) === 1
          );
        if (!move) throw new Error('Missing ' + type);
        await game.applyCanonicalMove(move);
      };
      // The second player covers the only stack and moves it away.
      await play('place_ring', n, n + 1);
      await play('move_stack', n, n - 1);
      await play('place_ring', n, n - 1);
      await play('move_stack', n + 2, n - 1);
      const decision = (engine: ClientSandboxEngine) => {
        const state = engine.getGameState();
        return [
          state.currentPlayer,
          state.currentPhase,
          state.moveHistory.map((m) => m.type),
          board(state),
          choices(engine),
        ];
      };
      const placement = decision(game);
      await play('skip_placement');
      const recovery = decision(game);
      expect(decision(undo(game))).toEqual(placement);
      await play('skip_recovery');
      expect(game.getGameState().currentPlayer).toBe(2);
      // Moving a controlled stack directly still takes back the implicit skip.
      const reply = decision(game);
      await play('skip_placement');
      await play('move_stack');
      const beforeReply = undo(game);
      expect(decision(beforeReply)).toEqual(reply);

      const restored = undo(beforeReply);
      expect(decision(restored)).toEqual(recovery);
      expect(decision(undo(restored))).toEqual(placement);

      // Taking the alternative should be just as reversible.
      const slide = restored.getValidMoves(1).find((m) => m.type === 'recovery_slide');
      if (!slide) throw new Error('Missing marker slide');
      await restored.applyCanonicalMove(slide);
      expect(decision(undo(restored))).toEqual(recovery);
    }
  );

  it('also takes back what the computer did since, and keeps its opponent', async () => {
    const engine = newEngine(['human', 'ai']);
    engine.configureOpponents(true);
    await engine.handleHumanCellClick({ x: 3, y: 4 });
    await engine.handleHumanCellClick({ x: 3, y: 2 });
    while (engine.getGameState().currentPlayer === 2) await engine.maybeRunAITurn();
    expect(engine.getGameState().moveHistory.some((m) => m.player === 2)).toBe(true);

    const back = undo(engine);
    const state = back.getGameState();
    expect(state.moveHistory.every((m) => m.player === 1)).toBe(true);
    expect(state.currentPlayer).toBe(1);
    expect(state.players.map((p) => p.type)).toEqual(['human', 'ai']);
    expect(state.players[1].aiProfile?.mode).toBe('local_heuristic');
  });

  it('matches the original position at every step of whole games', async () => {
    const seen = new Set<Move['type']>();
    for (const seed of [1, 2, 3, 4]) {
      let random = seed;
      const next = () => (random = (random * 48271) % 2147483647) / 2147483647;
      const engine = newEngine(['human', 'human']);
      const at = new Map<number, { board: unknown; choices: string[]; phase: string }>();
      for (let n = 0; n < 160; n++) {
        const state = engine.getGameState();
        if (state.gameStatus !== 'active') break;
        const moves = engine.getValidMoves(state.currentPlayer);
        if (moves.length === 0) break;
        const length = state.moveHistory.length;
        at.set(length, {
          board: board(state),
          choices: choices(engine),
          phase: state.currentPhase,
        });
        await engine.applyCanonicalMove(moves[Math.floor(next() * moves.length)]);
        if (engine.getGameState().moveHistory.length === length) break;
        if (n % 5 !== 0) continue;

        const index = engine.getUndoIndex();
        if (index === null) continue;
        const back = undo(engine, 'another-id');
        const got = back.getGameState();
        const want = at.get(index);
        seen.add(engine.getGameState().moveHistory[index].type);
        expect(got.id).toBe('another-id');
        expect(got.moveHistory).toHaveLength(index);
        if (!want) continue;
        expect({ board: board(got), choices: choices(back), phase: got.currentPhase }).toEqual(
          want
        );
        expect(back.getLpsTrackingState().consecutiveExclusiveRounds).toBeLessThanOrEqual(3);
      }
      expect(at.size).toBeGreaterThan(20);
    }
    expect([...seen]).toEqual(expect.arrayContaining(['place_ring', 'move_stack']));
  }, 60000);
});
