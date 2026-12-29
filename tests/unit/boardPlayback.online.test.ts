/**
 * The board playback fed with what a server sends. When a turn leads to a question,
 * the server first sends the board with the move made but not recorded, and records
 * the move together with the answers. Each move must still be seen exactly once.
 */
import { GameEngine } from '../../src/server/game/GameEngine';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import { toHUDViewModel } from '../../src/client/adapters/gameViewModels';
import { PlayerInteractionManager } from '../../src/server/game/PlayerInteractionManager';
import {
  deserializeBoardState,
  serializeBoardState,
} from '../../src/shared/engine/contracts/serialization';
import type { BoardType, GameState } from '../../src/shared/types/game';
import {
  IDLE,
  advance,
  receive,
  type Playback,
  type PlaybackOptions,
  type PlaybackStep,
} from '../../src/client/utils/boardPlayback';
import { createTestPlayer } from '../utils/fixtures';

const watching: PlaybackOptions = { motion: true, isLocal: () => false, rate: 1 };

const overTheWire = (state: GameState) => {
  const sent = JSON.parse(
    JSON.stringify({ ...state, board: serializeBoardState(state.board) })
  ) as GameState & { board: Parameters<typeof deserializeBoardState>[0] };
  return { ...sent, board: deserializeBoardState(sent.board) } as GameState;
};

/** Everything the server sends during one game played at random. */
async function serve(boardType: BoardType, numPlayers: number, seed: number) {
  let r = seed * 7919 + 17;
  const next = () => (r = (Math.imul(r, 1664525) + 1013904223) >>> 0) >>> 8;
  const sent: GameState[] = [];
  let questions = 0;
  const players = Array.from({ length: numPlayers }, (_, i) => createTestPlayer(i + 1));
  const manager = new PlayerInteractionManager({
    requestChoice: async (choice) => {
      if (choice.intermediateState) {
        questions++;
        sent.push(overTheWire(choice.intermediateState));
      }
      return {
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption: choice.options[next() % choice.options.length],
      };
    },
  });
  const clock = { initialTime: 600, increment: 0, type: 'blitz' as const };
  const engine = new GameEngine('online', boardType, players, clock, false, manager, seed);
  engine.startGame();
  sent.push(overTheWire(engine.getGameState()));
  try {
    for (let i = 0; i < 1500; i++) {
      const state = engine.getGameState();
      const moves = engine.getValidMoves(state.currentPlayer);
      if (state.gameStatus !== 'active' || moves.length === 0) break;
      const { id: _id, timestamp: _at, moveNumber: _n, ...move } = moves[next() % moves.length];
      const result = await engine.makeMove(move);
      if (!result.success) throw new Error(result.error);
      sent.push(overTheWire(engine.getGameState()));
    }
  } finally {
    engine.stopClocks();
  }
  return { sent, questions };
}

const total = (state: GameState, field: 'eliminatedRings' | 'territorySpaces') =>
  state.players.reduce((sum, player) => sum + (player[field] ?? 0), 0);

describe('a game played on a server', () => {
  it.each(['resign', 'timeout'] as const)(
    'keeps zero points when the opening action is %s',
    async (type) => {
      const engine = new GameEngine(
        'opening',
        'square8',
        [1, 2, 3].map((seat) => createTestPlayer(seat)),
        { initialTime: 600, increment: 0, type: 'blitz' },
        false,
        undefined,
        1,
        rulesForNewGame('square8', 3)
      );
      engine.startGame();
      try {
        expect(await engine.playOnWithout(1, type)).toMatchObject({ success: true });
        const state = overTheWire(engine.getGameState());
        expect(state.gameStatus).toBe('active');
        expect(state.moveHistory.map((move) => move.type)).toEqual([type]);
        const hud = toHUDViewModel(state, {
          connectionStatus: 'connected',
          lastHeartbeatAt: null,
          isSpectator: true,
        });
        expect(hud.players.map((player) => player.points)).toEqual([0, 0, 0]);
      } finally {
        engine.stopClocks();
      }
    }
  );

  // The last seed of the first and fourth has a marker that recovers by striking a stack.
  const boards: [BoardType, number, number[]][] = [
    ['square8', 2, [1, 2, 3, 4, 125]],
    ['square8', 3, [1, 2, 3, 4, 5]],
    ['hex8', 2, [1, 2, 3, 4, 5]],
    ['hex8', 4, [1, 2, 3, 4, 112]],
  ];
  it.each(boards)('shows each move once on %s with %i players', async (boardType, n, seeds) => {
    const problems: string[] = [];
    let questions = 0;
    for (const seed of seeds) {
      const game = await serve(boardType, n, seed);
      questions += game.questions;
      const slides: string[] = [];
      let playback: Playback = receive(IDLE, game.sent[0], false, watching);
      for (const state of game.sent.slice(1)) {
        const before = playback.latest as GameState;
        const where = `game ${seed} after ${state.moveHistory.length} moves`;
        playback = receive(playback, state, state.gameStatus !== 'active', watching);
        const steps: PlaybackStep[] = [];
        while (playback.steps.length > 0) {
          steps.push(playback.steps[0]);
          playback = advance(playback, playback.steps[0].id, watching);
        }
        for (const { slide } of steps)
          if (slide?.from) slides.push(`${JSON.stringify([slide.from, slide.to])}`);
        const filled = steps.flatMap(({ claim }) => claim?.cells ?? []).length;
        const gained = state.board.collapsedSpaces.size - before.board.collapsedSpaces.size;
        if (filled !== gained) problems.push(`${where}: ${filled} of ${gained} spaces filled`);
        const left = steps.flatMap(({ leaving }) => leaving?.rings ?? []).length;
        const out = total(state, 'eliminatedRings') - total(before, 'eliminatedRings');
        if (left !== out) problems.push(`${where}: ${left} of ${out} rings left`);
      }
      const record = game.sent[game.sent.length - 1].moveHistory
        .filter((move) => move.from && move.to && move.type !== 'swap_sides')
        .map((move) => JSON.stringify([move.from, move.to]));
      const missing = record.findIndex((move, i) => slides[i] !== move);
      if (missing >= 0 || slides.length !== record.length) {
        problems.push(
          `game ${seed}: ${slides.length} slides for ${record.length} moves, first difference ${missing}`
        );
      }
    }
    expect(problems).toEqual([]);
    expect(questions).toBeGreaterThan(0);
  });

  // A slow connection gets only some of the updates.
  it.each(boards)('puts no stack on a marker after a gap on %s, %i players', async (type, n) => {
    const problems: string[] = [];
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      const { sent } = await serve(type, n, seed);
      for (const every of [2, 3, 5]) {
        let playback: Playback = receive(IDLE, sent[0], false, watching);
        for (const state of sent.filter((_, i) => i % every === 0 || i === sent.length - 1)) {
          playback = receive(playback, state, state.gameStatus !== 'active', watching);
          while (playback.steps.length > 0) {
            const { id, kind, state: shown } = playback.steps[0];
            for (const key of shown.board.stacks.keys()) {
              if (shown.board.markers.has(key)) {
                const at = state.moveHistory.length;
                problems.push(`game ${seed}, every ${every}, ${at} moves: ${kind} at ${key}`);
              }
            }
            playback = advance(playback, id, watching);
          }
        }
      }
    }
    expect(problems).toEqual([]);
  });
});
