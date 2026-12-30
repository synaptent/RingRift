/**
 * Hosted (online) games: a human's recovery move goes through the server
 * GameEngine (RR-CANON-R110-R115). Companion to
 * ClientSandboxEngine.recoveryMoves.test.ts, where the sandbox used to refuse
 * recovery moves outright. Same position: the overlength recovery contract
 * vector (square8, 3 players) plus a second player-2 stack holding one of
 * player 1's rings, so Option 1 can be paid from either stack.
 */
import * as fs from 'fs';
import * as path from 'path';
import { BoardManager } from '../../src/server/game/BoardManager';
import { GameEngine } from '../../src/server/game/GameEngine';
import {
  applyRecoverySlide,
  validateRecoverySlide,
  type RecoverySlideMove,
} from '../../src/shared/engine/aggregates/RecoveryAggregate';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import {
  BOARD_CONFIGS,
  type GameState,
  type Move,
  type Player,
  type TimeControl,
} from '../../src/shared/types/game';

const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

function players(): Player[] {
  return [1, 2, 3].map((n) => ({
    id: `p${n}`,
    username: `Player${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: timeControl.initialTime * 1000,
    ringsInHand: n === 1 ? 0 : 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
}

const squareBoards = ['square8', 'square10', 'square19'] as const;

function engineAtRecoveryPosition(
  boardType: (typeof squareBoards)[number] = 'square8'
): GameEngine {
  const file = path.join(__dirname, '../fixtures/contract-vectors/v2/recovery_action.vectors.json');
  const bundle = JSON.parse(fs.readFileSync(file, 'utf8'));
  const vector = (bundle.vectors ?? bundle).find(
    (v: { id: string }) => v.id === 'recovery.overlength_option1'
  );
  const raw = JSON.parse(JSON.stringify(vector.input.state));
  raw.boardType = boardType;
  raw.board.type = boardType;
  raw.board.size = BOARD_CONFIGS[boardType].size;
  raw.board.stacks['6,5'] = { ...raw.board.stacks['4,4'], position: { x: 6, y: 5 } };
  const loaded = deserializeGameState(raw);

  const engine = new GameEngine('hosted-recovery', boardType, players(), timeControl, false);
  engine.startGame();
  const live = (engine as unknown as { gameState: GameState }).gameState;
  live.board = loaded.board;
  live.currentPlayer = 1;
  live.currentPhase = 'movement';
  live.moveHistory = [];
  live.history = [];
  return engine;
}

describe('hosted game: human recovery move', () => {
  it('offers one recovery move per paying stack and applies the one chosen', async () => {
    const engine = engineAtRecoveryPosition();
    const recovery = engine
      .getValidMoves(1)
      .filter((m: Move) => m.type === 'recovery_slide' && m.recoveryOption === 1);
    expect(recovery.map((m) => (m.extractionStacks ?? []).join()).sort()).toEqual(['4,4', '6,5']);

    const chosen = recovery.find((m) => (m.extractionStacks ?? []).includes('6,5')) as Move;
    const { id: _id, timestamp: _ts, moveNumber: _n, ...submitted } = chosen;
    const result = await engine.makeMove(submitted as Move);

    expect(result.success).toBe(true);
    const after = engine.getGameState();
    expect(after.board.stacks.get('6,5')?.stackHeight).toBe(2);
    expect(after.board.stacks.get('4,4')?.stackHeight).toBe(3);
    expect(after.players.find((p) => p.playerNumber === 1)?.territorySpaces).toBe(4);
  });
});

describe.each(squareBoards)('restoring a %s recovery slide', (boardType) => {
  function replayFixture() {
    const engine = engineAtRecoveryPosition(boardType);
    engine.enableMoveDrivenDecisionPhases();
    const choice = engine
      .getValidMoves(1)
      .find(
        (m) =>
          m.type === 'recovery_slide' &&
          m.recoveryOption === 1 &&
          m.extractionStacks?.includes('6,5')
      );
    if (!choice?.from) throw new Error('Expected a recovery slide paid from 6,5');
    return {
      engine,
      move: { ...choice, from: choice.from, id: '', moveNumber: 1, timestamp: new Date(1) },
    };
  }

  it.each([undefined, null])('restores a saved square slide with z = %s', async (z) => {
    const { engine, move } = replayFixture();
    const { x, y } = move.to;
    if (z === null) {
      // JSON from older square games can contain an explicit null.
      Object.assign(move, { from: { ...move.from, z }, to: { ...move.to, z } });
    }
    try {
      await engine.recoverMoves([move]);
      const after = engine.getGameState();
      expect(after.moveHistory).toHaveLength(1);
      expect(after.moveHistory[0].id).toBe('');
      expect(after.moveHistory[0].from?.z).toBe(z);
      expect(after.moveHistory[0].to.z).toBe(z);
      expect(new BoardManager(boardType).getCollapsedSpace({ x, y }, after.board)).toBe(1);
      expect(after.players[0].territorySpaces).toBe(4);
      expect(after.board.stacks.get('6,5')?.stackHeight).toBe(2);
      expect(after.board.stacks.get('4,4')?.stackHeight).toBe(3);
    } finally {
      engine.stopClocks();
    }
  });

  it.each(['line', 'fallback'] as const)(
    'refuses a third %s destination coordinate before charging a ring',
    (recoveryMode) => {
      const { engine, move } = replayFixture();
      try {
        const state = engine.getGameState();
        const from = move.from;
        if (recoveryMode === 'fallback') {
          const key = `${from.x},${from.y}`;
          for (const cell of state.board.markers.keys()) {
            if (cell !== key) state.board.markers.delete(cell);
          }
        }
        const slide: RecoverySlideMove = {
          ...move,
          type: 'recovery_slide',
          from,
          recoveryMode,
          option: 1,
          extractionStacks: ['6,5'],
        };
        expect(validateRecoverySlide(state, slide).valid).toBe(true);
        const valid = applyRecoverySlide(state, slide).nextState;
        expect(valid.board.stacks.get('6,5')?.stackHeight).toBe(2);
        const invalid = { ...slide, to: { ...slide.to, z: 5 } };
        expect(validateRecoverySlide(state, invalid).valid).toBe(false);
        expect(() => applyRecoverySlide(state, invalid)).toThrow(/coordinates/);
        expect(state.board.stacks.get('6,5')?.stackHeight).toBe(3);
      } finally {
        engine.stopClocks();
      }
    }
  );

  it.each<['from' | 'to', number | string]>([
    ['to', 0],
    ['to', 5],
    ['to', 1.5],
    ['from', 5],
    ['from', '0'],
  ])('rejects %s.z = %s before paying or collapsing', async (endpoint, z) => {
    const { engine, move } = replayFixture();
    const before = engine.getGameState();
    Object.assign(move, { [endpoint]: { ...move[endpoint], z } });
    try {
      await expect(engine.recoverMoves([move])).rejects.toThrow(/move 1/);
      const after = engine.getGameState();
      expect(after.moveHistory).toEqual(before.moveHistory);
      expect(after.board).toEqual(before.board);
      expect(after.players).toEqual(before.players);
    } finally {
      engine.stopClocks();
    }
  });
});
