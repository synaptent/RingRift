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
  positionToString,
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

describe.each(['hex8', 'hexagonal'] as const)('restoring a %s recovery at the rim', (boardType) => {
  const radius = (BOARD_CONFIGS[boardType].size - 1) / 2;
  function fixture() {
    const engine = new GameEngine('rim', boardType, players(), timeControl, false);
    engine.startGame();
    engine.enableMoveDrivenDecisionPhases();
    const state = (engine as unknown as { gameState: GameState }).gameState;
    state.currentPlayer = 1;
    state.currentPhase = 'movement';
    const from = { x: radius, y: 0, z: -radius };
    state.board.markers.set(positionToString(from), { position: from, player: 1, type: 'regular' });
    state.board.stacks.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const move: RecoverySlideMove = {
      id: '',
      moveNumber: 1,
      thinkTime: 0,
      timestamp: new Date(1),
      type: 'recovery_slide',
      player: 1,
      from,
      to: { x: radius - 1, y: 0, z: 1 - radius },
      recoveryMode: 'fallback',
      extractionStacks: ['0,0,0'],
    };
    return { engine, state, move };
  }

  it.each(['axial', 'cube'])('accepts the inward %s slide only', async (format) => {
    const { engine, state, move } = fixture();
    try {
      const cell = (x: number) => (format === 'cube' ? { x, y: 0, z: -x } : { x, y: 0 });
      const slide = { ...move, from: cell(radius), to: cell(radius - 1) };
      expect(validateRecoverySlide(state, slide).valid).toBe(true);
      const valid = applyRecoverySlide(state, slide).nextState;
      expect(valid.board.stacks.get('0,0,0')?.rings).toEqual([2]);
      expect(valid.board.markers.has(positionToString(slide.to))).toBe(true);

      const wrongCube = { ...slide, to: { ...slide.to, z: 0 } };
      expect(validateRecoverySlide(state, wrongCube).valid).toBe(false);
      expect(() => applyRecoverySlide(state, wrongCube)).toThrow(/coordinates/);

      const invalid = { ...slide, to: cell(radius + 1) };
      expect(validateRecoverySlide(state, invalid).valid).toBe(false);
      expect(() => applyRecoverySlide(state, invalid)).toThrow(/coordinates/);
      // A bad saved marker cannot be slid back onto the board either.
      const broken = engine.getGameState();
      broken.board.markers.clear();
      broken.board.markers.set(positionToString(invalid.to), {
        position: invalid.to,
        player: 1,
        type: 'regular',
      });
      const damaged = { ...slide, from: invalid.to, to: slide.from };
      expect(validateRecoverySlide(broken, damaged).valid).toBe(false);
      expect(() => applyRecoverySlide(broken, damaged)).toThrow(/coordinates/);
      expect(state.board.stacks.get('0,0,0')?.rings).toEqual([2, 1]);

      await engine.recoverMoves([slide]);
      const replayed = engine.getGameState();
      expect(replayed.board.stacks.get('0,0,0')?.rings).toEqual([2]);
      expect(replayed.moveHistory[0].to).toEqual(slide.to);
    } finally {
      engine.stopClocks();
    }
  });

  it('rejects a saved step outside the board before paying', async () => {
    const { engine, move } = fixture();
    try {
      const before = engine.getGameState();
      const invalid = { ...move, to: { x: radius + 1, y: 0, z: -radius - 1 } };
      await expect(engine.recoverMoves([invalid])).rejects.toThrow(/coordinates at move 1/);
      expect(engine.getGameState().board).toEqual(before.board);
      expect(engine.getGameState().moveHistory).toHaveLength(0);
    } finally {
      engine.stopClocks();
    }
  });
});
