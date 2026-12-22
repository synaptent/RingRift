import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { summarizeBoard } from '../../../src/shared/engine/core';
import {
  NotationParseError,
  parseGameNotation,
  parsePosition,
  replayGameNotation,
  serializeGameNotation,
} from '../../../src/shared/engine/gameNotation';
import { formatPosition } from '../../../src/shared/engine/notation';
import { BOARD_CONFIGS, type BoardType, type GameState, type Position } from '../../../src/shared/types/game';

function allValidPositions(boardType: BoardType): Position[] {
  const cfg = BOARD_CONFIGS[boardType];
  const out: Position[] = [];
  if (cfg.type === 'square') {
    for (let x = 0; x < cfg.size; x++) {
      for (let y = 0; y < cfg.size; y++) {
        out.push({ x, y });
      }
    }
    return out;
  }
  const r = (cfg.size - 1) / 2;
  for (let x = -r; x <= r; x++) {
    for (let y = -r; y <= r; y++) {
      const z = -x - y;
      if (Math.abs(z) <= r) {
        out.push({ x, y, z });
      }
    }
  }
  return out;
}

function assertStateParity(actual: GameState, expected: GameState): void {
  expect(actual.boardType).toBe(expected.boardType);
  expect(actual.currentPlayer).toBe(expected.currentPlayer);
  expect(actual.currentPhase).toBe(expected.currentPhase);
  expect(actual.gameStatus).toBe(expected.gameStatus);
  expect(actual.winner ?? undefined).toBe(expected.winner ?? undefined);

  const sumActual = summarizeBoard(actual.board);
  const sumExpected = summarizeBoard(expected.board);
  expect(sumActual).toEqual(sumExpected);

  expect(actual.players.length).toBe(expected.players.length);
  for (let i = 0; i < expected.players.length; i++) {
    expect(actual.players[i].playerNumber).toBe(expected.players[i].playerNumber);
    expect(actual.players[i].ringsInHand).toBe(expected.players[i].ringsInHand);
    expect(actual.players[i].eliminatedRings).toBe(expected.players[i].eliminatedRings);
    expect(actual.players[i].territorySpaces).toBe(expected.players[i].territorySpaces);
  }
}

async function playRealGame(boardType: BoardType, numPlayers: number, maxMoves: number) {
  const playerKinds = Array.from({ length: numPlayers }, () => 'human' as const);
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers, playerKinds },
    interactionHandler: {
      requestChoice: async (c: { id: string; playerNumber: number; type: string; options: unknown[] }) =>
        ({
          choiceId: c.id,
          playerNumber: c.playerNumber,
          choiceType: c.type,
          selectedOption: c.options[0],
        }) as never,
    },
    traceMode: false,
  });

  for (let i = 0; i < maxMoves; i++) {
    const state = engine.getGameState();
    if (state.gameStatus !== 'active') break;
    const moves = engine.getValidMoves(state.currentPlayer);
    if (moves.length === 0) break;
    await engine.applyCanonicalMove(moves[(i * 29 + 7) % moves.length]);
  }

  const finalState = engine.getGameState();
  const states: GameState[] = [];
  for (let s = 0; s <= finalState.moveHistory.length; s++) {
    const snap = engine.getStateAtMoveIndex(s);
    if (!snap) throw new Error(`Missing snapshot at step ${s}`);
    states.push(snap);
  }
  return { finalState, states, moves: finalState.moveHistory };
}

describe('Issue #107: RingRift Game Notation (RGN v1)', () => {
  it.each<BoardType>(['hex8', 'square8', 'square19', 'hexagonal'])(
    'round-trips every valid coordinate on %s via formatPosition <-> parsePosition',
    (boardType) => {
      const positions = allValidPositions(boardType);
      expect(positions.length).toBeGreaterThan(0);
      for (const pos of positions) {
        const formatted = formatPosition(pos, { boardType });
        const parsed = parsePosition(formatted, boardType);
        expect(parsed).toEqual(pos);
      }
    }
  );

  it.each<[BoardType, number, number]>([
    ['hex8', 2, 24],
    ['hex8', 4, 16],
    ['square8', 2, 20],
    ['square8', 3, 18],
    ['square19', 2, 12],
    ['hexagonal', 2, 12],
  ])(
    'round-trips full GameState sequence identically on %s %dp (%d plies)',
    async (boardType, numPlayers, maxMoves) => {
      const { finalState, states, moves } = await playRealGame(boardType, numPlayers, maxMoves);
      expect(moves.length).toBeGreaterThanOrEqual(4);

      const rgn = serializeGameNotation({
        boardType,
        numPlayers,
        moves,
        winner: finalState.winner,
        event: `RoundTrip ${boardType} ${numPlayers}p`,
      });

      const parsed = parseGameNotation(rgn);
      expect(parsed.headers.boardType).toBe(boardType);
      expect(parsed.headers.numPlayers).toBe(numPlayers);
      expect(parsed.moves).toHaveLength(moves.length);

      const replayed = replayGameNotation(rgn);
      expect(replayed.states).toHaveLength(states.length);
      for (let step = 0; step < states.length; step++) {
        assertStateParity(replayed.states[step], states[step]);
      }

      // Display mode omits no_* bookkeeping tokens while preserving headers
      const displayRgn = serializeGameNotation(
        { boardType, numPlayers, moves },
        { mode: 'display' }
      );
      expect(displayRgn).toContain(`[Board "${boardType}"]`);
      expect(displayRgn).not.toMatch(/P\d+:(?:NP|NM|NL|NT)\b/);
    }
  );

  it('reports line-numbered NotationParseError for malformed headers, out-of-bounds coords, and illegal moves', () => {
    expect(() => parseGameNotation('')).toThrow(NotationParseError);
    expect(() => parseGameNotation('[Board "unknown"]\n[Players "2"]\n')).toThrow(
      /Line 1:.*Board/
    );
    expect(() => parseGameNotation('[Board "hex8"]\n[Players "2"]\n\n1. P1:R z99\n')).toThrow(
      /Line 4:.*out of bounds/
    );
    expect(() =>
      replayGameNotation('[Format "RGN/1"]\n[Board "hex8"]\n[Players "2"]\n\n1. P2:M e5-f5\n')
    ).toThrow(/Line 5:.*Illegal move/);
  });
});
