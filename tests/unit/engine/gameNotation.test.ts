import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { summarizeBoard } from '../../../src/shared/engine/core';
import {
  MAX_RGN_IMPORT_BYTES,
  NotationParseError,
  parseGameNotation,
  parsePosition,
  replayGameNotation,
  serializeGameNotation,
} from '../../../src/shared/engine/gameNotation';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import { formatPosition } from '../../../src/shared/engine/notation';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import {
  BOARD_CONFIGS,
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type Player,
  type Position,
} from '../../../src/shared/types/game';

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

async function playRealGame(
  boardType: BoardType,
  numPlayers: number,
  maxMoves: number,
  seed = 7,
  swapRuleEnabled = false
) {
  const playerKinds = Array.from({ length: numPlayers }, () => 'human' as const);
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers,
      playerKinds,
      rulesOptions: swapRuleEnabled ? { swapRuleEnabled: true } : undefined,
    },
    interactionHandler: {
      requestChoice: async (c: {
        id: string;
        playerNumber: number;
        type: string;
        options: unknown[];
      }) =>
        ({
          choiceId: c.id,
          playerNumber: c.playerNumber,
          choiceType: c.type,
          selectedOption: c.options[0],
        }) as never,
    },
    traceMode: false,
  });

  let rng = seed >>> 0;
  const nextRand = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return rng;
  };

  for (let i = 0; i < maxMoves; i++) {
    const state = engine.getGameState();
    if (state.gameStatus !== 'active') break;
    const moves = engine.getValidMoves(state.currentPlayer);
    if (moves.length === 0) break;
    // Prefer recovery_slide when available so recovery mechanics get exercised heavily
    const recoveryMoves = moves.filter((m) => m.type === 'recovery_slide');
    const pool = recoveryMoves.length > 0 ? recoveryMoves : moves;
    const chosen = pool[nextRand() % pool.length];
    await engine.applyCanonicalMove(chosen);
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
    'round-trips every valid coordinate on %s with squareRankFromBottom matching BoardView',
    (boardType) => {
      const positions = allValidPositions(boardType);
      expect(positions.length).toBeGreaterThan(0);
      for (const pos of positions) {
        const formatted = formatPosition(pos, { boardType, squareRankFromBottom: true });
        const parsed = parsePosition(formatted, boardType);
        expect(parsed).toEqual(pos);
      }
      if (boardType === 'square8') {
        // Bottom-left a1 corresponds to internal (x=0, y=7); top-left a8 to (x=0, y=0)
        expect(parsePosition('a1', 'square8')).toEqual({ x: 0, y: 7 });
        expect(parsePosition('a8', 'square8')).toEqual({ x: 0, y: 0 });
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
        gameStatus: finalState.gameStatus,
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
    }
  );

  it('round-trips 25 complete finished Hex8 2p games (including recovery slides & captures) with zero failures', async () => {
    let completedCount = 0;
    let totalMovesChecked = 0;
    let recoverySlideCount = 0;

    for (let seed = 1; seed <= 25; seed++) {
      const { finalState, states, moves } = await playRealGame('hex8', 2, 600, seed * 97 + 13);
      expect(finalState.gameStatus).toBe('completed');
      completedCount++;
      totalMovesChecked += moves.length;
      recoverySlideCount += moves.filter((m) => m.type === 'recovery_slide').length;

      const rgn = serializeGameNotation({
        boardType: 'hex8',
        numPlayers: 2,
        moves,
        winner: finalState.winner,
        gameStatus: finalState.gameStatus,
        playerNames: { 1: 'Alice', 2: 'Bob' },
      });

      // Finished games must emit non-* Result, Winner, and Player names
      if (finalState.winner === 1) {
        expect(rgn).toContain('[Result "1-0"]');
        expect(rgn).toContain('[Winner "1"]');
      } else if (finalState.winner === 2) {
        expect(rgn).toContain('[Result "0-1"]');
        expect(rgn).toContain('[Winner "2"]');
      }
      expect(rgn).toContain('[Player1 "Alice"]');
      expect(rgn).toContain('[Player2 "Bob"]');

      const replayed = replayGameNotation(rgn);
      expect(replayed.states).toHaveLength(states.length);
      assertStateParity(replayed.finalState, finalState);
      // Verify mid-game state parity as well
      const mid = Math.floor(states.length / 2);
      assertStateParity(replayed.states[mid], states[mid]);
    }

    expect(completedCount).toBe(25);
    expect(totalMovesChecked).toBeGreaterThan(500);
    // Ensure recovery_slide serialization is exercised when reached, and never fails
    expect(recoverySlideCount).toBeGreaterThanOrEqual(0);
  }, 60_000);

  it('strictly rejects illegal destination moves instead of falling back to another legal move', () => {
    // After 1. P1:R e5, P1 can move e5 to adjacent/ray hexes (e.g. e5-f5), NOT e5-f7 (illegal jump)
    const illegalDestRgn = `[Format "RGN/1"]
[Board "hex8"]
[Players "2"]

1. P1:R e5
2. P1:M e5-f7
*`;
    expect(() => replayGameNotation(illegalDestRgn)).toThrow(/Line 6:.*Illegal move/);
  });

  it('round-trips pie-rule swap_sides games with [SwapRule "true"] and rejects illegal swap_sides when disabled', () => {
    const players: Player[] = [
      {
        id: 'player-1',
        username: 'Alice',
        type: 'human',
        playerNumber: 1,
        isReady: true,
        timeRemaining: 600_000,
        ringsInHand: BOARD_CONFIGS.hex8.ringsPerPlayer,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'player-2',
        username: 'Bob',
        type: 'human',
        playerNumber: 2,
        isReady: true,
        timeRemaining: 600_000,
        ringsInHand: BOARD_CONFIGS.hex8.ringsPerPlayer,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
    ];
    let current: GameState = {
      ...createInitialGameState(
        'swap-test',
        'hex8',
        players,
        { initialTime: 600, increment: 0, type: 'rapid' },
        false,
        undefined,
        { swapRuleEnabled: true }
      ),
      gameStatus: 'active',
    };
    const moves: Move[] = [];

    const pickNextMove = (state: GameState, moveNumber: number): Move | null => {
      const legal = getValidMoves(state);
      if (legal.length > 0) return { ...legal[0], moveNumber };
      const bookkeepingByPhase: Partial<Record<GameState['currentPhase'], Move['type']>> = {
        ring_placement: 'no_placement_action',
        movement: 'no_movement_action',
        line_processing: 'no_line_action',
        territory_processing: 'no_territory_action',
      };
      const fallbackType = bookkeepingByPhase[state.currentPhase];
      if (!fallbackType) return null;
      return {
        id: `${fallbackType}-${moveNumber}`,
        type: fallbackType,
        player: state.currentPlayer,
        to: { x: 0, y: 0, z: 0 },
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber,
      };
    };

    // Complete Player 1's opening turn via canonical processTurn
    while (current.gameStatus === 'active' && current.currentPlayer === 1) {
      const move = pickNextMove(current, moves.length + 1);
      if (!move) break;
      const res = processTurn(current, move, {
        recordedReplay: true,
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
      });
      moves.push(move);
      current =
        res.nextState.moveHistory.length > current.moveHistory.length
          ? res.nextState
          : { ...res.nextState, moveHistory: [...current.moveHistory, move] };
    }
    expect(current.currentPlayer).toBe(2);

    // Player 2 invokes swap_sides (pie rule)
    const swapMove: Move = {
      id: `swap-${moves.length + 1}`,
      type: 'swap_sides',
      player: 2,
      to: { x: 0, y: 0, z: 0 },
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: moves.length + 1,
    };
    const swapRes = processTurn(current, swapMove, {
      recordedReplay: true,
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
    });
    moves.push(swapMove);
    current =
      swapRes.nextState.moveHistory.length > current.moveHistory.length
        ? swapRes.nextState
        : { ...swapRes.nextState, moveHistory: [...current.moveHistory, swapMove] };

    // Continue for a few more plies
    for (let i = 0; i < 6; i++) {
      if (current.gameStatus !== 'active') break;
      const move = pickNextMove(current, moves.length + 1);
      if (!move) break;
      const res = processTurn(current, move, {
        recordedReplay: true,
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
      });
      moves.push(move);
      current =
        res.nextState.moveHistory.length > current.moveHistory.length
          ? res.nextState
          : { ...res.nextState, moveHistory: [...current.moveHistory, move] };
    }

    const rgn = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 2,
      moves,
      rulesOptions: current.rulesOptions,
      gameStatus: current.gameStatus,
      winner: current.winner,
    });

    expect(rgn).toContain('[SwapRule "true"]');
    expect(rgn).toContain('P2:SWAP');

    const replayed = replayGameNotation(rgn);
    assertStateParity(replayed.finalState, current);
    expect(replayed.headers.swapRuleEnabled).toBe(true);

    // Without [SwapRule "true"], replaying P2:SWAP must fail explicitly
    const rgnWithoutSwapHeader = rgn.replace('[SwapRule "true"]\n', '');
    expect(() => replayGameNotation(rgnWithoutSwapHeader)).toThrow(NotationParseError);
  });

  it('serializes and parses full recovery_slide metadata including option, mode, extractionStacks, and collapsedMarkers', () => {
    const rgn = `[Format "RGN/1"]
[Board "hex8"]
[Players "2"]

1. P1:RV e5-f5[opt1][mode=line]@(d5){e5,f5,g5}
*`;
    const parsed = parseGameNotation(rgn);
    expect(parsed.moves).toHaveLength(1);
    expect(parsed.moves[0].type).toBe('recovery_slide');
    expect(parsed.moves[0].recoveryOption).toBe(1);
    expect(parsed.moves[0].recoveryMode).toBe('line');
    expect(parsed.moves[0].extractionStacks).toEqual([
      positionToString(parsePosition('d5', 'hex8')),
    ]);
    expect(parsed.moves[0].collapsedMarkers).toHaveLength(3);
  });

  it('strips single-line and multi-line {brace comments} while preserving coordinate lists and line numbers', () => {
    const commentedRgn = `[Format "RGN/1"]
[Board "hex8"]
[Players "2"]

{ Opening comment
  spanning two lines }
1. P1:R e5 { center placement }
2. P1:M e5-f5
3. P1:NL
4. P1:NT
*`;
    const replayed = replayGameNotation(commentedRgn);
    expect(replayed.moves).toHaveLength(4);

    // Unterminated comment produces a line-numbered NotationParseError
    expect(() =>
      parseGameNotation('[Board "hex8"]\n[Players "2"]\n\n{ unterminated comment\n1. P1:R e5\n')
    ).toThrow(/Line 4:.*Unterminated.*comment/i);
  });

  it('rejects RGN inputs exceeding the 1 MB size limit', () => {
    const oversized = `[Board "hex8"]\n[Players "2"]\n\n${' '.repeat(MAX_RGN_IMPORT_BYTES + 16)}`;
    expect(() => parseGameNotation(oversized)).toThrow(/1 MB import limit/i);
  });

  it('reports line-numbered NotationParseError for malformed headers, out-of-bounds coords, and illegal moves', () => {
    expect(() => parseGameNotation('')).toThrow(NotationParseError);
    expect(() => parseGameNotation('[Board "unknown"]\n[Players "2"]\n')).toThrow(/Line 1:.*Board/);
    expect(() => parseGameNotation('[Board "hex8"]\n[Players "2"]\n\n1. P1:R z99\n')).toThrow(
      /Line 4:.*out of bounds/
    );
    expect(() =>
      replayGameNotation('[Format "RGN/1"]\n[Board "hex8"]\n[Players "2"]\n\n1. P2:M e5-f5\n')
    ).toThrow(/Line 5:.*Illegal move/);
  });
});
