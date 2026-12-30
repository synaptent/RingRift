import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { fingerprintGameState } from '../../../src/shared/engine/core';
import { getEffectiveRingsPerPlayer } from '../../../src/shared/engine/rulesConfig';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import {
  MAX_RGN_IMPORT_BYTES,
  NotationParseError,
  isStandardOpening,
  parseGameNotation,
  parsePosition,
  replayGameNotation,
  serializeGameNotation,
  serializeMoveToken,
} from '../../../src/shared/engine/gameNotation';
import recoveryLines from '../../fixtures/recovery-line-choices.json';
import { CreateGameSchema } from '../../../src/shared/validation/schemas';
import * as turnStart from '../../../src/shared/engine/turnStartLps';
import * as initialState from '../../../src/shared/engine/initialState';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import { formatPosition } from '../../../src/shared/engine/notation';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import * as turns from '../../../src/shared/engine/orchestration/turnOrchestrator';
import {
  BOARD_CONFIGS,
  positionToString,
  type BoardType,
  type GameState,
  type Move,
  type Player,
  type Position,
  type RulesOptions,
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

  // The board summary alone misses buried rings, the forced stack and turn points.
  expect(fingerprintGameState(actual)).toEqual(fingerprintGameState(expected));

  expect(actual.players.length).toBe(expected.players.length);
  for (let i = 0; i < expected.players.length; i++) {
    expect(actual.players[i].playerNumber).toBe(expected.players[i].playerNumber);
    expect(actual.players[i].ringsInHand).toBe(expected.players[i].ringsInHand);
    expect(actual.players[i].eliminatedRings).toBe(expected.players[i].eliminatedRings);
    expect(actual.players[i].territorySpaces).toBe(expected.players[i].territorySpaces);
  }
}

/** Answers every question with its first option. */
const firstOption = {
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
};

async function playRealGame(
  boardType: BoardType,
  numPlayers: number,
  maxMoves: number,
  seed = 7,
  rulesOptions?: RulesOptions
) {
  const playerKinds = Array.from({ length: numPlayers }, () => 'human' as const);
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers,
      playerKinds,
      ...(rulesOptions && { rulesOptions }),
    },
    interactionHandler: firstOption,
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

describe('RGN outcome consistency', () => {
  const start = '[Board "hex8"]\n[Players "2"]\n';
  const resign = '1. P1:RESIGN';
  it.each([
    ['[Winner "1abc"]', 3],
    ['[Winner "3"]', 3],
    ['[Winner "0"]', 3],
    ['[Result "P3"]', 3],
    ['[Result "won"]', 3],
    ['[Winner "1"]\n[Winner "2"]', 4],
    ['[Result "0-1"]\n[Result "1-0"]', 4],
    ['[Result "1-0"]\n[Winner "2"]', 4],
    ['[Winner "2"]\n[Result "1/2-1/2"]', 4],
    ['[Result "1-0"]\n1. P1:R b4x2 0-1', 4],
    ['[Winner "1"]\n1/2-1/2', 4],
    ['0-1\n1-0', 4],
    ['0-1\n1. P1:R b4x2', 4],
    ['1. P1:R b4x2 1-0 2. P1:M b4-b1', 3],
  ] as const)('rejects inconsistent or malformed declarations in %s', (tail, line) => {
    expect(() => parseGameNotation(start + tail)).toThrow(new RegExp('^Line ' + line + ':'));
  });

  it('checks parsed input and terminal outcome even when all declarations agree', () => {
    const valid = start + '[Result "P2"]\n[Winner "2"]\n' + resign + ' 0-1';
    expect(replayGameNotation(valid).finalState.winner).toBe(2);
    const parsed = parseGameNotation(valid);
    expect(() => replayGameNotation({ ...parsed, resultToken: 'P1' })).toThrow(NotationParseError);
    expect(() =>
      replayGameNotation(start + '[Result "P1"]\n[Winner "1"]\n' + resign + ' 1-0')
    ).toThrow(NotationParseError);
    expect(() => replayGameNotation(start + resign + ' 1/2-1/2')).toThrow(NotationParseError);
  });

  it('keeps unknown and missing results neutral and never ends a live game from a claim', () => {
    const move = '1. P1:R b4x2';
    const expected = replayGameNotation(start + move).finalState;
    for (const text of [
      '[Result "*"]\n' + move + ' *',
      '[Winner "1"]\n' + move + ' 1-0',
      '[Result "1/2-1/2"]\n' + move,
    ]) {
      const actual = replayGameNotation(start + text).finalState;
      expect(actual.gameStatus).toBe('active');
      expect(actual.winner).toBeUndefined();
      assertStateParity(actual, expected);
    }
    expect(replayGameNotation(start + resign + ' *').finalState.winner).toBe(2);
  });

  it('treats a simulated terminal draw as conclusive', () => {
    const replayTurn = turns.processTurn;
    const draw = jest.spyOn(turns, 'processTurn').mockImplementation((...args) => {
      const result = replayTurn(...args);
      return {
        ...result,
        nextState: {
          ...result.nextState,
          winner: undefined,
          currentPhase: 'game_over',
          gameStatus: 'completed',
        },
      };
    });
    try {
      const file = start + '1. P1:R b4x2 ';
      expect(replayGameNotation(file + '1/2-1/2').finalState.gameStatus).toBe('completed');
      expect(() => replayGameNotation(file + 'P2')).toThrow(/contradicts the replayed outcome/);
    } finally {
      draw.mockRestore();
    }
  });

  it('keeps identical declarations, aliases and closing comments', () => {
    const file = start + '[Result "P2"]\n[Result "P2"]\n[Winner "2"]\n' + resign + ' 0-1\n; end';
    expect(replayGameNotation(file).finalState.winner).toBe(2);
  });

  it('rejects reversal of a naturally completed game', async () => {
    const { moves, finalState } = await playRealGame('hex8', 2, 600, 110);
    expect(finalState.winner).toBeDefined();
    const file = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 2,
      moves,
      winner: finalState.winner === 2 ? 1 : 2,
    });
    expect(() => replayGameNotation(file)).toThrow(NotationParseError);
  });

  it('checks the final seat after swap, never the original name', () => {
    const file =
      start +
      '[SwapRule "true"]\n[Player1 "Amber"]\n[Player2 "Blue"]\n' +
      '1. P1:R b4x2\n2. P1:M b4-b1\n3. P1:NL\n4. P1:NT\n5. P2:SWAP\n6. P2:RESIGN';
    const valid = replayGameNotation(file + ' P1').finalState;
    expect(valid.players[0].username).toBe('Blue');
    expect(valid.winner).toBe(1);
    expect(() => replayGameNotation(file + ' P2')).toThrow(NotationParseError);
  });

  it.each([3, 4])(
    'requires a specific seat for %i players and leaves departures unresolved',
    (n) => {
      const prefix = start.replace('"2"', '"' + n + '"');
      const claim = '[Result "P' + n + '"]\n[Winner "' + n + '"]\n';
      expect(parseGameNotation(prefix + claim).headers.winner).toBe(n);
      expect(() => parseGameNotation(prefix + claim + 'P1')).toThrow(NotationParseError);
      expect(() => parseGameNotation(prefix + '1-0')).toThrow(NotationParseError);
      expect(() => parseGameNotation(prefix + '[Winner "' + (n + 1) + '"]')).toThrow(
        NotationParseError
      );
      for (const departure of ['RESIGN', 'TIMEOUT']) {
        const end = replayGameNotation(prefix + claim + '1. P1:' + departure).finalState;
        expect(end.winner).toBeUndefined();
      }
    }
  );
});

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

  const boards: BoardType[] = ['hex8', 'square8', 'square19', 'hexagonal'];
  const games = boards.flatMap((boardType) =>
    [2, 3, 4].map((numPlayers) => ({ boardType, numPlayers }))
  );

  describe.each(['standard', 'classic'])('%s games', (mode) => {
    it.each(games)('round-trips every step on $boardType with $numPlayers players', async ({
      boardType,
      numPlayers,
    }) => {
      const rules = rulesForNewGame(boardType, numPlayers, { classic: mode === 'classic' });
      const maxMoves = boardType === 'square19' || boardType === 'hexagonal' ? 12 : 24;
      const { finalState, states, moves } = await playRealGame(
        boardType,
        numPlayers,
        maxMoves,
        7,
        rules
      );
      expect(moves.length).toBeGreaterThanOrEqual(4);

      const rgn = exported(finalState);
      const parsed = parseGameNotation(rgn);
      expect(parsed.headers.boardType).toBe(boardType);
      expect(parsed.headers.numPlayers).toBe(numPlayers);
      expect(parsed.moves).toHaveLength(moves.length);

      const replayed = replayGameNotation(rgn);
      expect(replayed.states).toHaveLength(states.length);
      // RGN omits the ring supply when it equals the board default.
      const effectiveRules = (options?: RulesOptions) => ({
        ...options,
        ringsPerPlayer: getEffectiveRingsPerPlayer(boardType, options),
      });
      for (const [step, state] of states.entries()) {
        const actual = replayed.states[step];
        expect(effectiveRules(actual.rulesOptions)).toEqual(effectiveRules(rules));
        assertStateParity(actual, state);
      }
    });
  });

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
        ...(finalState.winner !== undefined && { winner: finalState.winner }),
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
    expect(recoverySlideCount).toBeGreaterThan(0);
  }, 60_000);

  describe('recovery choices in RGN', () => {
    let prefix: string;
    let before: GameState;
    beforeAll(async () => {
      const { moves, states } = await playRealGame('hex8', 2, 132, 207);
      prefix = serializeGameNotation({
        boardType: 'hex8',
        numPlayers: 2,
        moves: moves.slice(0, 132),
      });
      expect(prefix).toContain('132. P2:RV i8-i9[mode=stack_strike]@(h7)');
      before = states[131];
    });
    const payment = (value: string) =>
      prefix.replace('stack_strike]@(h7)', 'stack_strike]' + value);

    it.each(['h7', 'f4', 'e8'])('pays from the named stack %s, including after export', (cell) => {
      const input = payment(`@(${cell})`);
      const key = positionToString(parsePosition(cell, 'hex8'));
      const move = getValidMoves(before).find(
        (m) =>
          m.type === 'recovery_slide' &&
          serializeMoveToken(m, 'hex8') === `P2:RV i8-i9[mode=stack_strike]@(${cell})`
      );
      if (!move) throw new Error('Expected a legal stack strike');
      const result = replayGameNotation(input);
      expect(result.moves[131].extractionStacks).toEqual([key]);
      assertStateParity(
        result.finalState,
        processTurn(before, move, {
          recordedReplay: true,
          skipAutoLineProcessing: true,
          skipSingleTerritoryAutoProcess: true,
        }).nextState
      );
      const exported = serializeGameNotation({
        boardType: 'hex8',
        numPlayers: 2,
        moves: result.moves,
      });
      expect(exported).toEqual(input);
      assertStateParity(replayGameNotation(exported).finalState, result.finalState);
    });

    it.each(['', '@()', '@(e5)', '@(h7,h7)'])(
      'rejects an ambiguous or invalid strike payment "%s" on its line',
      (value) => {
        const input = payment(value);
        const line = input.split('\n').findIndex((text) => text.startsWith('132. ')) + 1;
        expect(() => replayGameNotation(input)).toThrow(
          new RegExp(`Line ${line}: ${value ? '' : 'Ambiguous recovery'}`)
        );
      }
    );

    // Put one marker just above the gap in a five-cell line. Either four-cell
    // segment is free or the whole line can be collapsed by paying from h1.
    function overlength(suffix: string) {
      const game = replayGameNotation('[Board "square8"]\n[Players "2"]\n\n*').finalState;
      game.currentPhase = 'movement';
      game.players[0].ringsInHand = 0;
      for (const [x, y] of [
        [0, 3],
        [1, 3],
        [2, 2],
        [3, 3],
        [4, 3],
      ]) {
        game.board.markers.set(`${x},${y}`, { position: { x, y }, player: 1, type: 'regular' });
      }
      game.board.stacks.set('7,7', {
        position: { x: 7, y: 7 },
        rings: [2, 1],
        stackHeight: 2,
        capHeight: 1,
        controllingPlayer: 2,
      });
      const opening = jest.spyOn(initialState, 'createInitialGameState').mockReturnValueOnce(game);
      try {
        return replayGameNotation(`[Board "square8"]\n[Players "2"]\n\n1. P1:RV c6-c5${suffix}\n*`);
      } finally {
        opening.mockRestore();
      }
    }

    it.each(['', '[opt2][mode=line]', '[opt1][mode=line]@()'])(
      'never guesses a payment or segment for c6-c5%s',
      (suffix) => {
        expect(() => overlength(suffix)).toThrow(/Line 4:/);
      }
    );

    it('preserves a unique payment, a listed paid line and both explicit free segments', () => {
      const paid = overlength('[opt1][mode=line]');
      expect(paid.moves[0].extractionStacks).toEqual(['7,7']);
      assertStateParity(
        paid.finalState,
        overlength('[opt1][mode=line]@(h1){a5,b5,c5,d5,e5}').finalState
      );
      for (const segment of ['a5,b5,c5,d5', 'b5,c5,d5,e5']) {
        const suffix = `[opt2][mode=line]{${segment}}`;
        const free = overlength(suffix);
        expect(free.moves[0].extractionStacks).toEqual([]);
        expect(serializeMoveToken(free.moves[0], 'square8')).toBe('P1:RV c6-c5' + suffix);
      }
    });
  });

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
      ...(current.rulesOptions && { rulesOptions: current.rulesOptions }),
      gameStatus: current.gameStatus,
      ...(current.winner !== undefined && { winner: current.winner }),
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

  it.each([
    ['hex8', 'e5', 'e5-f5', ''],
    ['square8', 'd4x2', 'd4-d6[top]', '[LeaveRing "either"]'],
  ])('keeps moves after braces in line comments on %s', (board, placement, move, rules) => {
    const start = `[Board "${board}"]\n[Players "2"]\n${rules}\n1. P1:R ${placement}`;
    const second = `2. P1:M ${move}`;
    const reference = replayGameNotation(`${start}\n${second}\n*`);
    const annotated = `${start} ; example {\r\n${second}\r\n; }\r\n*`;
    const replayed = replayGameNotation(annotated);
    expect(replayed.moves).toHaveLength(2);
    assertStateParity(replayed.finalState, reference.finalState);
  });

  it('respects the first comment delimiter and keeps payloads and error lines intact', () => {
    const start = '[Board "hex8"]\n[Players "2"]\n{ note ; } 1. P1:PL e5{e5,f5} ; {\n';
    const parsed = parseGameNotation(start + '2. P1:NT ; {');
    expect(parsed.moves[0].collapsedMarkers).toHaveLength(2);
    expect(parsed.moves[1].line).toBe(4);
    expect(() => parseGameNotation(start + '{ real comment')).toThrow(/Line 4:.*Unterminated/);
    expect(() => parseGameNotation(start + '2. P1:R z99')).toThrow(/Line 4:.*bounds/);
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

describe('RGN departure export', () => {
  it.each([
    [3, 'RESIGN'],
    [3, 'TIMEOUT'],
    [4, 'RESIGN'],
    [4, 'TIMEOUT'],
  ] as const)('keeps %ip %s neutral until the outcome is known', (numPlayers, opcode) => {
    const game = replayGameNotation(`[Board "hex8"]\n[Players "${numPlayers}"]\n1. P1:${opcode} *`);
    expect(game.finalState.gameStatus).toBe('completed');
    expect(game.finalState.winner).toBeUndefined();
    const input = {
      boardType: 'hex8',
      numPlayers,
      moves: game.moves,
      gameStatus: game.finalState.gameStatus,
    } as const;
    const text = serializeGameNotation(input);
    expect(parseGameNotation(text)).toMatchObject({ headers: { result: '*' }, resultToken: '*' });
    expect(text).not.toContain('[Winner');
    const replayed = replayGameNotation(text);
    expect(replayed.finalState.winner).toBeUndefined();
    expect(serializeGameNotation({ ...input, moves: replayed.moves })).toBe(text);
    expect(parseGameNotation(serializeGameNotation({ ...input, winner: 2 }))).toMatchObject({
      headers: { result: 'P2', winner: 2 },
      resultToken: 'P2',
    });
  });
});

/** Replay `body` from a position that the notation itself cannot describe. */
function replayFrom(position: GameState, body: string) {
  const opening = jest.spyOn(initialState, 'createInitialGameState').mockReturnValueOnce(position);
  try {
    return replayGameNotation(
      `[Board "${position.boardType}"]\n[Players "${position.players.length}"]\n${body}`
    );
  } finally {
    opening.mockRestore();
  }
}

const emptyBoard = (board: BoardType, seats: number) =>
  replayGameNotation(`[Board "${board}"]\n[Players "${seats}"]\n*`).finalState;

function mark(state: GameState, cells: Position[], player = 1) {
  for (const position of cells) {
    state.board.markers.set(positionToString(position), { position, player, type: 'regular' });
  }
}

const exported = (state: GameState) =>
  serializeGameNotation({
    boardType: state.boardType,
    numPlayers: state.players.length,
    moves: state.moveHistory,
    ...(state.rulesOptions && { rulesOptions: state.rulesOptions }),
    ...(state.winner !== undefined && { winner: state.winner }),
    gameStatus: state.gameStatus,
  });

describe('RGN headers are read exactly', () => {
  const file = (head: string, body = '*') => `[Board "hex8"]\n${head}\n${body}`;

  it.each(['2xyz', '2.5', '02', ' 2', '5', '1', ''])('refuses [Players "%s"]', (value) => {
    expect(() => parseGameNotation(file(`[Players "${value}"]`))).toThrow(/^Line 2:.*Players/);
  });

  it.each([
    '[SwapRule "yes"]',
    '[Departures "stop"]',
    '[RingsPerPlayer "0"]',
    '[RingsPerPlayer "12a"]',
    '[LastPlayerRounds "-1"]',
    '[Players "4"]',
  ])('refuses %s on its line', (tag) => {
    expect(() => parseGameNotation(file(`[Players "3"]\n${tag}`))).toThrow(/^Line 3:/);
  });

  it('allows the same rings and rounds as an online game', () => {
    const online = (rulesOptions: object) =>
      !CreateGameSchema.safeParse({ rulesOptions }).error?.issues.some(
        ({ path }) => path[0] === 'rulesOptions'
      );
    const imported = (tag: string) => {
      try {
        return Boolean(parseGameNotation(file('[Players "2"]\n' + tag)));
      } catch {
        return false;
      }
    };
    for (const n of [0, 1, 9, 10, 11, 99, 100, 199, 200, 201, 999]) {
      expect(imported(`[RingsPerPlayer "${n}"]`)).toBe(online({ ringsPerPlayer: n }));
      expect(imported(`[LastPlayerRounds "${n}"]`)).toBe(online({ lpsRoundsRequired: n }));
    }
    expect(imported('[RingsPerPlayer "200"]')).toBe(true);
    expect(imported('[LastPlayerRounds "10"]')).toBe(true);
  });

  it.each(['1. P1:R ', '[Site ', '1. P1:R e5 ('])(
    'keeps the message short for a very long line starting with %s',
    (start) => {
      const read = () => parseGameNotation(file(`[Players "2"]\n${start}${'x'.repeat(500000)}`));
      expect(read).toThrow(/^Line 3: .{40,250}$/);
      expect(read).toThrow('…');
    }
  );

  it('refuses a rule for departures in a two-player game', () => {
    expect(() => parseGameNotation(file('[Players "2"]\n[Departures "play-on"]'))).toThrow(
      /^Line 3:.*three or four/
    );
  });

  it.each([
    ['[Players "2"]', '[Players "3"]'],
    ['[Event "Club"]', '[Event "Final"]'],
    ['[Board "hex8"]', '[Board "square8"]'],
  ])('refuses %s followed by %s, but allows an exact repeat', (first, second) => {
    const text = (last: string) => `[Board "hex8"]\n[Players "2"]\n${first}\n${last}\n*`;
    expect(() => parseGameNotation(text(second))).toThrow(/^Line 4:/);
    expect(() => parseGameNotation(text(first))).not.toThrow();
  });

  it('notices a move that is missing from the list', () => {
    expect(() =>
      parseGameNotation(file('[Players "2"]', '1. P1:R e5\n2. P1:M e5-f5\n4. P1:NT'))
    ).toThrow(/^Line 5: Expected move 3 but found move 4/);
  });

  it('keeps a name with a line break or quotes on one line', () => {
    const text = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 2,
      moves: [],
      playerNames: { 1: 'Ann\n[Winner "2"]', 2: 'Bo\\b' },
    });
    const { headers } = parseGameNotation(text);
    expect(headers.playerNames).toEqual({ 1: 'Ann [Winner "2"]', 2: 'Bo\\b' });
    expect(headers.winner).toBeUndefined();
  });
});

describe('RGN keeps the rules a game was played under', () => {
  /** Three or four people; some run out of time and the others play on. */
  function playWithTimeouts(seats: number, timeoutTurns: number[], maxMoves: number, seed = 5) {
    const engine = new ClientSandboxEngine({
      config: {
        boardType: 'hex8',
        numPlayers: seats,
        playerKinds: Array.from({ length: seats }, () => 'human' as const),
      },
      interactionHandler: firstOption,
      traceMode: false,
    });
    return { engine, play: () => run(engine, timeoutTurns, maxMoves, seed) };
  }

  async function run(engine: ClientSandboxEngine, timeouts: number[], max: number, seed: number) {
    let rng = seed;
    let turn = 0;
    for (let i = 0; i < max; i++) {
      const state = engine.getGameState();
      if (state.gameStatus !== 'active') break;
      if (state.currentPhase === 'ring_placement' && timeouts.includes(turn++)) {
        expect(engine.forfeitOnTime(state.currentPlayer)).toBe(true);
        continue;
      }
      const moves = engine.getValidMoves(state.currentPlayer);
      if (!moves.length) break;
      rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
      await engine.applyCanonicalMove(moves[rng % moves.length]);
    }
    return engine.getGameState();
  }

  it.each([
    [3, [4], 60],
    [3, [4], 600],
    [4, [2, 6], 90],
    [4, [2, 6], 600],
  ])('%i players: replays a game that went on after departures at turns %j', async (n, at, max) => {
    const { engine, play } = playWithTimeouts(n, at, max);
    const final = await play();
    expect(final.moveHistory.filter((m) => m.type === 'timeout')).toHaveLength(at.length);
    expect(final.moveHistory[final.moveHistory.length - 1].type).not.toBe('timeout');
    const text = exported(final);
    expect(text).toContain('[Departures "play-on"]');
    const replayed = replayGameNotation(text);
    // A raw board snapshot can predate its own timeout record. Use the sandbox's
    // resumable playback so the comparison includes exactly who had left by each step.
    const playback = engine.getPlaybackUntil(final.moveHistory.length);
    if (!playback) throw new Error('Missing sandbox playback for departure game');
    const expected = [playback.initial, ...playback.snapshots];
    expect(replayed.states).toHaveLength(expected.length);
    for (const [step, state] of expected.entries()) {
      assertStateParity(replayed.states[step], state);
    }
    assertStateParity(replayed.finalState, final);
    expect(replayed.finished).toBe(final.gameStatus !== 'active');
    expect(exported(replayed.finalState)).toBe(text);

    // Without the rule the first departure ends the game, and the error says so.
    expect(() => replayGameNotation(text.replace('[Departures "play-on"]\n', ''))).toThrow(
      /after game already ended .*add \[Departures "play-on"\]/
    );
  });

  it('exports a two-player timeout, which is not a move, as a finished game', async () => {
    const { engine, play } = playWithTimeouts(2, [], 12);
    await play();
    const live = engine.getGameState();
    expect(replayGameNotation(exported(live))).toMatchObject({ finished: false });
    expect(engine.forfeitOnTime(live.currentPlayer)).toBe(true);
    const ended = engine.getGameState();
    expect(ended.moveHistory).toHaveLength(live.moveHistory.length);
    const replayed = replayGameNotation(exported(ended));
    expect(replayed).toMatchObject({ finished: true, declaredOutcome: ended.winner });
    // The claim is reported, never written into the replayed position.
    expect(replayed.finalState.gameStatus).toBe('active');
    expect(replayed.finalState.winner).toBeUndefined();
  });

  it('treats a declared draw and an abandoned game as finished', () => {
    const file = '[Board "hex8"]\n[Players "2"]\n';
    const move = '1. P1:R b4x2';
    expect(replayGameNotation(`${file}${move} 1/2-1/2`)).toMatchObject({
      finished: true,
      declaredOutcome: 'draw',
    });
    const { moves } = replayGameNotation(file + move);
    const text = serializeGameNotation({
      boardType: 'hex8',
      numPlayers: 2,
      moves,
      gameStatus: 'abandoned',
    });
    expect(text).toContain('[Termination "abandoned"]');
    expect(text).toContain('[Result "*"]');
    const abandoned = replayGameNotation(text);
    expect(abandoned.finished).toBe(true);
    expect(abandoned.declaredOutcome).toBeUndefined();
    // Another program's wording does not end the game.
    expect(replayGameNotation(`${file}[Termination "normal"]\n${move}`)).toMatchObject({
      finished: false,
      headers: { extra: { Termination: 'normal' } },
    });
  });

  it('keeps a different number of rings and rounds, and omits the standard ones', () => {
    const base = { boardType: 'hex8', numPlayers: 2, moves: [] } as const;
    const text = serializeGameNotation({
      ...base,
      rulesOptions: { ringsPerPlayer: 9, lpsRoundsRequired: 2 },
    });
    const { finalState } = replayGameNotation(text);
    expect(finalState.players.map((p) => p.ringsInHand)).toEqual([9, 9]);
    expect(finalState).toMatchObject({ totalRingsInPlay: 18, lpsRoundsRequired: 2 });
    const standard = serializeGameNotation({
      ...base,
      rulesOptions: {
        ringsPerPlayer: BOARD_CONFIGS.hex8.ringsPerPlayer,
        lpsRoundsRequired: 3,
      },
    });
    expect(standard).not.toMatch(/RingsPerPlayer|LastPlayerRounds/);
  });

  it('knows whether a game began from the empty board', () => {
    const start = emptyBoard('hex8', 2);
    expect(isStandardOpening(start)).toBe(true);
    expect(isStandardOpening(replayGameNotation(exported(start)).states[0])).toBe(true);
    expect(isStandardOpening({ ...start, currentPlayer: 2 })).toBe(false);
    mark(start, [{ x: 0, y: 0, z: 0 }]);
    expect(isStandardOpening(start)).toBe(false);
  });
});

describe('RGN replays recordings from older versions of the game', () => {
  it('plays on past a last-player win only while a finished recording has moves left', () => {
    const sample = '1. P1:R e5\n2. P1:M e5-f5\n3. P1:NL\n4. P1:NT\n5. P2:R d5\n6. P2:M d5-c5';
    const file = '[Board "hex8"]\n[Players "2"]\n' + sample;
    const replay = (text: string) => {
      // The first turn to end reports a win, as when the rounds were counted differently.
      const win = jest.spyOn(turnStart, 'trackTurnStartLps').mockReturnValueOnce(1);
      try {
        return replayGameNotation(text);
      } finally {
        win.mockRestore();
      }
    };
    expect(replay(file + ' 1-0').moves).toHaveLength(6);
    expect(() => replay(file)).toThrow(/Line 7:.*after game already ended/);
  });

  it('accepts only actions the engine allows, from the player to move', () => {
    const file = '[Board "hex8"]\n[Players "2"]\n1. ';
    expect(() => replayGameNotation(file + 'P1:S')).toThrow(/^Line 3:/);
    expect(() => replayGameNotation(file + 'P2:NP')).toThrow(/^Line 3: Illegal move/);
  });
});

describe('RGN names the exact line that was collapsed', () => {
  const at = ([x, y, z]: number[]): Position => (z === undefined ? { x, y } : { x, y, z });

  function recoveryPosition(c: (typeof recoveryLines.cases)[number]) {
    const state = emptyBoard(c.board as BoardType, 2);
    state.currentPhase = 'movement';
    state.players[0].ringsInHand = 0;
    const cells = c.lines.flat().filter((cell) => String(cell) !== String(c.to));
    mark(state, [...cells, c.from].map(at));
    const position = at(c.stack);
    state.board.stacks.set(positionToString(position), {
      position,
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    return state;
  }

  const collapsed = (state: GameState) => [...state.board.collapsedSpaces.keys()].sort();

  it.each(recoveryLines.cases)('round-trips every recovery choice of $name', (c) => {
    const slides = getValidMoves(recoveryPosition(c)).filter(
      (m) =>
        m.type === 'recovery_slide' &&
        positionToString(m.from!) === positionToString(at(c.from)) &&
        positionToString(m.to) === positionToString(at(c.to))
    );
    expect(slides).toHaveLength(c.choices.length);
    for (const move of slides) {
      const token = serializeMoveToken(move, c.board as BoardType);
      const { finalState, moves } = replayFrom(recoveryPosition(c), `1. ${token}`);
      expect(collapsed(finalState)).toEqual(move.collapsePositions!.map(positionToString).sort());
      expect(serializeMoveToken(moves[0], c.board as BoardType)).toBe(token);

      // The paying stack may also be written as raw coordinates.
      if (move.extractionStacks?.length) {
        const stacks = move.extractionStacks.map((key) => `(${key})`).join(',');
        const raw = token.replace(/@\([^)]*\)/, `@(${stacks})`);
        expect(raw).not.toBe(token);
        const again = replayFrom(recoveryPosition(c), `1. ${raw}`);
        assertStateParity(again.finalState, finalState);
      }
    }

    // Older recordings name the payment but not the line. The engine has a rule for them.
    const paid = slides.find((m) => m.recoveryOption === 1)!;
    const { collapsePositions: _line, ...older } = paid;
    const text = `1. ${serializeMoveToken(older as Move, c.board as BoardType)}`;
    const expected = processTurn(recoveryPosition(c), older as Move, {
      recordedReplay: true,
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
    }).nextState;
    expect(collapsed(replayFrom(recoveryPosition(c), text).finalState)).toEqual(
      collapsed(expected)
    );
  });

  it('distinguishes the whole line from each part of it, in any order of cells', () => {
    const line = [0, 1, 2, 3, 4].map((x) => ({ x, y: 3 }));
    const position = () => {
      const state = emptyBoard('square8', 2);
      state.currentPhase = 'line_processing';
      mark(state, line);
      return state;
    };
    const options = getValidMoves(position()).filter((m) => m.type === 'choose_line_option');
    expect(options.map((m) => m.collapsedMarkers!.length).sort()).toEqual([4, 4, 5]);
    for (const option of options) {
      const token = serializeMoveToken(option, 'square8');
      const { moves, finalState } = replayFrom(position(), `1. ${token}`);
      expect(moves[0].collapsedMarkers).toEqual(option.collapsedMarkers);
      expect(collapsed(finalState)).toEqual(option.collapsedMarkers!.map(positionToString).sort());
    }
    const whole = replayFrom(position(), '1. P1:CL a5{e5,d5,c5,b5,a5}').finalState;
    expect(collapsed(whole)).toHaveLength(5);
    expect(() => replayFrom(position(), '1. P1:CL a5')).toThrow(/^Line 3: Ambiguous move/);
  });

  it('refuses a paid recovery that lists other cells than its line', () => {
    const state = emptyBoard('square8', 2);
    state.currentPhase = 'movement';
    state.players[0].ringsInHand = 0;
    mark(state, [
      { x: 0, y: 3 },
      { x: 1, y: 3 },
      { x: 2, y: 2 },
      { x: 3, y: 3 },
    ]);
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      rings: [2, 1],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 2,
    });
    const move = '1. P1:RV c6-c5[opt1][mode=line]@(h1)';
    expect(
      collapsed(replayFrom(structuredClone(state), `${move}{a5,b5,c5,d5}`).finalState)
    ).toEqual(['0,3', '1,3', '2,3', '3,3']);
    expect(() => replayFrom(structuredClone(state), `${move}{a1,b1,c1,d1}`)).toThrow(/^Line 3:/);
  });
});
