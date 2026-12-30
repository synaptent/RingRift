/** The 10x10 board: an option for the practice board, marked as still being tested. */
import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import games from '../fixtures/board-10x10-games.json';
import { BoardPicker } from '../../src/client/components/BoardPicker';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { AI_QUICK_PLAY_OPTIONS } from '../../src/client/config/aiQuickPlay';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { computeTerritoryVictoryMinimum } from '../../src/shared/engine/core';
import { replayGameNotation, serializeGameNotation } from '../../src/shared/engine/gameNotation';
import { findAllLines } from '../../src/shared/engine/lineDetection';
import { formatPosition } from '../../src/shared/engine/notation';
import { getEffectiveLineLengthThreshold } from '../../src/shared/engine/rulesConfig';
import {
  isPracticeOnlyBoard,
  rulesForNewGame,
  staysOnDevice,
} from '../../src/shared/engine/standardRules';
import {
  BOARD_CONFIGS,
  type BoardType,
  type GameState,
  type Move,
  type RulesOptions,
} from '../../src/shared/types/game';
import { CoordinateUtils } from '../../src/shared/types/gameRecord';
import {
  CreateGameSchema,
  MatchmakingPreferencesSchema,
} from '../../src/shared/validation/schemas';

const [recorded] = games;

const game = (count: number): GameState =>
  new ClientSandboxEngine({
    config: {
      boardType: 'square10',
      numPlayers: count,
      playerKinds: Array.from({ length: count }, () => 'human' as const),
      rulesOptions: rulesForNewGame('square10', count),
    },
    interactionHandler: { requestChoice: jest.fn() },
  }).getGameState();

describe('the 10x10 board', () => {
  it.each([
    [2, 60, 51],
    [3, 48, 41],
    [4, 42, 34],
  ])('has the numbers for %i players', (count, points, land) => {
    const rules = rulesForNewGame('square10', count);
    expect(rules).toMatchObject({
      ringsPerPlayer: 36,
      pointsTarget: points,
      territoryClaim: 'keep-a-stack',
    });
    expect(getEffectiveLineLengthThreshold('square10', count)).toBe(4);
    expect(computeTerritoryVictoryMinimum(100, count, rules)).toBe(land);
    const state = game(count);
    expect(state.board).toMatchObject({ type: 'square10', size: 10 });
    expect(state.players.map((player) => player.ringsInHand)).toEqual(Array(count).fill(36));
  });

  it('has the land target and the claim rule with three or four players', () => {
    for (const count of [2, 3, 4]) {
      const { landTarget, claimStacks, territoryRules } = rulesForNewGame('square10', count);
      expect(landTarget).toBe(count > 2 ? 'alone' : undefined);
      expect(claimStacks).toBe(count > 2 ? 'one-player' : undefined);
      expect(territoryRules).toBeUndefined();
    }
  });

  it('has 100 spaces, named a1 to j10', () => {
    const all = CoordinateUtils.getAllPositions('square10');
    expect(all).toHaveLength(BOARD_CONFIGS.square10.totalSpaces);
    expect(CoordinateUtils.isValid({ x: 9, y: 9 }, 'square10')).toBe(true);
    expect(CoordinateUtils.isValid({ x: 10, y: 0 }, 'square10')).toBe(false);
    expect(
      formatPosition({ x: 9, y: 0 }, { boardType: 'square10', squareRankFromBottom: true })
    ).toBe('j10');
    const first = getValidMoves(game(2)).filter((move) => move.type === 'place_ring');
    expect(new Set(first.map(({ to }) => `${to?.x},${to?.y}`)).size).toBe(100);
  });

  it.each([2, 3, 4])('needs four markers for a line with %i players', (count) => {
    const { board } = game(count);
    const put = (x: number) =>
      board.markers.set(`${x},9`, { player: 1, position: { x, y: 9 }, type: 'regular' });
    [6, 7, 8].forEach(put);
    expect(findAllLines(board, count)).toEqual([]);
    put(9);
    expect(findAllLines(board, count)).toHaveLength(1);
  });

  it('can be written down and played again', () => {
    const moves = recorded.steps.map(
      ({ move }, i) =>
        ({ ...move, id: `${i}`, moveNumber: i + 1, timestamp: new Date(0), thinkTime: 0 }) as Move
    );
    const rulesOptions = recorded.rules as RulesOptions;
    const text = serializeGameNotation({
      boardType: 'square10',
      numPlayers: recorded.players,
      moves,
      rulesOptions,
    });
    expect(text).toContain('[Board "square10"]');
    const { finalState } = replayGameNotation(text);
    expect(finalState).toMatchObject({ boardType: 'square10', gameStatus: 'completed' });
    expect(finalState.moveHistory).toHaveLength(moves.length);
  });

  it('stays on this device and out of online games', () => {
    const boards = Object.keys(BOARD_CONFIGS) as BoardType[];
    expect(boards.filter(isPracticeOnlyBoard)).toEqual(['square10']);
    expect(staysOnDevice('square10', undefined)).toBe(true);
    expect(staysOnDevice('square8', rulesForNewGame('square8', 2))).toBe(false);
    expect(AI_QUICK_PLAY_OPTIONS.some(({ boardType }) => isPracticeOnlyBoard(boardType))).toBe(
      false
    );
    for (const schema of [CreateGameSchema, MatchmakingPreferencesSchema]) {
      const problems = schema.safeParse({ boardType: 'square10' }).error?.issues ?? [];
      expect(problems.find(({ path }) => path[0] === 'boardType')?.message).toBe(
        'The 10x10 board can only be played on the practice board'
      );
    }
  });

  it('is offered on the practice board only, and marked as being tested', () => {
    const { rerender } = render(<BoardPicker value="square8" onChange={jest.fn()} />);
    expect(screen.getAllByRole('radio')).toHaveLength(5);
    expect(screen.getByText(/100 spaces\. Still being tested/)).toBeInTheDocument();
    rerender(<BoardPicker online value="square8" onChange={jest.fn()} />);
    expect(screen.getAllByRole('radio')).toHaveLength(4);
    expect(screen.queryByText(/Still being tested/)).toBeNull();
  });
});
