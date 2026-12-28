import type { SerializedGameState } from '../engine/contracts/serialization';
import type { Move } from '../types/game';

/** The public projection omits replay history and source metadata. */
export interface PuzzleBundleV1 {
  schema_version: 1;
  theme: 'chain_capture';
  count: number;
  puzzles: PuzzleV1[];
}

export interface PuzzleSolutionV1 {
  moves: Pick<Move, 'type' | 'player' | 'from' | 'to' | 'captureTarget'>[];
  score: number;
  second_best_score: number;
  margin: number;
}

export interface PuzzleV1 {
  id: string;
  state: SerializedGameState;
  solution: PuzzleSolutionV1;
}

export type ChainPuzzle = PuzzleV1;

interface SourcePuzzle extends PuzzleV1 {
  schema_version: number;
  theme: string;
  board_type: string;
  num_players: number;
  player_to_move: number;
}

/** Publish only the puzzle, keeping stable links and Python's bottom-first
 * stack order. Full replay histories and source records stay in the corpus. */
export function compactChainBank(json: string): string {
  const bank = JSON.parse(json);
  if (
    bank.schema_version !== 1 ||
    bank.theme !== 'chain_capture' ||
    !Array.isArray(bank.puzzles) ||
    !bank.count ||
    bank.count !== bank.puzzles.length
  )
    throw Error('Invalid chain puzzle file');
  const puzzles: PuzzleV1[] = bank.puzzles.map((entry: SourcePuzzle): PuzzleV1 => {
    const { id, state, solution } = entry;
    const {
      board,
      currentPlayer,
      currentPhase,
      gameStatus,
      mustMoveFromStackKey,
      victoryThreshold,
      territoryVictoryThreshold,
      totalRingsInPlay,
      totalRingsEliminated,
      lpsRoundsRequired,
    } = state;
    const { moves, score, second_best_score, margin } = solution;
    if (
      entry.schema_version !== bank.schema_version ||
      entry.theme !== bank.theme ||
      entry.board_type !== board.type ||
      entry.num_players !== state.players.length ||
      entry.player_to_move !== currentPlayer ||
      board.type !== 'hex8' ||
      state.players.length !== 2 ||
      currentPhase !== 'movement' ||
      gameStatus !== 'active' ||
      state.winner != null
    )
      throw Error('Expected an active two-player hex8 puzzle');
    return {
      id,
      state: {
        board,
        currentPlayer,
        currentPhase,
        gameStatus,
        ...(mustMoveFromStackKey != null && { mustMoveFromStackKey }),
        victoryThreshold,
        territoryVictoryThreshold,
        ...(state.territoryVictoryMinimum != null && {
          territoryVictoryMinimum: state.territoryVictoryMinimum,
        }),
        ...(totalRingsInPlay != null && { totalRingsInPlay }),
        ...(totalRingsEliminated != null && { totalRingsEliminated }),
        ...(lpsRoundsRequired != null && { lpsRoundsRequired }),
        ...(state.rulesOptions && { rulesOptions: state.rulesOptions }),
        players: state.players.map(
          ({ playerNumber, ringsInHand, eliminatedRings, territorySpaces }) => ({
            playerNumber,
            ringsInHand,
            eliminatedRings,
            territorySpaces,
          })
        ),
        turnNumber: 1,
        moveHistory: [],
      },
      solution: {
        moves: moves.map(({ type, player, from, to, captureTarget }) => {
          if (!from || !captureTarget || !to) throw Error('Incomplete capture in puzzle solution');
          return { type, player, from, to, captureTarget };
        }),
        score,
        second_best_score,
        margin,
      },
    };
  });
  return JSON.stringify({
    schema_version: 1,
    theme: 'chain_capture',
    count: puzzles.length,
    puzzles,
  } satisfies PuzzleBundleV1);
}
