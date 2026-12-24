import * as fs from 'fs';
import * as path from 'path';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import type { BoardType, GameState, Move, Player } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';

/** Territory, eliminated rings, markers (0), one-ring stacks (1), rings in hand (0). */
export type SeatRow = number[];

interface Expected {
  /** Place of seat 1, 2, ... */
  ranks: number[];
  unknown: number[];
}
export interface RankedPosition extends Expected {
  winner: number;
  seats: SeatRow[];
}
export interface RankedGame extends Expected {
  board: BoardType;
  ringsPerPlayer: number;
  seed: number;
  kind: 'turn' | 'same_turn' | 'other';
  winner: number;
  /** Turn each seat lost its last ring, null if it never did. */
  turns: Array<number | null>;
  moves: Array<Record<string, unknown>>;
}

/** Written by ai-service/scripts/generate_final_ranking_cases.py. Python checks the same file. */
export const cases: { positions: RankedPosition[]; games: RankedGame[] } = JSON.parse(
  fs.readFileSync(path.join(__dirname, '../fixtures/final-ranking.json'), 'utf8')
);

export function rankingPlayers(count: number, ringsInHand = 0): Player[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `p${i + 1}`,
    username: `Player ${i + 1}`,
    type: 'human',
    playerNumber: i + 1,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
}

/** Same position as build_position in the Python generator: 8x8, no moves. */
export function buildPosition(winner: number | undefined, seats: SeatRow[]): GameState {
  const initial = createInitialGameState(
    'final-ranking',
    'square8',
    rankingPlayers(seats.length),
    { type: 'classical', initialTime: 600, increment: 0 },
    false
  );
  const state: GameState = { ...initial, winner, gameStatus: 'completed' };
  let cell = 0;
  const next = () => {
    if (cell === 64) throw new Error('Too much for an 8x8 board');
    return { x: cell % 8, y: Math.floor(cell++ / 8) };
  };
  state.players = initial.players.map((player, i) => {
    const seat = player.playerNumber;
    const [territory, eliminated, markers = 0, stacks = 1, hand = 0] = seats[i];
    for (let n = 0; n < territory; n++)
      state.board.collapsedSpaces.set(positionToString(next()), seat);
    for (let n = 0; n < markers; n++) {
      const position = next();
      state.board.markers.set(positionToString(position), {
        player: seat,
        position,
        type: 'regular',
      });
    }
    for (let n = 0; n < stacks; n++) {
      const position = next();
      state.board.stacks.set(positionToString(position), {
        position,
        rings: [seat],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: seat,
      });
    }
    return {
      ...player,
      territorySpaces: territory,
      eliminatedRings: eliminated,
      ringsInHand: hand,
    };
  });
  return state;
}

export function gameMoves(game: RankedGame): Move[] {
  return game.moves.map(
    (m, i) =>
      ({
        to: { x: 0, y: 0 },
        ...m,
        id: String(i + 1),
        thinkTime: 0,
        timestamp: new Date(0),
      }) as unknown as Move
  );
}
