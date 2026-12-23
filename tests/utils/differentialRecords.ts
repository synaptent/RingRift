import type { Move } from '../../src/shared/types/game';
import * as fs from 'fs';
import * as path from 'path';
import { moveToMoveRecord, type GameRecord } from '../../src/shared/types/gameRecord';

interface FixtureGame {
  board: string;
  players: number;
  seed: number;
  moves: Array<Record<string, unknown>>;
  states: Array<[number, string, string, number | null, string]>;
}

const original: FixtureGame[] = JSON.parse(
  fs.readFileSync(path.join(__dirname, '../fixtures/py-differential/games.json'), 'utf8')
);

// The original four-player hexagonal game spends two rings at action
// 825 where only one and three can move. Retain it for rejection and
// historical compatibility tests. Keep the legal same-seed control separate.
export const deadPlacementGame = original.find(
  (g) => g.board === 'hexagonal' && g.players === 4 && g.seed === 4000
)!;
const [replayedSeed]: FixtureGame[] = JSON.parse(
  fs.readFileSync(
    path.join(__dirname, '../fixtures/py-differential/hexagonal-4p-4000-r081.json'),
    'utf8'
  )
);
export const games = original.map((g) => (g === deadPlacementGame ? replayedSeed : g));

// Self-play soak game (seed 108053472). Move 123 lands on a marker and takes
// player 1 to the ring threshold with a capture still open from the landing.
// R170 judges victory after the whole turn, at move 126.
export const [optionalCaptureGame]: FixtureGame[] = JSON.parse(
  fs.readFileSync(
    path.join(__dirname, '../fixtures/py-differential/square8-2p-108053472-r170.json'),
    'utf8'
  )
);

// The Python fixture pins each last position and winner. It omits the reason.
// Pin the independently checked TS reasons for these specific seeds so a future
// change cannot silently relabel a victory by reading the engine under test.
const reasons: Record<string, GameRecord['outcome']> = {
  'square8-2000': 'last_player_standing',
  'square8-3000': 'ring_elimination',
  'square8-4000': 'territory_control',
  'hex8-2000': 'ring_elimination',
  'hex8-3000': 'last_player_standing',
  'hex8-4000': 'territory_control',
  'hexagonal-2000': 'ring_elimination',
  'hexagonal-3000': 'last_player_standing',
  'hexagonal-4000': 'last_player_standing',
  'square19-2000': 'territory_control',
  'square19-3000': 'ring_elimination',
  'square19-4000': 'last_player_standing',
};

export function toRecord(game: FixtureGame): GameRecord {
  const key = `${game.board}-${game.seed}`;
  const outcome = reasons[key];
  const winner = game.states[game.states.length - 1][3];
  if (!outcome || winner === null) throw new Error(`Unpinned differential record ${key}`);
  return {
    id: `py-${key}${game === replayedSeed ? '-r081' : ''}`,
    rngSeed: game.seed,
    boardType: game.board as GameRecord['boardType'],
    numPlayers: game.players,
    isRated: false,
    players: [],
    outcome,
    winner,
    finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
    startedAt: new Date(0),
    endedAt: new Date(0),
    totalMoves: game.moves.length,
    totalDurationMs: 0,
    moves: game.moves.map((m, i) =>
      moveToMoveRecord({
        ...m,
        id: String(i + 1),
        thinkTime: 0,
        timestamp: new Date(0),
      } as Move)
    ),
    metadata: {
      recordVersion: 'test',
      createdAt: new Date(0),
      source: 'self_play',
      tags: [],
    },
  };
}
