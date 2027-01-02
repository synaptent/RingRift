import { hasLevels, type RulesChoice } from '../../shared/engine/standardRules';
import type { BoardType } from '../../shared/types/game';
import type { LocalPlayerType } from '../contexts/SandboxContext';

export interface QuickStartPreset {
  id: string;
  practice?: 'best_of_2';
  config: {
    boardType: BoardType;
    numPlayers: number;
    playerTypes: LocalPlayerType[];
    /** Computer level for every seat. Without it, the player's current levels are kept. */
    aiDifficulty?: number;
    /** Rules for this game. Without them, the rules chosen in the setup are kept. */
    rules?: RulesChoice;
  };
}

const BOARDS: ReadonlyArray<[prefix: string, board: BoardType]> = [
  ['sq8', 'square8'],
  ['hex8', 'hex8'],
  ['sq10', 'square10'],
  ['sq19', 'square19'],
  ['hex24', 'hexagonal'],
];

const SEATS: ReadonlyArray<[suffix: string, numPlayers: number, playerTypes: LocalPlayerType[]]> = [
  ['1h-1ai', 2, ['human', 'ai', 'human', 'human']],
  ['2h', 2, ['human', 'human', 'human', 'human']],
  ['2ai', 2, ['ai', 'ai', 'human', 'human']],
  ['2h-1ai', 3, ['human', 'human', 'ai', 'human']],
  ['1h-2ai', 3, ['human', 'ai', 'ai', 'human']],
  ['1h-3ai', 4, ['human', 'ai', 'ai', 'ai']],
];

/** The person starts, and the practice opponent has every other seat. A saved position returns to these. */
export const guidedSeats = (count: number): LocalPlayerType[] =>
  Array.from({ length: count }, (_, i) => (i ? 'ai' : 'human'));

export const guided = (id: string, boardType: BoardType, numPlayers = 2): QuickStartPreset => ({
  practice: 'best_of_2',
  id,
  config: {
    boardType,
    numPlayers,
    playerTypes: [...guidedSeats(numPlayers), ...Array(4 - numPlayers).fill('human')],
    // Not this game's opponent: the level the setup offers for the next one.
    aiDifficulty: 2,
    ...(hasLevels(boardType) && { rules: { level: 'simple' } }),
  },
});

/** The rules of the guided game offered for the board in the setup: simple, unless others were chosen. */
export const guidedRules = (lesson: QuickStartPreset, chosen?: RulesChoice): RulesChoice => ({
  ...lesson.config.rules,
  ...chosen,
});

/**
 * Games that a link can start, as in `/sandbox?preset=hex8-1h-1ai`. The ids are
 * in shared links, so keep them working.
 */
export const QUICK_START_PRESETS: QuickStartPreset[] = [
  guided('learn-basics', 'square8'),
  guided('learn-basics-hex8', 'hex8'),
  ...BOARDS.flatMap(([prefix, boardType]) =>
    SEATS.map(([suffix, numPlayers, playerTypes]) => ({
      id: `${prefix}-${suffix}`,
      config: { boardType, numPlayers, playerTypes },
    }))
  ),
];
