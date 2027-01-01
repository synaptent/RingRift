import { isDeepStrictEqual } from 'node:util';
import type { Game, Prisma } from '@prisma/client';
import { departureRulesForNewGame } from '../../shared/engine/departures';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import type { BoardType, RulesOptions } from '../../shared/types/game';
import { CreateGameSchema, unavailableAIType } from '../../shared/validation/schemas';
import { config } from '../config';
import { readGameSnapshot } from './replayMetadata';

/** The later settings that a new online game gets. */
function standardLaterRules(boardType: BoardType, numPlayers: number): RulesOptions {
  const { landTarget, claimStacks, realMoves, leaveRing, leftRings } = rulesForNewGame(
    boardType,
    numPlayers
  );
  return {
    ...(landTarget && { landTarget }),
    ...(claimStacks && { claimStacks }),
    ...(realMoves && { realMoves }),
    ...(leaveRing && { leaveRing }),
    ...(leftRings && { leftRings }),
  };
}

export const seatSelection = {
  player1Id: true,
  player2Id: true,
  player3Id: true,
  player4Id: true,
} as const;

type Seats = Pick<Game, keyof typeof seatSelection>;

// Votes refer to the original seats, including gaps, even after a colour swap.
export function occupants(game: Seats) {
  return [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
}

// A completed snapshot also contains the old board, runtime protocols,
// calibration and fallback consent. Only validated creation settings belong here.
export function rematchSetup(
  original: Seats & Pick<Game, 'gameState' | 'boardType' | 'maxPlayers' | 'isRated'>
) {
  const saved = readGameSnapshot(original.gameState);
  const ai = CreateGameSchema.shape.aiOpponents.parse(saved.aiOpponents);
  // Account removal can empty a seat even after the offer. Only saved
  // computer reservations can account for gaps in a complete lineup.
  const humans = occupants(original).filter((id): id is string => !!id);
  if (
    humans.length < 2 ||
    new Set(humans).size !== humans.length ||
    humans.length + (ai?.count ?? 0) !== original.maxPlayers
  ) {
    return null;
  }
  if (
    ai?.count &&
    (original.isRated ||
      ai.count > original.maxPlayers - 1 ||
      ai.difficulty.length < ai.count ||
      unavailableAIType(ai))
  ) {
    throw new Error('Invalid saved AI configuration for rematch');
  }

  // The points rules come with their own number of rings. Without them it was an experiment.
  const {
    swapRuleEnabled,
    ringsPerPlayer,
    lpsRoundsRequired,
    scoring,
    pointsTarget,
    territoryClaim,
    landSpaces,
    ...laterRules
  } = CreateGameSchema.shape.rulesOptions.parse(saved.rulesOptions) ?? {};
  // A game from before these settings has none of them and stays as it was. Any other set than the
  // standard one is for practice only: dropping it would change the game, copying it would put
  // trial rules online.
  if (
    Object.keys(laterRules).length > 0 &&
    !isDeepStrictEqual(laterRules, standardLaterRules(original.boardType, original.maxPlayers))
  ) {
    throw new Error('Practice rules are not available in online rematches');
  }
  if (
    config.isProduction &&
    ((ringsPerPlayer !== undefined && !scoring) || lpsRoundsRequired !== undefined)
  ) {
    throw new Error('Experimental rules options are not permitted in production');
  }
  const rulesOptions = {
    ...(original.maxPlayers === 2 && swapRuleEnabled !== undefined && { swapRuleEnabled }),
    ...(ringsPerPlayer !== undefined && { ringsPerPlayer }),
    ...(lpsRoundsRequired !== undefined && { lpsRoundsRequired }),
    ...(scoring && { scoring }),
    ...(pointsTarget !== undefined && { pointsTarget }),
    ...(territoryClaim && { territoryClaim }),
    ...laterRules,
    ...(laterRules.landTarget && landSpaces !== undefined && { landSpaces }),
    ...departureRulesForNewGame(original.maxPlayers),
  };
  return {
    // Swap the first two people for fairness. GameSession appends computers
    // immediately after the last human in the new room.
    player1Id: humans[1],
    player2Id: humans[0],
    player3Id: humans[2] ?? null,
    player4Id: humans[3] ?? null,
    gameState: {
      // As in createGameRoute, the schema allows optional persona slots.
      // Persisted JSON cannot contain undefined array entries.
      ...(ai?.count && { aiOpponents: ai as Prisma.InputJsonValue }),
      ...(Object.keys(rulesOptions).length > 0 && { rulesOptions }),
    },
  };
}
