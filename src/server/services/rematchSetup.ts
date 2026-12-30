import { isDeepStrictEqual } from 'node:util';
import type { Prisma } from '@prisma/client';
import { departureRulesForNewGame } from '../../shared/engine/departures';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import type { BoardType, RulesOptions } from '../../shared/types/game';
import { CreateGameSchema, unavailableAIType } from '../../shared/validation/schemas';
import { config } from '../config';
import { readGameSnapshot } from './replayMetadata';

/** The later settings that a new online game gets: only three and four players have them. */
function standardLaterRules(boardType: BoardType, numPlayers: number): RulesOptions {
  const { landTarget, claimStacks, realMoves } = rulesForNewGame(boardType, numPlayers);
  return {
    ...(landTarget && { landTarget }),
    ...(claimStacks && { claimStacks }),
    ...(realMoves && { realMoves }),
  };
}

// A completed snapshot also contains the old board, runtime protocols,
// calibration and fallback consent. Only validated creation settings belong here.
export function rematchSetup(original: {
  gameState: unknown;
  boardType: BoardType;
  maxPlayers: number;
  isRated: boolean;
}) {
  const saved = readGameSnapshot(original.gameState);
  const ai = CreateGameSchema.shape.aiOpponents.parse(saved.aiOpponents);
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
    // As in createGameRoute, the schema allows optional persona slots.
    // Persisted JSON cannot contain undefined array entries.
    ...(ai?.count && { aiOpponents: ai as Prisma.InputJsonValue }),
    ...(Object.keys(rulesOptions).length > 0 && { rulesOptions }),
  };
}
