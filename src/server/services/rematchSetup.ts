import type { Prisma } from '@prisma/client';
import { departureRulesForNewGame } from '../../shared/engine/departures';
import { CreateGameSchema, unavailableAIType } from '../../shared/validation/schemas';
import { config } from '../config';
import { readGameSnapshot } from './replayMetadata';

// A completed snapshot also contains the old board, runtime protocols,
// calibration and fallback consent. Only validated creation settings belong here.
export function rematchSetup(original: {
  gameState: unknown;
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
    ...practiceOptions
  } = CreateGameSchema.shape.rulesOptions.parse(saved.rulesOptions) ?? {};
  // The other recognized settings are practice-only. Dropping joined edges
  // would change the board, and copying trial rules would enable them online.
  if (Object.keys(practiceOptions).length) {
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
    ...departureRulesForNewGame(original.maxPlayers),
  };
  return {
    // As in createGameRoute, the schema allows optional persona slots.
    // Persisted JSON cannot contain undefined array entries.
    ...(ai?.count && { aiOpponents: ai as Prisma.InputJsonValue }),
    ...(Object.keys(rulesOptions).length > 0 && { rulesOptions }),
  };
}
