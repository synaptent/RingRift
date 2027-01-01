import {
  PlayerChoice,
  PlayerChoiceResponse,
  LineOrderChoice,
  LineRewardChoice,
  RingEliminationChoice,
  RegionOrderChoice,
  CaptureDirectionChoice,
} from '../../../shared/types/game';
import { PlayerInteractionHandler } from '../PlayerInteractionManager';
import { globalAIEngine } from './AIEngine';
import {
  createLinkedCancellationSource,
  type CancellationToken,
} from '../../../shared/utils/cancellation';
import { logger } from '../../utils/logger';
import { getMetricsService, type AIChoiceOutcome } from '../../services/MetricsService';

/** Type guard to extract aiErrorType from AI service errors */
function getAIErrorType(error: unknown): string | undefined {
  if (error && typeof error === 'object' && 'aiErrorType' in error) {
    return (error as { aiErrorType: string }).aiErrorType;
  }
  return undefined;
}

/**
 * Match a service-returned choice option against the canonical choice.options array,
 * tolerating freshly JSON-deserialized clones returned over HTTP from the Python AI service.
 */
function findMatchingOption<T>(options: readonly T[], selected: unknown): T | undefined {
  if (selected === undefined || selected === null) {
    return undefined;
  }
  const exact = options.find((opt) => opt === selected);
  if (exact !== undefined) {
    return exact;
  }
  if (typeof selected !== 'object') {
    return undefined;
  }
  const selectedMoveId = (selected as { moveId?: unknown }).moveId;
  if (typeof selectedMoveId === 'string' && selectedMoveId.length > 0) {
    const byMoveId = options.find(
      (opt) =>
        opt && typeof opt === 'object' && (opt as { moveId?: unknown }).moveId === selectedMoveId
    );
    if (byMoveId !== undefined) {
      return byMoveId;
    }
  }
  let serializedSelected: string;
  try {
    serializedSelected = JSON.stringify(selected);
  } catch {
    return undefined;
  }
  return options.find((opt) => {
    try {
      return JSON.stringify(opt) === serializedSelected;
    } catch {
      return false;
    }
  });
}

/**
 * AIInteractionHandler
 *
 * Implements PlayerInteractionHandler for AI-controlled players using
 * simple, deterministic heuristics based solely on the information
 * contained in the PlayerChoice payload. This keeps the implementation
 * independent of transport and full GameState while still providing
 * reasonable, rules-respecting defaults for AI decisions.
 *
 * The heuristics here are deliberately lightweight and can be gradually
 * replaced or augmented by Python AI service endpoints in the future.
 */
export class AIInteractionHandler implements PlayerInteractionHandler {
  private readonly sessionToken: CancellationToken | null;

  constructor(sessionToken?: CancellationToken) {
    this.sessionToken = sessionToken ?? null;
  }
  async requestChoice(choice: PlayerChoice): Promise<PlayerChoiceResponse<unknown>> {
    const selectedOption = await this.selectOption(choice);

    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      selectedOption,
    };
  }

  /**
   * Core selection logic for all PlayerChoice variants.
   *
   * Each type names its request to the Python AI service and the local
   * heuristic that decides when the service is unavailable or not used.
   *
   * Returns the selected option from the choice's options array, typed
   * according to the specific choice variant.
   */
  private async selectOption(choice: PlayerChoice): Promise<PlayerChoice['options'][number]> {
    switch (choice.type) {
      case 'line_order':
        return this.askServiceOrChoose(
          choice,
          (...args) => globalAIEngine.getLineOrderChoice(...args),
          () => this.selectLineOrderOption(choice)
        );
      case 'line_reward_option':
        return this.askServiceOrChoose(
          choice,
          (...args) => globalAIEngine.getLineRewardChoice(...args),
          () => this.selectLineRewardOption(choice)
        );
      case 'ring_elimination':
        return this.askServiceOrChoose(
          choice,
          (...args) => globalAIEngine.getRingEliminationChoice(...args),
          () => this.selectRingEliminationOption(choice)
        );
      case 'region_order':
        return this.askServiceOrChoose(
          choice,
          (...args) => globalAIEngine.getRegionOrderChoice(...args),
          () => this.selectRegionOrderOption(choice)
        );
      case 'capture_direction':
        return this.askServiceOrChoose(
          choice,
          (...args) => globalAIEngine.getCaptureDirectionChoice(...args),
          () => this.selectCaptureDirectionOption(choice)
        );
      default: {
        // TypeScript exhaustiveness check: if this line is reached,
        // a new choice type was added without updating this switch.
        // The never type assertion ensures compile-time errors for
        // unhandled cases.
        const exhaustiveCheck: never = choice;
        logger.error('AIInteractionHandler received unknown choice type', {
          choiceId: (exhaustiveCheck as PlayerChoice).id,
          choiceType: (exhaustiveCheck as PlayerChoice).type,
          playerNumber: (exhaustiveCheck as PlayerChoice).playerNumber,
        });
        throw new Error(`Unhandled PlayerChoice type: ${(exhaustiveCheck as PlayerChoice).type}`);
      }
    }
  }

  /**
   * Ask the AI service for an option when this player uses it. If there is no
   * usable answer, or the player decides locally, apply the local heuristic.
   */
  private async askServiceOrChoose<C extends PlayerChoice>(
    choice: C,
    askEngine: (
      playerNumber: number,
      gameState: null,
      options: C['options'],
      requestOptions: { token: CancellationToken } | undefined,
      gameId: string
    ) => Promise<C['options'][number]>,
    chooseLocally: () => C['options'][number]
  ): Promise<C['options'][number]> {
    const startedAt = Date.now();
    let outcome: AIChoiceOutcome = 'success';

    if (!choice.options.length) {
      logger.error(`AIInteractionHandler received ${choice.type} choice with no options`, {
        choiceId: choice.id,
        choiceType: choice.type,
        playerNumber: choice.playerNumber,
      });
      this.recordChoiceMetrics(choice.type, 'error', startedAt);
      throw new Error(`PlayerChoice[${choice.type}] must have at least one option`);
    }

    // First, attempt to delegate to the Python AI service via the
    // global AI engine when an AI configuration exists for this
    // player and the AI is running in `service` mode. Any errors
    // (including missing config or service failures) are swallowed
    // and we fall back to the local heuristic below.
    const config = globalAIEngine.getAIConfig(choice.playerNumber, choice.gameId);
    const mode = config?.mode ?? 'service';

    if (mode === 'service') {
      try {
        const tokenSource =
          this.sessionToken != null ? createLinkedCancellationSource(this.sessionToken) : null;

        if (tokenSource) {
          tokenSource.syncFromParent();
        }

        const selected = await askEngine(
          choice.playerNumber,
          null,
          choice.options,
          tokenSource ? { token: tokenSource.token } : undefined,
          choice.gameId
        );

        // Defensive: ensure the returned option matches one of the original
        // options (including freshly deserialized HTTP JSON clones).
        const matched = findMatchingOption<C['options'][number]>(choice.options, selected);
        if (matched !== undefined) {
          this.recordChoiceMetrics(choice.type, outcome, startedAt);
          return matched;
        }

        logger.warn(
          `AI service returned invalid option for ${choice.type}; falling back to local heuristic`,
          {
            gameId: choice.gameId,
            playerNumber: choice.playerNumber,
            choiceId: choice.id,
            choiceType: choice.type,
            optionsCount: choice.options.length,
            invalidOption: selected,
          }
        );
        outcome = 'fallback';
      } catch (error) {
        if (this.sessionToken?.isCanceled) {
          throw error;
        }
        // Service is unavailable or misconfigured for this player. Log a
        // structured warning and fall back to the local heuristic; this is
        // treated as a degraded AI mode for non-move decisions.
        const aiErrorType = getAIErrorType(error);
        outcome = aiErrorType === 'timeout' ? 'timeout' : 'fallback';
        logger.warn(`AI service unavailable for ${choice.type}; falling back to local heuristic`, {
          gameId: choice.gameId,
          playerNumber: choice.playerNumber,
          choiceId: choice.id,
          choiceType: choice.type,
          error: error instanceof Error ? error.message : String(error),
          aiErrorType,
        });
      }
    }

    const selected = chooseLocally();
    this.recordChoiceMetrics(choice.type, outcome, startedAt);
    return selected;
  }

  /**
   * Line order heuristic: prefer the line with the greatest number of
   * markers (longest line). A line_order choice with no options is a
   * protocol violation and is treated as a hard error.
   */
  private selectLineOrderOption(choice: LineOrderChoice): LineOrderChoice['options'][number] {
    let best = choice.options[0];

    for (const opt of choice.options) {
      if (opt.markerPositions.length > best.markerPositions.length) {
        best = opt;
      }
    }

    return best;
  }

  /**
   * Line reward heuristic:
   * - For now, prefer preserving rings by defaulting to Option 2
   *   (minimum collapse, no elimination) when available.
   * - If only one option is present, take it.
   */
  private selectLineRewardOption(choice: LineRewardChoice): LineRewardChoice['options'][number] {
    const hasOption2 = choice.options.includes('option_2_min_collapse_no_elimination');
    if (hasOption2) {
      return 'option_2_min_collapse_no_elimination';
    }

    return choice.options[0];
  }

  /**
   * Ring elimination heuristic:
   * - Prefer eliminating from the stack with the smallest capHeight to
   *   minimise immediate material loss.
   * - If tied, break ties by choosing the stack with the smallest
   *   totalHeight.
   */
  private selectRingEliminationOption(
    choice: RingEliminationChoice
  ): RingEliminationChoice['options'][number] {
    let best = choice.options[0];

    for (const opt of choice.options) {
      if (opt.capHeight < best.capHeight) {
        best = opt;
      } else if (opt.capHeight === best.capHeight && opt.totalHeight < best.totalHeight) {
        best = opt;
      }
    }

    return best;
  }

  /**
   * Region order heuristic:
   * - Prefer processing the largest disconnected region first, on the
   *   assumption that larger regions represent more impactful swings in
   *   territory and ring elimination.
   * - When a canonical skip option is present (regionId === 'skip' or
   *   size <= 0) and no concrete regions remain, fall back to that
   *   skip option so the AI can explicitly decline further processing.
   */
  private selectRegionOrderOption(choice: RegionOrderChoice): RegionOrderChoice['options'][number] {
    // Partition options into concrete regions vs skip/meta options. In both
    // backend and sandbox flows, skip_territory_processing is represented as
    // a RegionOrderChoice option with regionId === 'skip' and size <= 0.
    const regionOptions = choice.options.filter((opt) => opt.regionId !== 'skip' && opt.size > 0);
    const skipOptions = choice.options.filter((opt) => opt.regionId === 'skip' || opt.size <= 0);

    // If for some reason only skip-like options are present (no concrete
    // regions), prefer skipping further processing rather than throwing.
    if (regionOptions.length === 0 && skipOptions.length > 0) {
      return skipOptions[0];
    }

    const candidates = regionOptions.length > 0 ? regionOptions : choice.options;

    let best = candidates[0];

    for (const opt of candidates) {
      if (opt.size > best.size) {
        best = opt;
      }
    }

    return best;
  }

  /**
   * Capture direction heuristic:
   * - Prefer the capture option that removes the largest captured
   *   capHeight (maximising immediate material gain).
   * - If tied, prefer the landing position that is closest to the
   *   centre of the board (using a simple Manhattan distance in
   *   coordinate space) as a proxy for central control.
   */
  private selectCaptureDirectionOption(
    choice: CaptureDirectionChoice
  ): CaptureDirectionChoice['options'][number] {
    // If only one option, no need to compute distances.
    if (choice.options.length === 1) {
      return choice.options[0];
    }

    const centre = this.estimateBoardCentre(choice.options[0].landingPosition);

    let best = choice.options[0];

    for (const opt of choice.options) {
      if (opt.capturedCapHeight > best.capturedCapHeight) {
        best = opt;
        continue;
      }

      if (opt.capturedCapHeight === best.capturedCapHeight) {
        const bestDist = this.manhattanDistance(best.landingPosition, centre);
        const optDist = this.manhattanDistance(opt.landingPosition, centre);
        if (optDist < bestDist) {
          best = opt;
        }
      }
    }

    return best;
  }

  /**
   * Roughly estimate the board centre based on any position; this avoids
   * needing full BoardState/BoardConfig while still giving us a stable
   * reference point for distance-based heuristics.
   */
  private estimateBoardCentre(reference: { x: number; y: number; z?: number }): {
    x: number;
    y: number;
    z?: number;
  } {
    // For now, assume coordinates are roughly centred around (0, 0) or
    // positive ranges starting at 0. We use a symmetric centre guess
    // based on the reference position as a no-op baseline; this is
    // mostly to provide a consistent Manhattan metric between options.
    const centre: { x: number; y: number; z?: number } = {
      x: reference.x,
      y: reference.y,
    };

    if (reference.z !== undefined) {
      centre.z = reference.z;
    }

    return centre;
  }

  private manhattanDistance(
    a: { x: number; y: number; z?: number },
    b: { x: number; y: number; z?: number }
  ): number {
    const dzA = a.z ?? 0;
    const dzB = b.z ?? 0;
    return Math.abs(a.x - b.x) + Math.abs(a.y - b.y) + Math.abs(dzA - dzB);
  }

  private recordChoiceMetrics(
    choiceType: PlayerChoice['type'],
    outcome: AIChoiceOutcome,
    startedAtMs: number
  ): void {
    const durationMs = Math.max(0, Date.now() - startedAtMs);
    const metrics = getMetricsService();

    // Optional chaining so legacy/mocked metrics services do not break tests.
    metrics?.recordAIChoiceRequest?.(choiceType, outcome);
    metrics?.recordAIChoiceLatencyMs?.(choiceType, durationMs, outcome);
  }
}
