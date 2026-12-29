import {
  GameState,
  BoardType,
  TimeControl,
  Player,
  BOARD_CONFIGS,
  RulesOptions,
} from '../types/game';
import { generateGameSeed } from '../utils/rng';
import { computeRingEliminationVictoryThreshold, computeTerritoryVictoryMinimum } from './core';
import { edgesForRules } from './joinedEdges';
import { LPS_DEFAULT_REQUIRED_ROUNDS } from './lpsTracking';

/**
 * Creates a pristine initial GameState for a new game.
 *
 * @param gameId - Unique identifier for the game
 * @param boardType - The type of board to use (square8, square19, hexagonal)
 * @param players - Array of players participating in the game
 * @param timeControl - Time control settings
 * @param isRated - Whether the game is rated (default: true)
 * @param rngSeed - Optional RNG seed for deterministic games; auto-generated if not provided
 * @param rulesOptions - Optional per-game rules configuration (e.g., swap rule)
 * @returns A new immutable GameState object
 */
export function createInitialGameState(
  gameId: string,
  boardType: BoardType,
  players: Player[],
  timeControl: TimeControl,
  isRated: boolean = true,
  rngSeed?: number,
  rulesOptions?: RulesOptions
): GameState {
  const config = BOARD_CONFIGS[boardType];
  if (!config) {
    throw new Error(`Unknown boardType: ${String(boardType)}`);
  }

  const effectiveRingsPerPlayer = rulesOptions?.ringsPerPlayer ?? config.ringsPerPlayer;
  const effectiveLpsRoundsRequired = rulesOptions?.lpsRoundsRequired ?? LPS_DEFAULT_REQUIRED_ROUNDS;

  // Initialize players with starting values
  const initializedPlayers = players.map((p, index) => ({
    ...p,
    playerNumber: index + 1,
    timeRemaining: timeControl.initialTime * 1000, // Convert to milliseconds
    isReady: p.type === 'ai', // AI players are always ready
    ringsInHand: effectiveRingsPerPlayer,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));

  // Create empty board state
  const board = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {} as { [player: number]: number },
    size: config.size,
    type: boardType,
    ...edgesForRules(boardType, rulesOptions),
  };

  // Initialize eliminated rings count for each player
  initializedPlayers.forEach((p) => {
    board.eliminatedRings[p.playerNumber] = 0;
  });

  const nowMs = Date.now();
  const clonedTimeControl: TimeControl = { ...timeControl };
  const clonedRulesOptions: RulesOptions | undefined = rulesOptions
    ? { ...rulesOptions }
    : undefined;

  return {
    id: gameId,
    boardType,
    rngSeed: rngSeed ?? generateGameSeed(),
    board,
    players: initializedPlayers,
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    gameStatus: 'waiting',
    spectators: [],
    timeControl: clonedTimeControl,
    createdAt: new Date(nowMs),
    lastMoveAt: new Date(nowMs),
    isRated,
    // Optional per-game rules configuration (e.g., swap rule, future variants).
    // Callers may omit this to use host-level defaults.
    ...(clonedRulesOptions ? { rulesOptions: clonedRulesOptions } : {}),
    maxPlayers: players.length,
    totalRingsInPlay: effectiveRingsPerPlayer * players.length, // Total ring pool; decremented when rings collapse out of play
    totalRingsEliminated: 0,
    // Per RR-CANON-R061: victoryThreshold = round((2/3) × ownStartingRings + (1/3) × opponentsCombinedStartingRings)
    // Simplified: round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
    // Note: Using Math.round() to handle floating-point precision
    // In 2p, threshold = ringsPerPlayer (must eliminate all opponent rings)
    // In 3p/4p, threshold scales with combined opponent rings
    victoryThreshold: computeRingEliminationVictoryThreshold(
      effectiveRingsPerPlayer,
      players.length
    ),
    // Legacy threshold (kept for backward compatibility with older code)
    territoryVictoryThreshold: Math.floor(config.totalSpaces / 2) + 1,
    // New dynamic threshold per RR-CANON-R062-v2
    // Victory requires BOTH: territory >= minimum AND territory > opponents combined
    territoryVictoryMinimum: computeTerritoryVictoryMinimum(
      config.totalSpaces,
      players.length,
      rulesOptions
    ),
    lpsRoundsRequired: effectiveLpsRoundsRequired,
  };
}
