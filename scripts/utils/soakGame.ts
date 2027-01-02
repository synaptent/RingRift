/**
 * One game of the orchestrator soak (`scripts/run-orchestrator-soak.ts`).
 *
 * Plays random legal moves on the backend GameEngine and checks the basic
 * invariants on every turn. A game ends at its first violation, at its regular
 * end or after the largest allowed number of turns.
 */

import { GameEngine } from '../../src/server/game/GameEngine';
import { getMetricsService } from '../../src/server/services/MetricsService';
import { computeProgressSnapshot, isANMState } from '../../src/shared/engine';
import {
  deserializeGameState,
  type SerializedGameState,
} from '../../src/shared/engine/contracts/serialization';
import { validateMove as orchestratorValidateMove } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type {
  BoardType,
  GameState,
  Move,
  Player,
  ProgressSnapshot,
  TimeControl,
} from '../../src/shared/types/game';
import { BOARD_CONFIGS, positionToString } from '../../src/shared/types/game';
import { SeededRNG } from '../../src/shared/utils/rng';

/** The soak plays on the backend GameEngine only. */
export type HostMode = 'backend';
const HOST_MODE: HostMode = 'backend';

export interface InvariantViolation {
  id: string;
  message: string;
  boardType: BoardType;
  hostMode: HostMode;
  gameId: string;
  gameIndex: number;
  turnIndex: number;
  seed: number;
  gameStatus: string;
  currentPlayer: number;
  currentPhase: string;
  markers: number;
  collapsed: number;
  sInvariant: number;
  eliminatedRings: number;
  totalRingsEliminated: number;
  movesTail: Move[];
  /** Vector ID if this violation occurred in a vector-seeded game */
  vectorId?: string;
  /** Vector family/category if applicable */
  vectorFamily?: string;
  /** Game state snapshot at time of violation (JSON-serializable) */
  stateSnapshot?: Record<string, unknown>;
  /** S-invariant value before this turn */
  sBeforeTurn?: number;
}

export interface GameRunResult {
  boardType: BoardType;
  hostMode: HostMode;
  gameIndex: number;
  seed: number;
  turns: number;
  completed: boolean;
  hitMaxTurns: boolean;
  invariantViolations: InvariantViolation[];
  /** Vector ID if this game was seeded from a contract vector */
  vectorId?: string;
  /** Vector family/category if this game was seeded from a contract vector */
  vectorFamily?: string;
  /** Victory type if game completed */
  victoryType?: 'elimination' | 'territory' | 'timeout' | 'unknown';
}

/** What identifies a game in results and violations. */
export interface SoakGame {
  gameId: string;
  boardType: BoardType;
  gameIndex: number;
  seed: number;
  /** Set when the game starts from the position of a contract vector. */
  vector?: { id: string; family: string };
}

export interface PlayOptions {
  maxTurns: number;
  /** Called at the start of every turn, for progress output. */
  onTurn: () => void;
  /** Receives phase changes and the end of the game. */
  log: (message: string) => void;
}

/** The calls of GameEngine that a soak game needs. */
export type SoakHost = Pick<GameEngine, 'getGameState' | 'getValidMoves' | 'makeMove'>;

/** Parts of GameEngine without a public way in. */
interface EngineInternals {
  gameState: GameState;
  clockManager?: { stopAllTimers?: () => void };
}

function internalsOf(engine: GameEngine): EngineInternals {
  return engine as unknown as EngineInternals;
}

const DEFAULT_TIME_CONTROL: TimeControl = {
  initialTime: 600,
  increment: 0,
  type: 'blitz',
};

function createDefaultPlayers(boardType: BoardType): Player[] {
  return [1, 2].map((playerNumber) => ({
    id: `p${playerNumber}`,
    username: `Player${playerNumber}`,
    type: 'human',
    playerNumber,
    isReady: true,
    timeRemaining: DEFAULT_TIME_CONTROL.initialTime * 1000,
    ringsInHand: BOARD_CONFIGS[boardType].ringsPerPlayer,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
}

function createEngine(gameId: string, boardType: BoardType, seed: number): GameEngine {
  const engine = new GameEngine(
    gameId,
    boardType,
    createDefaultPlayers(boardType),
    DEFAULT_TIME_CONTROL,
    false,
    undefined,
    seed
  );

  // Ensure orchestrator adapter is enabled regardless of config flags.
  engine.enableOrchestratorAdapter();

  const state = internalsOf(engine).gameState;
  state.players.forEach((player) => {
    player.isReady = true;
  });
  state.rngSeed = seed;

  return engine;
}

/** A started game from the empty board. */
export function createBackendHost(gameId: string, boardType: BoardType, seed: number): GameEngine {
  const engine = createEngine(gameId, boardType, seed);
  if (!engine.startGame()) {
    throw new Error(`Failed to start GameEngine for gameId=${gameId}`);
  }
  return engine;
}

/**
 * A game that goes on from the position of a contract vector. The soak seats two
 * players, so a vector for more players goes on without the others.
 */
export function createBackendHostFromVectorState(
  gameId: string,
  vectorState: SerializedGameState,
  seed: number
): GameEngine {
  const engine = createEngine(gameId, vectorState.board.type as BoardType, seed);
  const state = internalsOf(engine).gameState;
  const start = deserializeGameState(vectorState);

  Object.assign(state, {
    board: start.board,
    currentPlayer: start.currentPlayer,
    currentPhase: start.currentPhase,
    chainCapturePosition: start.chainCapturePosition,
    gameStatus: start.gameStatus,
    totalRingsEliminated: start.totalRingsEliminated,
    victoryThreshold: start.victoryThreshold,
    territoryVictoryThreshold: start.territoryVictoryThreshold,
  });
  for (const player of state.players) {
    const from = start.players.find((p) => p.playerNumber === player.playerNumber);
    if (from) {
      player.ringsInHand = from.ringsInHand;
      player.eliminatedRings = from.eliminatedRings;
      player.territorySpaces = from.territorySpaces;
    }
  }

  return engine;
}

export function disposeBackendHost(engine: GameEngine): void {
  // Soak games often stop at maxTurns, not terminal victory. The backend
  // engine starts player clock timers; clear them so CLI runs can exit.
  internalsOf(engine).clockManager?.stopAllTimers?.();
}

/** A game state with its progress numbers, taken at the same moment. */
interface SeenState {
  state: GameState;
  snapshot: ProgressSnapshot;
  totalRingsEliminated: number;
}

function see(state: GameState): SeenState {
  return {
    state,
    snapshot: computeProgressSnapshot(state),
    totalRingsEliminated: state.totalRingsEliminated ?? 0,
  };
}

interface TurnContext {
  game: SoakGame;
  turnIndex: number;
  lastMoves: Move[];
  /** The turn before this one; undefined on the first turn. */
  before: SeenState | undefined;
}

function makeViolation(
  id: string,
  message: string,
  { state, snapshot, totalRingsEliminated }: SeenState,
  { game, turnIndex, lastMoves, before }: TurnContext
): InvariantViolation {
  const violation: InvariantViolation = {
    id,
    message,
    boardType: game.boardType,
    hostMode: HOST_MODE,
    gameId: game.gameId,
    gameIndex: game.gameIndex,
    turnIndex,
    seed: game.seed,
    gameStatus: state.gameStatus,
    currentPlayer: state.currentPlayer,
    currentPhase: state.currentPhase,
    markers: snapshot.markers,
    collapsed: snapshot.collapsed,
    sInvariant: snapshot.S,
    eliminatedRings: snapshot.eliminated,
    totalRingsEliminated,
    movesTail: lastMoves.slice(-10),
    stateSnapshot: {
      stackCount: state.board.stacks.size,
      markerCount: state.board.markers.size,
      collapsedCount: state.board.collapsedSpaces.size,
      players: state.players.map((p) => ({
        playerNumber: p.playerNumber,
        ringsInHand: p.ringsInHand,
        eliminatedRings: p.eliminatedRings,
        territorySpaces: p.territorySpaces,
      })),
    },
    ...(game.vector && { vectorId: game.vector.id, vectorFamily: game.vector.family }),
    ...(before && { sBeforeTurn: before.snapshot.S }),
  };

  // Best-effort emission of orchestrator invariant metrics so that soak
  // runs contribute to the same per-invariant counters used by runtime
  // hosts. Metrics failures must never break the harness.
  try {
    getMetricsService().recordOrchestratorInvariantViolation(violation.id);
  } catch {
    // Ignore metrics errors in soak runs.
  }

  return violation;
}

/** S and the number of eliminated rings never go down. */
function checkProgress(seen: SeenState, context: TurnContext): InvariantViolation | undefined {
  const { before } = context;
  if (!before) return undefined;

  if (seen.snapshot.S < before.snapshot.S) {
    return makeViolation(
      'S_INVARIANT_DECREASED',
      `S-invariant decreased from ${before.snapshot.S} to ${seen.snapshot.S}`,
      seen,
      context
    );
  }
  if (seen.totalRingsEliminated < before.totalRingsEliminated) {
    return makeViolation(
      'TOTAL_RINGS_ELIMINATED_DECREASED',
      `totalRingsEliminated decreased from ${before.totalRingsEliminated} to ${seen.totalRingsEliminated}`,
      seen,
      context
    );
  }
  return undefined;
}

/** The first broken stack and the first negative ring count, if there are any. */
function checkStructuralInvariants(seen: SeenState, context: TurnContext): InvariantViolation[] {
  const violations: InvariantViolation[] = [];
  const { board } = seen.state;

  for (const stack of board.stacks.values()) {
    const at = positionToString(stack.position);
    let broken: [id: string, message: string] | undefined;
    if (stack.stackHeight < 0) {
      broken = ['NEGATIVE_STACK_HEIGHT', `Stack height < 0 at ${at}`];
    } else if (stack.rings.length !== stack.stackHeight) {
      broken = [
        'STACK_HEIGHT_MISMATCH',
        `stackHeight (${stack.stackHeight}) !== rings.length (${stack.rings.length}) at ${at}`,
      ];
    } else if (stack.capHeight < 0 || stack.capHeight > stack.stackHeight) {
      broken = ['INVALID_CAP_HEIGHT', `capHeight (${stack.capHeight}) out of range at ${at}`];
    }
    if (broken) {
      violations.push(makeViolation(...broken, seen, context));
      break;
    }
  }

  for (const [playerKey, count] of Object.entries(board.eliminatedRings ?? {})) {
    if (count < 0) {
      violations.push(
        makeViolation(
          'NEGATIVE_ELIMINATED_RINGS',
          `Negative eliminatedRings for player ${playerKey}: ${count}`,
          seen,
          context
        )
      );
      break;
    }
  }

  return violations;
}

/** Everything that must hold for the position at the start of a turn. */
function checkPosition(seen: SeenState, context: TurnContext): InvariantViolation[] {
  const progress = checkProgress(seen, context);
  if (progress) return [progress];

  const structure = checkStructuralInvariants(seen, context);
  if (structure.length > 0) return structure;

  const { gameStatus } = seen.state;
  if (gameStatus !== 'active' && gameStatus !== 'completed') {
    return [
      makeViolation(
        'UNEXPECTED_GAME_STATUS',
        `Encountered non-active, non-completed gameStatus=${gameStatus}`,
        seen,
        context
      ),
    ];
  }
  return [];
}

/** An active game offers a move, and the orchestrator accepts every offered move. */
function checkMoves(
  moves: Move[],
  seen: SeenState,
  context: TurnContext
): InvariantViolation | undefined {
  // Uses the shared-engine ANM predicate so that global placements and forced
  // elimination count as legal actions even when the current phase offers none.
  const active = seen.state.gameStatus === 'active';
  if (active && isANMState(seen.state)) {
    return makeViolation(
      'ACTIVE_NO_MOVES',
      'GameStatus is active but getValidMoves returned 0 moves',
      seen,
      context
    );
  }

  for (const move of moves) {
    const validation = orchestratorValidateMove(seen.state, move);
    if (!validation.valid) {
      return makeViolation(
        'ORCHESTRATOR_VALIDATE_MOVE_FAILED',
        `orchestrator validateMove rejected move of type ${move.type} for player ${move.player} in phase ${seen.state.currentPhase}: ${validation.reason ?? 'no reason provided'}`,
        seen,
        context
      );
    }
  }

  if (active && moves.length === 0) {
    return makeViolation(
      'ACTIVE_NO_CANDIDATE_MOVES',
      'GameStatus is active but no candidate moves were available for selection',
      seen,
      context
    );
  }
  return undefined;
}

/** Plays the move; returns a violation if the host refuses it or throws. */
async function applyMove(
  engine: SoakHost,
  move: Move,
  seen: SeenState,
  context: TurnContext
): Promise<InvariantViolation | undefined> {
  const { id: _id, timestamp: _timestamp, moveNumber: _moveNumber, ...rest } = move;
  try {
    const result = await engine.makeMove({ ...rest, thinkTime: 0 });
    if (result.success) return undefined;
    return makeViolation(
      'HOST_REJECTED_MOVE',
      `GameEngine.makeMove rejected move of type ${move.type}: ${result.error ?? 'no error message'}`,
      seen,
      context
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return makeViolation(
      'UNHANDLED_EXCEPTION',
      `Exception while applying move of type ${move.type}: ${message}`,
      seen,
      context
    );
  }
}

/** Placements, movements and captures are preferred to all other moves. */
const REAL_MOVE_TYPES: ReadonlySet<Move['type']> = new Set<Move['type']>([
  'place_ring',
  'skip_placement',
  'move_stack',
  'overtaking_capture',
  'continue_capture_segment',
]);

function pickMove(moves: Move[], rng: SeededRNG): Move {
  const realMoves = moves.filter((m) => REAL_MOVE_TYPES.has(m.type));
  const candidates = realMoves.length > 0 ? realMoves : moves;
  return candidates[rng.nextInt(0, candidates.length)];
}

function victoryTypeOf(state: GameState): GameRunResult['victoryType'] {
  const winner = state.players.find((p) => p.playerNumber === state.winner);
  if (!winner) return undefined;
  if (winner.eliminatedRings >= state.victoryThreshold) return 'elimination';
  if (winner.territorySpaces >= state.territoryVictoryThreshold) return 'territory';
  return 'unknown';
}

/** Plays one game with random moves, the same ones for the same seed. */
export async function playSoakGame(
  engine: SoakHost,
  game: SoakGame,
  { maxTurns, onTurn, log }: PlayOptions
): Promise<GameRunResult> {
  const rng = new SeededRNG(game.seed);
  const name = game.vector?.id ?? game.gameId;
  const lastMoves: Move[] = [];
  const invariantViolations: InvariantViolation[] = [];
  let turns = 0;
  let completed = false;
  let victoryType: GameRunResult['victoryType'];
  let before: SeenState | undefined;

  for (; turns < maxTurns; turns += 1) {
    onTurn();
    const seen = see(engine.getGameState());
    const { state } = seen;
    const context: TurnContext = { game, turnIndex: turns, lastMoves, before };

    const lastPhase = before?.state.currentPhase;
    if (state.currentPhase !== lastPhase) {
      log(
        `[${name}] Turn ${turns}: Phase ${lastPhase ?? 'START'} -> ${state.currentPhase} (player ${state.currentPlayer})`
      );
    }

    invariantViolations.push(...checkPosition(seen, context));
    if (invariantViolations.length > 0) break;

    if (state.gameStatus === 'completed') {
      completed = true;
      victoryType = victoryTypeOf(state);
      log(`[${name}] Game completed: winner=${state.winner}, victoryType=${victoryType}`);
      break;
    }

    // getValidMoves may resolve a blocked state by itself (forced elimination,
    // skips) and advance the turn, so the moves are checked against the state
    // after the call.
    const moves = engine.getValidMoves(state.currentPlayer);
    const asked = see(engine.getGameState());
    const moveViolation = checkMoves(moves, asked, context);
    if (moveViolation) {
      invariantViolations.push(moveViolation);
      break;
    }
    if (moves.length === 0) {
      // The game ended while the host was asked for moves.
      completed = asked.state.gameStatus === 'completed';
      break;
    }

    const move = pickMove(moves, rng);
    lastMoves.push(move);
    const hostViolation = await applyMove(engine, move, seen, context);
    if (hostViolation) {
      invariantViolations.push(hostViolation);
      break;
    }

    before = seen;
  }

  const hitMaxTurns = turns >= maxTurns;
  if (hitMaxTurns) {
    victoryType = 'timeout';
    log(`[${name}] Game hit max turns (${maxTurns})`);
  }

  return {
    boardType: game.boardType,
    hostMode: HOST_MODE,
    gameIndex: game.gameIndex,
    seed: game.seed,
    turns,
    completed,
    hitMaxTurns,
    invariantViolations,
    ...(game.vector && { vectorId: game.vector.id, vectorFamily: game.vector.family }),
    ...(victoryType !== undefined && { victoryType }),
  };
}

/** The result of a vector whose position could not be loaded. */
export function vectorLoadFailure(game: SoakGame, err: unknown): GameRunResult {
  const { boardType, gameId, gameIndex, seed } = game;
  const vector = game.vector && { vectorId: game.vector.id, vectorFamily: game.vector.family };
  const message = err instanceof Error ? err.message : String(err);
  return {
    boardType,
    hostMode: HOST_MODE,
    gameIndex,
    seed,
    turns: 0,
    completed: false,
    hitMaxTurns: false,
    invariantViolations: [
      {
        id: 'VECTOR_STATE_LOAD_FAILED',
        message: `Failed to load vector state: ${message}`,
        boardType,
        hostMode: HOST_MODE,
        gameId,
        gameIndex,
        turnIndex: 0,
        seed,
        gameStatus: 'waiting',
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        markers: 0,
        collapsed: 0,
        sInvariant: 0,
        eliminatedRings: 0,
        totalRingsEliminated: 0,
        movesTail: [],
        ...vector,
      },
    ],
    ...vector,
  };
}
