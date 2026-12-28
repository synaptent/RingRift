/**
 * ReplayService - HTTP client for the GameReplayDB REST API.
 *
 * This service communicates with the Python AI service's replay endpoints
 * to browse, query, and replay games stored in the SQLite database.
 *
 * Usage:
 *   const replayService = new ReplayService('http://localhost:8001');
 *   const games = await replayService.listGames({ board_type: 'square8' });
 *   const state = await replayService.getStateAtMove(gameId, 10);
 *
 * See: docs/archive/plans/GAME_REPLAY_DB_SANDBOX_INTEGRATION_PLAN.md
 */

import { readEnv } from '../../shared/utils/envFlags';
import type {
  ReplayGameListResponse,
  ReplayGameMetadata,
  ReplayGameQueryParams,
  ReplayMovesResponse,
  ReplayStateResponse,
  ReplayChoicesResponse,
  ReplayStatsResponse,
  StoreGameRequest,
  StoreGameResponse,
} from '../types/replay';
import type { GameHistoryResponse, GameDetailsResponse } from './api';
import { isTerminalReplayStatus } from '../utils/replayRead';
import type {
  GameRecord,
  MoveRecord,
  GameRecordMetadata,
  GameOutcome,
  PlayerRecordInfo,
} from '../../shared/types/gameRecord';
import { readFinalScore } from '../../shared/engine/finalScore';
import { readStoredMove } from '../../shared/replay/storedMove';
import type { Move, BoardType, GameState } from '../../shared/types/game';
import { reverseStackOrder } from '../../shared/engine/contracts/ringOrder';
import {
  deserializeBoardState,
  serializeBoardState,
  type SerializedBoardState,
} from '../../shared/engine/contracts/serialization';

// Allow a full recording to transfer without blocking the sync queue indefinitely.
const REPLAY_TIMEOUT_MS = 30_000;
const AVAILABILITY_TIMEOUT_MS = 3_000;

async function withReplayDeadline<T>(
  send: (signal: AbortSignal) => Promise<T>,
  timeoutMs = REPLAY_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error('Replay request timed out.'));
      controller.abort();
    }, timeoutMs);
  });
  try {
    const requestPromise = send(controller.signal);
    // Prevent late AbortError rejections after timeout from becoming unhandled.
    void requestPromise.catch(() => undefined);
    // Include the body read. Some transports do not settle promptly on abort.
    return await Promise.race([requestPromise, deadline]);
  } finally {
    clearTimeout(timer);
  }
}

function readReplay<T>(url: string, action: string, gameId?: string): Promise<T> {
  return withReplayDeadline(async (signal) => {
    const response = await fetch(url, { signal });
    if (!response.ok) {
      if (response.status === 404 && gameId !== undefined) {
        throw new Error(`Game ${gameId} not found`);
      }
      throw new Error(`Failed to ${action}: ${response.status} ${response.statusText}`);
    }
    return response.json();
  });
}

/** Sandbox and IndexedDB states are TS order. FastAPI expects the top ring last. */
function toArchiveState(state: GameState) {
  // Older queued records can already have string keys rather than Map instances.
  const board =
    state.board.stacks instanceof Map
      ? serializeBoardState(state.board)
      : (state.board as unknown as SerializedBoardState);
  return {
    ...state,
    history: undefined,
    board: { ...board, stacks: reverseStackOrder(board.stacks) },
  };
}

/**
 * Get the AI service URL from environment or use default.
 *
 * Priority:
 * 1. RINGRIFT_AI_SERVICE_URL (runtime env)
 * 2. Current origin for production (uses nginx proxy at /api/replay/)
 * 3. localhost:8001 for local development
 */
function getAIServiceUrl(): string | null {
  const envUrl = readEnv('RINGRIFT_AI_SERVICE_URL');
  if (envUrl && typeof envUrl === 'string') {
    return envUrl.replace(/\/$/, '');
  }

  // In production, use the current origin (nginx proxies /api/replay/ to AI service)
  if (typeof window !== 'undefined') {
    const hostname = window.location.hostname;
    const protocol = window.location.protocol;
    const isLocalhost =
      hostname === 'localhost' ||
      hostname === '127.0.0.1' ||
      hostname === '::1' ||
      hostname === '[::1]';
    const isProduction = protocol === 'https:' || !isLocalhost;
    if (isProduction) {
      // Use same origin - nginx proxies /api/replay/ to the AI service
      return window.location.origin;
    }
  }

  // Default for local development
  return 'http://localhost:8001';
}

/**
 * ReplayService provides access to the GameReplayDB REST API.
 */
export class ReplayService {
  private baseUrl: string | null;
  private configured: boolean;

  constructor(aiServiceUrl?: string) {
    const rawUrl = aiServiceUrl ?? getAIServiceUrl();
    const url = typeof rawUrl === 'string' ? rawUrl.trim().replace(/\/+$/, '') : null;
    if (url) {
      this.baseUrl = `${url}/api/replay`;
      this.configured = true;
    } else {
      this.baseUrl = null;
      this.configured = false;
    }
  }

  /**
   * Check if the service is configured with a valid URL.
   * Returns false in production when RINGRIFT_AI_SERVICE_URL is not set.
   */
  isConfigured(): boolean {
    return this.configured;
  }

  /**
   * List games with optional filters.
   */
  async listGames(filters: ReplayGameQueryParams = {}): Promise<ReplayGameListResponse> {
    if (!this.baseUrl) {
      return { games: [], total: 0, page: 1, pageSize: 0, hasMore: false };
    }

    const params = new URLSearchParams();
    Object.entries(filters).forEach(([key, value]) => {
      if (value !== undefined && value !== null) {
        params.set(key, String(value));
      }
    });

    const url = `${this.baseUrl}/games${params.toString() ? `?${params.toString()}` : ''}`;
    return readReplay(url, 'list games');
  }

  /**
   * Get detailed metadata for a specific game including player info.
   */
  async getGame(gameId: string): Promise<ReplayGameMetadata> {
    if (!this.baseUrl) {
      throw new Error('ReplayService is not configured');
    }
    const reply = await readReplay<ReplayGameMetadata>(
      `${this.baseUrl}/games/${encodeURIComponent(gameId)}`,
      'get game',
      gameId
    );
    if (
      reply?.gameId !== gameId ||
      !Number.isSafeInteger(reply.totalMoves) ||
      reply.totalMoves < 0
    ) {
      throw new Error('Invalid replay metadata for the requested game.');
    }
    return reply;
  }

  /**
   * Get reconstructed game state at a specific move.
   *
   * @param gameId - Game identifier
   * @param moveNumber - Move number (0 = initial state, N = after move N)
   */
  async getStateAtMove(gameId: string, moveNumber: number): Promise<ReplayStateResponse> {
    if (!this.baseUrl) {
      throw new Error('ReplayService is not configured');
    }
    if (!Number.isSafeInteger(moveNumber) || moveNumber < 0) {
      throw new Error('Invalid replay position for the requested move.');
    }
    const params = new URLSearchParams({ move_number: String(moveNumber) });
    const reply = await readReplay<ReplayStateResponse>(
      `${this.baseUrl}/games/${encodeURIComponent(gameId)}/state?${params.toString()}`,
      'get state',
      gameId
    );
    if (
      reply?.moveNumber !== moveNumber ||
      !Number.isSafeInteger(reply.totalMoves) ||
      reply.totalMoves < moveNumber ||
      !reply.gameState ||
      !reply.gameState.board
    ) {
      throw new Error('Invalid replay position for the requested move.');
    }
    const state = reply.gameState;
    const board = state.board as unknown as SerializedBoardState;
    return {
      ...reply,
      gameState: {
        ...state,
        board: deserializeBoardState({ ...board, stacks: reverseStackOrder(board.stacks) }),
        createdAt: new Date(state.createdAt),
        lastMoveAt: new Date(state.lastMoveAt),
        moveHistory: (state.moveHistory ?? []).map((move) => ({
          ...move,
          timestamp: new Date(move.timestamp),
        })),
        history: [],
      },
    };
  }

  /**
   * Get moves for a game in a range.
   *
   * @param gameId - Game identifier
   * @param start - Start move number (inclusive, default 0)
   * @param end - End move number (exclusive, default all)
   * @param limit - Max moves to return (default 100)
   */
  async getMoves(
    gameId: string,
    start = 0,
    end?: number,
    limit = 100
  ): Promise<ReplayMovesResponse> {
    if (!this.baseUrl) {
      throw new Error('ReplayService is not configured');
    }
    if (
      !Number.isSafeInteger(start) ||
      start < 0 ||
      !Number.isSafeInteger(limit) ||
      limit < 1 ||
      (end !== undefined && (!Number.isSafeInteger(end) || end < start))
    ) {
      throw new Error('Invalid replay move range.');
    }
    const params = new URLSearchParams({
      start: String(start),
      limit: String(limit),
    });
    if (end !== undefined) {
      params.set('end', String(end));
    }

    return readReplay(
      `${this.baseUrl}/games/${encodeURIComponent(gameId)}/moves?${params.toString()}`,
      'get moves',
      gameId
    );
  }

  /**
   * Get player choices made at a specific move.
   */
  async getChoices(gameId: string, moveNumber: number): Promise<ReplayChoicesResponse> {
    if (!this.baseUrl) {
      throw new Error('ReplayService is not configured');
    }
    if (!Number.isSafeInteger(moveNumber) || moveNumber < 0) {
      throw new Error('Invalid replay position for the requested move.');
    }
    const params = new URLSearchParams({ move_number: String(moveNumber) });
    return readReplay(
      `${this.baseUrl}/games/${encodeURIComponent(gameId)}/choices?${params.toString()}`,
      'get choices',
      gameId
    );
  }

  /**
   * Get database statistics.
   */
  async getStats(): Promise<ReplayStatsResponse> {
    if (!this.baseUrl) {
      return { totalGames: 0, totalMoves: 0, boardTypes: {}, playerCounts: {} };
    }
    return readReplay(`${this.baseUrl}/stats`, 'get stats');
  }

  /**
   * Store a game from the sandbox.
   *
   * Used by the sandbox UI to persist AI vs AI games to the database.
   */
  async storeGame(request: StoreGameRequest): Promise<StoreGameResponse> {
    if (!this.baseUrl) {
      // Return a failed response when not configured (production without AI service URL)
      return { success: false, message: 'ReplayService is not configured' };
    }
    const gameId = request.gameId;
    const moveCount = request.moves.length;
    const invalidReceipt = 'Replay acknowledgement did not confirm this recording.';
    const result = await withReplayDeadline<StoreGameResponse>(async (signal) => {
      const response = await fetch(`${this.baseUrl}/games`, {
        signal,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        // Keep the complete seat and timing fields. The smaller engine contract
        // projection drops these. History snapshots are redundant with moves.
        body: JSON.stringify(
          {
            ...request,
            initialState: toArchiveState(request.initialState),
            finalState: toArchiveState(request.finalState),
          },
          (_key, value) => {
            if (value instanceof Map) return Object.fromEntries(value);
            if (value instanceof Set) return Array.from(value);
            return value;
          }
        ),
      });

      if (!response.ok) {
        throw new Error(`Failed to store game: ${response.status} ${response.statusText}`);
      }

      try {
        return await response.json();
      } catch {
        throw new Error(invalidReceipt);
      }
    });
    if (
      !result ||
      typeof result !== 'object' ||
      Array.isArray(result) ||
      typeof result.success !== 'boolean'
    ) {
      throw new Error(invalidReceipt);
    }

    const { message, ...receipt } = result;
    if (!receipt.success) {
      // A service error may be structured JSON. Only expose text to the modal.
      return typeof message === 'string' ? { success: false, message } : { success: false };
    }

    // Sync deletes its local copy on success. The service sets both duplicate
    // flags only after matching content. Older fresh saves omit both flags.
    const {
      deduplicated = false,
      matchedContent = false,
      acceptedForTraining = false,
      parityStatus,
    } = receipt;
    if (
      typeof receipt.gameId !== 'string' ||
      !receipt.gameId.trim() ||
      (gameId && receipt.gameId !== gameId) ||
      receipt.totalMoves !== moveCount ||
      typeof deduplicated !== 'boolean' ||
      typeof matchedContent !== 'boolean' ||
      deduplicated !== matchedContent ||
      typeof acceptedForTraining !== 'boolean' ||
      (parityStatus != null && typeof parityStatus !== 'string') ||
      (message != null && typeof message !== 'string')
    ) {
      throw new Error(invalidReceipt);
    }
    return message == null ? receipt : result;
  }

  /**
   * Check if the replay service is available.
   */
  async isAvailable(): Promise<boolean> {
    if (!this.baseUrl) {
      return false;
    }
    try {
      const response = await withReplayDeadline(
        (signal) => fetch(`${this.baseUrl}/stats`, { method: 'GET', signal }),
        AVAILABILITY_TIMEOUT_MS
      );
      return response.ok;
    } catch {
      return false;
    }
  }
}

/**
 * Singleton instance for convenience.
 * Use this when you don't need to customize the AI service URL.
 */
let defaultInstance: ReplayService | null = null;

export function getReplayService(): ReplayService {
  if (!defaultInstance) {
    defaultInstance = new ReplayService();
  }
  return defaultInstance;
}

/**
 * Reset the singleton instance (for testing).
 */
export function resetReplayService(): void {
  defaultInstance = null;
}

// ──────────────────────────────────────────────────────────────────────────────
// Backend history → GameRecord adapter
// ──────────────────────────────────────────────────────────────────────────────

function toBoardType(raw: string): BoardType {
  if (raw === 'square8' || raw === 'square19' || raw === 'hex8' || raw === 'hexagonal') {
    return raw;
  }
  throw new Error('Cannot replay an unknown board.');
}

/**
 * Map a GameHistoryResponse.result into a GameOutcome for GameRecord.
 * A missing result uses the result_unavailable tag. Reject unfamiliar reasons.
 */
function toGameOutcome(result: GameHistoryResponse['result'] | undefined): GameOutcome {
  if (!result) {
    return 'abandonment';
  }

  const reason = result.reason as string;

  // Structural stalemate / generic completion reason. For downstream training
  // and stats we treat this as a draw, mirroring GameSession._mapResultToOutcome.
  if (reason === 'game_completed') {
    return 'draw';
  }
  const allowed: GameOutcome[] = [
    'ring_elimination',
    'territory_control',
    'last_player_standing',
    'timeout',
    'resignation',
    'draw',
    'abandonment',
  ];

  if ((allowed as string[]).includes(reason)) {
    return reason as GameOutcome;
  }

  throw new Error('Unknown replay outcome reason.');
}

/**
 * Adapt a backend GameHistoryResponse + GameDetailsResponse pair into:
 * - A minimal GameRecord suitable for replayHelpers.reconstructStateAtMove.
 * - A parallel Move[] array for feeding MoveHistory / playback UIs.
 *
 * This keeps the mapping logic in one place and avoids leaking GameRecord
 * details throughout the UI.
 */
export function adaptHistoryToGameRecord(
  history: GameHistoryResponse,
  details: GameDetailsResponse
): { record: GameRecord; movesForDisplay: Move[] } {
  const boardType = toBoardType(details.boardType);
  if (history.gameId !== details.id) throw new Error('Replay metadata belongs to another game.');
  const historyMoves = history.moves;
  const numPlayers = details.maxPlayers;
  if (!Number.isInteger(numPlayers) || numPlayers < 2 || numPlayers > 4)
    throw new Error('Invalid seat count.');
  if (
    !Array.isArray(historyMoves) ||
    !Number.isSafeInteger(history.totalMoves) ||
    history.totalMoves < 0
  )
    throw new Error('Invalid replay length.');
  const playerIdToSeat = new Map<string, number>();
  const players: PlayerRecordInfo[] = Array.from({ length: numPlayers }, (_, i) => ({
    playerNumber: i + 1,
    username: `AI Player ${i + 1}`,
    playerType: 'ai',
  }));
  details.players.forEach((p, i) => {
    const seat = p.playerNumber ?? i + 1;
    if (
      !Number.isInteger(seat) ||
      seat < 1 ||
      seat > numPlayers ||
      players[seat - 1].playerType === 'human' ||
      playerIdToSeat.has(p.id)
    ) {
      throw new Error('Invalid or duplicate replay seat.');
    }
    playerIdToSeat.set(p.id, seat);
    players[seat - 1] = {
      id: p.id,
      playerNumber: seat,
      username: p.username,
      playerType: 'human',
      ratingBefore: p.rating,
    };
  });
  const opponentSeats = new Set<number>();
  for (const ai of history.aiPlayers ?? []) {
    const seat = ai.playerNumber;
    if (
      !Number.isInteger(seat) ||
      seat < 1 ||
      seat > numPlayers ||
      ai.playerType !== 'ai' ||
      players[seat - 1].playerType !== 'ai' ||
      opponentSeats.has(seat) ||
      (ai.aiMode === 'local_heuristic' && (ai.aiDifficulty != null || ai.aiType != null)) ||
      (ai.localAfterMove !== undefined &&
        (ai.aiMode !== 'local_heuristic' ||
          !Number.isSafeInteger(ai.localAfterMove) ||
          ai.localAfterMove < 0 ||
          ai.localAfterMove > history.totalMoves))
    ) {
      throw new Error('Invalid or duplicate replay opponent.');
    }
    opponentSeats.add(seat);
    players[seat - 1] = { ...ai };
  }
  // replayHelpers follows a replacement by identity across seat swaps.
  // Include the IDs it supplies for unnamed seats so only one opponent changes.
  const replayIdentities = new Set(players.map((p) => p.id ?? `player${p.playerNumber}`));
  if (replayIdentities.size !== numPlayers) throw new Error('Duplicate replay player identity.');

  const moveRecords: MoveRecord[] = [];
  const movesForDisplay: Move[] = [];
  let swapped = false;
  for (const [index, entry] of historyMoves.entries()) {
    if (index >= history.totalMoves) throw new Error(`Unexpected move ${index + 1}.`);
    const seat = playerIdToSeat.get(entry.playerId);
    const move = readStoredMove(entry, index + 1, numPlayers, swapped && seat ? 3 - seat : seat);
    if (move.type === 'swap_sides') swapped = true;
    moveRecords.push(move);
    movesForDisplay.push({
      ...move,
      id: `history-${history.gameId}-${entry.moveNumber}`,
      to: move.to ?? move.from ?? { x: 0, y: 0 },
      timestamp: new Date(entry.timestamp),
      thinkTime: move.thinkTimeMs,
    });
  }
  if (history.totalMoves !== historyMoves.length)
    throw new Error(`Missing move ${historyMoves.length + 1}.`);
  // A live game can advance between reads. For a completed game, a legal
  // prefix alone cannot establish the final position.
  if (isTerminalReplayStatus(details.status) && details.moveCount !== history.totalMoves) {
    throw new Error('The recorded move counts disagree. Reload the game to try again.');
  }
  const outcome = toGameOutcome(history.result);
  // Match online review. An abandoned room does not confirm a clock
  // expiry, or a resignation with no recorded play.
  if (details.status === 'abandoned') {
    if (outcome === 'timeout') throw new Error('An abandoned game cannot confirm a timeout.');
    if (outcome === 'resignation' && historyMoves.length === 0) {
      throw new Error('An abandoned game cannot confirm a resignation before the first move.');
    }
  }
  const originalWinner = details.winner ? playerIdToSeat.get(details.winner.id) : undefined;
  const finalWinner = swapped && originalWinner ? 3 - originalWinner : originalWinner;
  // Older results can omit the seat. An explicit null records no winner,
  // so a conflicting account must never supply one, even after a swap.
  const winner =
    history.result && history.result.winner === undefined
      ? finalWinner
      : (history.result?.winner ?? undefined);
  if (history.result && details.winner && (!finalWinner || winner !== finalWinner))
    throw new Error('Inconsistent replay winner.');
  if (history.result && winner == null && outcome !== 'draw' && outcome !== 'abandonment')
    throw new Error('Missing replay winner.');
  if (winner != null && (!Number.isInteger(winner) || winner < 1 || winner > numPlayers))
    throw new Error('Invalid replay winner.');

  const closedWithoutWinner =
    details.status === 'abandoned' &&
    history.result?.reason === 'abandonment' &&
    history.rulesOptions?.departureProtocol === 'play-on-v1' &&
    numPlayers > 2 &&
    winner === undefined;
  const firstHistoryTs = historyMoves[0]?.timestamp;
  const lastHistoryTs = historyMoves[historyMoves.length - 1]?.timestamp ?? firstHistoryTs;

  const startedAt = details.startedAt ?? firstHistoryTs ?? new Date().toISOString();
  const endedAt = details.endedAt ?? lastHistoryTs ?? startedAt;

  const rawDurationMs = new Date(endedAt).getTime() - new Date(startedAt).getTime();
  const totalDurationMs = Number.isFinite(rawDurationMs) ? Math.max(0, rawDurationMs) : 0;
  const score = readFinalScore(history.result?.finalScore, numPlayers);

  const record: GameRecord = {
    id: history.gameId,
    ...(history.rngSeed !== undefined && { rngSeed: history.rngSeed }),
    ...(history.rulesOptions && { rulesOptions: history.rulesOptions }),
    boardType,
    numPlayers,
    isRated: details.isRated,
    players,
    ...(winner !== undefined && { winner }),
    outcome,
    finalScore: score ?? { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
    startedAt,
    endedAt,
    totalMoves: history.totalMoves,
    totalDurationMs,
    moves: moveRecords,
    metadata: {
      recordVersion: '1.0.0-client-replay',
      createdAt: endedAt,
      source: opponentSeats.size ? 'human_vs_ai' : 'online_game',
      sourceId: history.gameId,
      eligibleForTraining: false,
      tags: [
        'client_replay',
        'backend_history',
        ...(closedWithoutWinner ? ['host_closed_without_winner'] : []),
        ...(players.some((p) => p.aiMode === 'local_heuristic') ? ['local_opponent'] : []),
        ...(!history.result ? ['result_unavailable'] : []),
        ...(!score ? ['score_unavailable'] : []),
      ],
    } as GameRecordMetadata,
  };

  return { record, movesForDisplay };
}
