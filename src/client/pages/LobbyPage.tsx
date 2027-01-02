import { RulesPicker } from '../components/RulesPicker';
import type { RulesChoice } from '../../shared/engine/standardRules';
import { LobbyLevelChoice } from '../components/LobbyLevelChoice';
import { CopyInviteLinkButton } from '../components/CopyInviteLinkButton';
import { useAuth } from '../contexts/AuthContext';
import React, { useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { useDocumentTitle } from '../hooks/useDocumentTitle';
import { useLobbyGames } from '../hooks/useLobbyGames';
import { gameApi, UnconfirmedGameCreation, UnconfirmedSeatChange } from '../services/api';
import { storedAccount } from '../utils/tokenAccount';
import { gameIdLabels } from '../utils/completedGames';
import { matchesPublicOffer, roomSeatKey, roomSeats } from '../utils/roomSeats';
import { useLobbyFocus } from '../hooks/useLobbyFocus';
import { BoardType, CreateGameRequest, Game } from '../../shared/types/game';
import LoadingSpinner from '../components/LoadingSpinner';
import { Button } from '../components/ui/Button';
import { Dialog } from '../components/ui/Dialog';
import { InlineAlert } from '../components/ui/InlineAlert';
import { Select } from '../components/ui/Select';
import { extractErrorMessage, isUnconfirmed } from '../utils/errorReporting';
import { DIFFICULTY_DESCRIPTORS, calibrationLevels } from '../utils/difficultyUx';
import {
  sendDifficultyCalibrationEvent,
  storeDifficultyCalibrationSession,
} from '../utils/difficultyCalibrationTelemetry';
import { useMatchmaking } from '../hooks/useMatchmaking';
import { QueueStatus } from '../components/QueueStatus';
import { AIQuickPlayPanel, AIQuickPlayOption } from '../components/AIQuickPlayPanel';
import { AIPersonaPicker, personasFeatureEnabled } from '../components/AIPersonaPicker';
import { useGameLaunch } from '../hooks/useGameLaunch';
import { prepareAIRequest } from '../utils/aiOpponent';
import { type PersonaId } from '../config/aiQuickPlay';

interface FormState {
  boardType: BoardType;
  maxPlayers: number;
  isRated: boolean;
  isPrivate: boolean;
  timeControlType: 'blitz' | 'rapid' | 'classical';
  initialTime: number;
  increment: number;
  aiCount: number;
  aiDifficulty: number;
  /** When true, create a canonical Square-8 2-player calibration game vs AI. */
  isCalibrationGame: boolean;
  /** Enable pie rule (swap sides) for 2-player games. Off by default. */
  pieRuleEnabled: boolean;
  /** Which rules, when not the board's standard rules. */
  rules?: Pick<RulesChoice, 'classic' | 'claim' | 'leaveRing'>;
}

interface LobbyFilters {
  boardType?: BoardType | 'all' | undefined;
  isRated?: boolean | 'all' | undefined;
  playerCount?: number | 'all' | undefined;
  searchTerm?: string | undefined;
  showInProgress?: boolean | undefined;
}

type SortOption = 'created' | 'players' | 'board_type' | 'rating';

const defaultForm: FormState = {
  boardType: 'square8',
  maxPlayers: 2,
  isRated: true,
  isPrivate: false,
  timeControlType: 'blitz',
  initialTime: 600,
  increment: 0,
  aiCount: 1,
  aiDifficulty: 5,
  isCalibrationGame: false,
  pieRuleEnabled: false,
};

const boardNames: Record<BoardType, string> = {
  square8: '8x8',
  square10: '10x10',
  square19: '19x19',
  hex8: 'Hex 8',
  hexagonal: 'Hexagonal',
};

const SEAT_CONFIRMATION_MS = 30_000;
const LIST_REFRESH = Symbol('list refresh');

function startingTime(seconds: number) {
  if (seconds < 60 || !Number.isInteger(seconds)) return seconds + 's';
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return rest ? minutes + 'm ' + rest + 's' : minutes + 'm';
}

function ratedLabel(isRated: unknown) {
  if (typeof isRated !== 'boolean') return 'Rated status unknown';
  return isRated ? 'Rated' : 'Unrated';
}

function GameCard({
  game,
  idLabel,
  personal,
  roomFocus,
  checkingSeats,
  onJoin,
  joinDisabled,
  onSpectate,
  onReturn,
  onCancel,
  onRefresh,
  recoveryRef,
  leaving,
  currentUserId,
}: {
  game: Game;
  idLabel: string;
  personal: boolean;
  roomFocus: ReturnType<typeof useLobbyFocus>['roomFocus'];
  checkingSeats: boolean;
  onJoin: (offer: Game) => void;
  joinDisabled: boolean;
  onSpectate: (gameId: string) => void;
  onReturn: (gameId: string) => void;
  onCancel: (gameId: string, rediscover: boolean) => void;
  onRefresh: React.MouseEventHandler<HTMLButtonElement>;
  recoveryRef: React.RefCallback<HTMLButtonElement>;
  leaving: boolean;
  currentUserId: string;
}) {
  const { titleRef, trackAction } = roomFocus(game.id);
  // Describe the offer from the visible terms only, never the invite controls.
  const headerId = React.useId();
  const termsId = React.useId();
  const description = headerId + ' ' + termsId;
  if (checkingSeats) {
    return (
      <div data-testid={`lobby-game-${game.id}`} className="rounded-xl border p-4">
        <p role="status" ref={titleRef} tabIndex={-1}>
          {boardNames[game.boardType]} · {leaving ? 'Leaving game…' : 'Updating seats…'}
        </p>
      </div>
    );
  }
  const refresh = (
    <Button
      ref={recoveryRef}
      type="button"
      variant="outline"
      size="sm"
      onClick={onRefresh}
      disabled={leaving}
    >
      Refresh games
    </Button>
  );
  const roster = roomSeats(game);
  const seated = roster?.humanIds.includes(currentUserId);
  // A newer seat lookup can replace a public card with an invite-only
  // room. The public join route cannot accept a visitor there.
  const inviteOnly = !personal && !seated && game.allowSpectators === false;
  if (!roster || (personal && !seated) || inviteOnly) {
    return (
      <div
        data-testid={`lobby-game-${game.id}`}
        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border p-4"
      >
        <p role="status" ref={titleRef} tabIndex={-1}>
          {boardNames[game.boardType]} ·{' '}
          {inviteOnly && roster
            ? 'Private game. You need the host’s invitation link.'
            : 'Could not confirm the players in this game.'}
        </p>
        {refresh}
      </div>
    );
  }
  const { hostId, humanIds, filled: playerCount } = roster;
  const isCreator = Boolean(currentUserId) && hostId === currentUserId;
  // The lobby total already includes computer reservations up to capacity.
  const computerSeats = playerCount - humanIds.length;
  const isFull = playerCount >= game.maxPlayers;
  // Joining can start a rated clock. Keep existing seats and spectating
  // available while the player refreshes an incomplete offer.
  const openSeat = !seated && !isFull && game.status === 'waiting';
  const termsKnown = typeof game.isRated === 'boolean' && game.timeControl != null;
  // A refresh can turn Join into the last seat or Leave into Cancel.
  // Require a fresh press for a different roster or different game terms.
  const seatKey = roomSeatKey(game, roster);

  return (
    <div
      data-testid={`lobby-game-${game.id}`}
      className="bg-raised rounded-2xl p-4 transition-all border-2 border-transparent hover:border-line"
    >
      <div id={headerId} className="flex flex-wrap items-center justify-between mb-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h4 ref={titleRef} tabIndex={-1} className="font-semibold text-ink break-all">
            {`${game.player1?.username?.trim() || 'Unknown'}'s Game`}
          </h4>
          <span className="rounded-lg bg-ground px-2 py-0.5 text-soft">
            {ratedLabel(game.isRated)}
          </span>
          {game.status === 'active' && (
            <span className="rounded-lg bg-ground px-2 py-0.5 text-soft">In Progress</span>
          )}
        </div>

        <div className="text-base text-soft">
          {playerCount}/{game.maxPlayers} players
          {computerSeats > 0 && (
            <span className="block">
              Includes {computerSeats} {computerSeats === 1 ? 'computer' : 'computers'}
            </span>
          )}
        </div>
      </div>

      <div id={termsId} className="grid grid-cols-2 gap-2 text-base text-soft mb-3">
        <div>
          <span className="font-medium text-ink">Board:</span>{' '}
          <span className="text-soft">{boardNames[game.boardType]}</span>
        </div>
        {game.timeControl ? (
          <div>
            <span className="font-medium text-ink">Time:</span>{' '}
            <span className="text-soft">
              {startingTime(game.timeControl.initialTime)} +{game.timeControl.increment}s
            </span>
          </div>
        ) : (
          <div>Clock unavailable</div>
        )}
        <div>
          <span className="font-medium text-ink">Rating:</span>{' '}
          <span className="text-soft">{game.player1?.rating ?? '?'}</span>
        </div>
        <span title={game.id} className="font-mono [overflow-wrap:anywhere]">
          Game ID {idLabel}
        </span>
      </div>

      <div ref={trackAction} className="flex flex-wrap gap-2">
        {leaving && <span role="status">Leaving game…</span>}
        {seated && !leaving && (
          <Button
            aria-describedby={description}
            ref={recoveryRef}
            type="button"
            size="sm"
            onClick={() => onReturn(game.id)}
          >
            Return to game
          </Button>
        )}
        {openSeat && !termsKnown && refresh}
        {openSeat && termsKnown && (
          <Button
            key={seatKey}
            ref={recoveryRef}
            type="button"
            className="flex-1"
            disabled={joinDisabled || leaving}
            onKeyDown={(event) => {
              // Holding the key used to refresh must not also take the seat.
              if (event.repeat && (event.key === 'Enter' || event.key === ' '))
                event.preventDefault();
            }}
            aria-describedby={description}
            onClick={() => onJoin(game)}
          >
            Join Game
          </Button>
        )}

        {!seated && isFull && game.status === 'waiting' && (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled
            className="flex-1 cursor-not-allowed"
          >
            Game Full
          </Button>
        )}

        {seated && !leaving && game.status === 'waiting' && (
          <Button
            key={seatKey}
            ref={trackAction}
            type="button"
            variant="danger"
            size="sm"
            aria-describedby={description}
            onClick={() => onCancel(game.id, game.allowSpectators === true)}
          >
            {isCreator && humanIds.length === 1 ? 'Cancel' : 'Leave game'}
          </Button>
        )}

        {isCreator && !isFull && !leaving && game.status === 'waiting' && game.inviteCode && (
          <div key={game.inviteCode} ref={trackAction} className="contents">
            <CopyInviteLinkButton inviteCode={game.inviteCode} hostId={currentUserId} />
          </div>
        )}

        {!seated && !leaving && game.allowSpectators === true && (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            ref={trackAction}
            aria-describedby={description}
            onClick={() => onSpectate(game.id)}
            title="Watch this game"
          >
            👁️ Watch
          </Button>
        )}
      </div>
    </div>
  );
}

function LobbyFilters({
  hasLiveGames,
  filters,
  onFilterChange,
}: {
  hasLiveGames: boolean;
  filters: LobbyFilters;
  onFilterChange: (filters: LobbyFilters) => void;
}) {
  return (
    <div className="bg-raised rounded-2xl p-4 space-y-4 border-2 border-transparent sticky top-4">
      <h3 className="font-semibold text-lg text-ink">Filters</h3>

      {/* Board Type Filter */}
      <div>
        <label
          htmlFor="lobby-filter-board-type"
          className="block text-base font-medium text-ink mb-1"
        >
          Board Type
        </label>
        <Select
          id="lobby-filter-board-type"
          value={filters.boardType ?? 'all'}
          onChange={(e) =>
            onFilterChange({
              ...filters,
              boardType: e.target.value === 'all' ? undefined : (e.target.value as BoardType),
            })
          }
        >
          <option value="all">All</option>
          <option value="square8">Square 8x8</option>
          <option value="square19">Square 19x19</option>
          <option value="hex8">Hex 8 (small)</option>
          <option value="hexagonal">Hexagonal</option>
        </Select>
      </div>

      {/* Rated Filter */}
      <div>
        <label
          htmlFor="lobby-filter-game-type"
          className="block text-base font-medium text-ink mb-1"
        >
          Game Type
        </label>
        <Select
          id="lobby-filter-game-type"
          value={filters.isRated === undefined ? 'all' : filters.isRated.toString()}
          onChange={(e) =>
            onFilterChange({
              ...filters,
              isRated: e.target.value === 'all' ? undefined : e.target.value === 'true',
            })
          }
        >
          <option value="all">All</option>
          <option value="true">Rated Only</option>
          <option value="false">Unrated Only</option>
        </Select>
      </div>

      {/* Player Count Filter */}
      <div>
        <label
          htmlFor="lobby-filter-player-count"
          className="block text-base font-medium text-ink mb-1"
        >
          Players
        </label>
        <Select
          id="lobby-filter-player-count"
          value={filters.playerCount ?? 'all'}
          onChange={(e) =>
            onFilterChange({
              ...filters,
              playerCount: e.target.value === 'all' ? undefined : parseInt(e.target.value, 10),
            })
          }
        >
          <option value="all">All</option>
          <option value="2">2 Players</option>
          <option value="3">3 Players</option>
          <option value="4">4 Players</option>
        </Select>
      </div>

      {/* Search */}
      <div>
        <label htmlFor="lobby-filter-search" className="block text-base font-medium text-ink mb-1">
          Search
        </label>
        <input
          id="lobby-filter-search"
          type="text"
          className="w-full px-3 py-2 rounded-lg bg-slate-900 border border-slate-600 text-base text-ink placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-emerald-500"
          placeholder="Creator name or game ID..."
          value={filters.searchTerm ?? ''}
          onChange={(e) =>
            onFilterChange({
              ...filters,
              searchTerm: e.target.value || undefined,
            })
          }
        />
      </div>

      {hasLiveGames ? (
        <div className="flex items-center">
          <input
            type="checkbox"
            id="show-in-progress"
            checked={filters.showInProgress ?? false}
            onChange={(e) =>
              onFilterChange({
                ...filters,
                showInProgress: e.target.checked ? true : undefined,
              })
            }
            className="mr-2 rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
          />
          <label htmlFor="show-in-progress" className="text-base text-ink">
            Show games in progress
          </label>
        </div>
      ) : (
        <p className="text-sm text-soft">Use a spectator link to follow a live game.</p>
      )}

      {/* Clear Filters */}
      <Button
        type="button"
        variant="secondary"
        size="sm"
        fullWidth
        onClick={() => onFilterChange({})}
      >
        Clear All Filters
      </Button>
    </div>
  );
}

function SortControls({
  sortBy,
  onSortChange,
}: {
  sortBy: SortOption;
  onSortChange: (sort: SortOption) => void;
}) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-base text-soft">Sort by:</span>
      <Select
        value={sortBy}
        onChange={(e) => onSortChange(e.target.value as SortOption)}
        size="sm"
        aria-label="Sort games by"
      >
        <option value="created">Newest First</option>
        <option value="players">Most Players</option>
        <option value="board_type">Board Type</option>
        <option value="rating">Rated First</option>
      </Select>
    </div>
  );
}

function EmptyLobby({
  limited,
  hasFilters,
  onClearFilters,
  onCreate,
}: {
  limited: boolean;
  hasFilters: boolean;
  onClearFilters: () => void;
  onCreate: () => void;
}) {
  if (hasFilters) {
    return (
      <div className="text-center py-16 bg-raised rounded-2xl border-2 border-transparent">
        <h3 className="text-xl font-semibold text-ink mb-2">
          {limited ? 'No matches in the loaded games' : 'No games match your filters'}
        </h3>
        <p className="text-soft mb-4">Try adjusting your filters or create a new game</p>
        <Button type="button" onClick={onClearFilters}>
          Clear Filters
        </Button>
      </div>
    );
  }

  return (
    <div className="text-center py-16 bg-raised rounded-2xl border-2 border-transparent">
      <h3 className="text-xl font-semibold text-ink mb-2">
        {limited ? 'No open games in this list' : 'No games available'}
      </h3>
      {!limited && <p className="text-soft mb-4">Be the first to create a game!</p>}
      <Button type="button" onClick={onCreate}>
        Create Game
      </Button>
    </div>
  );
}

function filterGames(games: Game[], filters: LobbyFilters): Game[] {
  return games.filter((game) => {
    // Board type filter
    if (filters.boardType && game.boardType !== filters.boardType) {
      return false;
    }

    // Rated filter
    if (filters.isRated !== undefined && game.isRated !== filters.isRated) {
      return false;
    }

    // Player count filter
    if (filters.playerCount && game.maxPlayers !== filters.playerCount) {
      return false;
    }

    // Search term
    const trimmedSearch = filters.searchTerm?.trim();
    if (trimmedSearch) {
      const term = trimmedSearch.toLowerCase();
      const matchesCreator = game.player1?.username?.toLowerCase().includes(term);
      const matchesId = game.id.toLowerCase().includes(term);
      if (!matchesCreator && !matchesId) {
        return false;
      }
    }

    // Show in progress
    if (!filters.showInProgress && game.status !== 'waiting') {
      return false;
    }

    return true;
  });
}

function safeTimestamp(value: Date | string | undefined): number {
  if (!value) return 0;
  const ms = new Date(value).getTime();
  return Number.isFinite(ms) ? ms : 0;
}

function formatCreatedAt(value: Date | string | undefined): string {
  if (!value) return 'Unknown date';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Unknown date' : date.toLocaleString();
}

function sortGames(games: Game[], sortBy: SortOption): Game[] {
  const sorted = [...games];

  switch (sortBy) {
    case 'created':
      return sorted.sort((a, b) => safeTimestamp(b.createdAt) - safeTimestamp(a.createdAt));
    case 'players': {
      const getPlayerCount = (game: Game) => roomSeats(game)?.filled ?? 0;
      return sorted.sort((a, b) => getPlayerCount(b) - getPlayerCount(a));
    }
    case 'board_type':
      return sorted.sort((a, b) => a.boardType.localeCompare(b.boardType));
    case 'rating':
      return sorted.sort((a, b) => Number(b.isRated === true) - Number(a.isRated === true));
    default:
      return sorted;
  }
}

export default function LobbyPage() {
  const { user } = useAuth();
  return <AccountLobby key={user?.id} user={user} />;
}

function AccountLobby({ user }: { user: ReturnType<typeof useAuth>['user'] }) {
  const launch = useGameLaunch();
  // A request may still succeed on the server after this player leaves.
  // Retire its local actions before another route or account takes over.
  const lobbyActive = useRef(false);
  const leaveTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>());
  const [leavingRooms, setLeavingRooms] = useState<ReadonlySet<string>>(() => new Set());
  React.useLayoutEffect(() => {
    const pending = leaveTimers.current;
    lobbyActive.current = true;
    return () => {
      lobbyActive.current = false;
      for (const timer of pending.values()) clearTimeout(timer);
      pending.clear();
      launch.cancel();
    };
  }, [launch]);

  useDocumentTitle(
    'Lobby',
    'Create or join live multiplayer RingRift games. Play rated matches on square and hexagonal boards.'
  );
  const navigate = useNavigate();
  const [form, setForm] = useState<FormState>(defaultForm);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<{ message: string; unconfirmed: boolean } | null>(null);
  const [isJoining, setIsJoining] = useState(false);
  const [joinError, setJoinError] = useState<{ message: string } | null>(null);
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [filters, setFilters] = useState<LobbyFilters>({});
  const [sortBy, setSortBy] = useState<SortOption>('created');
  const [showDifficultyInfo, setShowDifficultyInfo] = useState(false);
  const difficultyInfoCloseButtonRef = useRef<HTMLButtonElement | null>(null);
  const currentUserId = user?.id ?? '';
  const {
    availableGames,
    personalRoomIds = new Set<string>(),
    checkingSeatIds,
    activeGames,
    isLoadingGames,
    isRefreshingGames,
    isCheckingActive,
    roomsIncomplete,
    publicLimit,
    activeIncomplete,
    updatesPaused,
    fetchAvailableGames,
    refreshActiveGames,
    removeGame,
  } = useLobbyGames(currentUserId);
  const resumeId = React.useId();
  const resumeLabels = gameIdLabels(activeGames);
  const { roomFocus, warningRef, listHeading } = useLobbyFocus();
  // Refresh disables or removes the focused control. The new action can be in another list.
  const focusTarget = useRef<string | typeof LIST_REFRESH | null>(null);
  const recoveryRef = (id: string | typeof LIST_REFRESH) => (button: HTMLButtonElement | null) => {
    if (!button || button.disabled || focusTarget.current !== id) return;
    focusTarget.current = null;
    if (document.activeElement === document.body) button.focus();
  };
  // A single action can vanish while its card stays. A requested refresh
  // already has a destination, so let it finish before moving focus.
  const cardRecoveryRef = (id: string) => (button: HTMLButtonElement | null) => {
    recoveryRef(id)(button);
    const detach = roomFocus(id).trackAction(button);
    return () => {
      if (focusTarget.current !== id) detach?.();
    };
  };
  React.useLayoutEffect(() => {
    if (isRefreshingGames) return;
    // A successful retry removes the warning after disabling its button.
    if (focusTarget.current === LIST_REFRESH && document.activeElement === document.body) {
      listHeading.current?.focus();
    }
    focusTarget.current = null;
  });

  // The seat deadline can fire before either the response or a storage event.
  // Refreshing also requests this player's private waiting rooms.
  const refreshSeats = (gameId: string) => {
    if (currentUserId && storedAccount() === currentUserId) void fetchAvailableGames(gameId);
  };
  // A lost reply can follow a seat change that the first timeout read missed.
  // Recheck the roster without replaying the write or clearing a newer notice.
  const recheckLostReply = (gameId: string, error: unknown) => {
    if (!lobbyActive.current) return;
    if (!(error instanceof UnconfirmedSeatChange) && !isUnconfirmed(error)) return;
    refreshSeats(gameId);
  };
  // A match may commit after cancellation or after the first recovery read.
  const [matchCheck, setMatchCheck] = useState<'offer' | 'requested' | 'signed-out' | null>(null);
  const [showFindMatchForm, setShowFindMatchForm] = useState(false);
  const [matchmakingBoardType, setMatchmakingBoardType] = useState<BoardType>('square8');
  // C2 persona selection applied to AI quick-play games. Single persona
  // shared across all AI seats — per-seat selection is a follow-up (C3).
  const [selectedPersonaId, setSelectedPersonaId] = useState<PersonaId | undefined>(undefined);

  // Matchmaking hook
  const {
    inQueue,
    estimatedWaitTime,
    queuePosition,
    searchCriteria,
    matchFound,
    error: matchmakingError,
    isConnecting: connectingToQueue,
    joinQueue,
    leaveQueue,
  } = useMatchmaking(true, refreshActiveGames);

  const hasAI = form.isCalibrationGame || form.aiCount > 0;
  const queueBusy = inQueue || connectingToQueue || matchFound;
  const launchDisabled = queueBusy || isSubmitting || isJoining;

  // Matchmaking owns a socket, while direct joins and creation use HTTP.
  // Claim the first action synchronously until React commits their busy state.
  const launchBlocked = useRef(launchDisabled);
  React.useLayoutEffect(() => {
    launchBlocked.current = launchDisabled;
  });
  const beginLaunch = () => {
    if (!lobbyActive.current || launchBlocked.current) return false;
    launchBlocked.current = true;
    return true;
  };

  const handleChange = <K extends keyof FormState>(key: K, value: FormState[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const checkCreatedGame = () => {
    if (currentUserId && storedAccount() === currentUserId) void fetchAvailableGames();
  };

  const creationFailed = (reason: unknown, fallback: string) => {
    const unconfirmed = reason instanceof UnconfirmedGameCreation;
    setError({ message: extractErrorMessage(reason, fallback), unconfirmed });
    if (!unconfirmed) return;
    // The room might be private or already playing. Restore the lobby and
    // read both lists without posting again or guessing which game is new.
    setShowCreateForm(false);
    checkCreatedGame();
  };

  const createGameFromForm = async (formState: FormState, signal: AbortSignal) => {
    const isCalibration = formState.isCalibrationGame;
    const effectiveBoardType: BoardType = isCalibration ? 'square8' : formState.boardType;
    const effectiveMaxPlayers = isCalibration ? 2 : formState.maxPlayers;
    const effectiveAiCount = isCalibration ? 1 : formState.aiCount ? effectiveMaxPlayers - 1 : 0;

    const effectiveAiDifficulty = formState.aiDifficulty;
    if (isCalibration && !calibrationLevels.includes(effectiveAiDifficulty)) {
      throw new Error('Choose a calibration level before starting the game.');
    }

    const isAiGame = effectiveAiCount > 0;
    const isRated = isAiGame ? false : formState.isRated;

    const payload: CreateGameRequest = {
      boardType: effectiveBoardType,
      maxPlayers: effectiveMaxPlayers,
      isRated,
      isPrivate: formState.isPrivate,
      timeControl: {
        type: formState.timeControlType,
        initialTime: formState.initialTime,
        increment: formState.increment,
      },
      ...(effectiveAiCount > 0
        ? {
            aiOpponents: {
              count: effectiveAiCount,
              difficulty: Array(effectiveAiCount).fill(effectiveAiDifficulty),
              mode: 'service',
            },
          }
        : {}),
      // Pie rule (swap sides) is opt-in for 2-player games
      ...(effectiveMaxPlayers === 2 && formState.pieRuleEnabled
        ? { rulesOptions: { swapRuleEnabled: true } }
        : {}),
      ...(!isCalibration && formState.rules && { rulesChoice: formState.rules }),
      ...(isCalibration
        ? {
            isCalibrationGame: true,
            calibrationDifficulty: effectiveAiDifficulty,
          }
        : {}),
    };

    await prepareAIRequest(payload, signal);
    if (signal.aborted) return;
    const game = await gameApi.createGame(payload, currentUserId);
    if (signal.aborted) return;

    if (isCalibration) {
      storeDifficultyCalibrationSession(game.id, {
        boardType: effectiveBoardType,
        numPlayers: effectiveMaxPlayers,
        difficulty: effectiveAiDifficulty,
        isCalibrationOptIn: true,
      });

      void sendDifficultyCalibrationEvent({
        type: 'difficulty_calibration_game_started',
        boardType: effectiveBoardType,
        numPlayers: effectiveMaxPlayers,
        difficulty: effectiveAiDifficulty,
        isCalibrationOptIn: true,
      });
    }

    return game;
  };

  const startFromForm = (settings: FormState, guided = false) =>
    launch.run(async (signal) => {
      setIsSubmitting(true);
      setError(null);
      try {
        const game = await createGameFromForm(settings, signal);
        if (!game || signal.aborted) return;
        navigate(`/game/${game.id}`);
      } catch (error: unknown) {
        if (!signal.aborted)
          creationFailed(
            error,
            guided ? 'Failed to create guided intro game' : 'Failed to create game'
          );
      } finally {
        if (!signal.aborted) setIsSubmitting(false);
      }
    });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (beginLaunch()) await startFromForm(form);
  };

  const handleGuidedIntro = async () => {
    if (!beginLaunch()) return;
    setShowCreateForm(true);

    const guidedForm: FormState = {
      ...defaultForm,
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      isPrivate: false,
      timeControlType: 'rapid',
      initialTime: 600,
      increment: 5,
      aiCount: 1,
      aiDifficulty: 2,
      // A first game is simpler when a stack that moves always leaves a marker.
      rules: { leaveRing: false },
    };

    setForm(guidedForm);
    await startFromForm(guidedForm, true);
  };

  const handleJoinGame = async (offer: Game) => {
    if (!beginLaunch()) return;
    const gameId = offer.id;
    // A public seat can start a clock too. Share the launch lock with Create
    // and Quick Play, even before the disabled state reaches the other cards.
    await launch.run(async (signal) => {
      setIsJoining(true);
      setJoinError(null);
      let stopWaitingForSeat: (() => void) | undefined;
      const timeout = new Error(
        'Could not confirm your seat. Check your games before trying again.'
      );
      const stopWaiting = new Promise<never>((_, reject) => {
        const stop = () => reject(timeout);
        signal.addEventListener('abort', stop, { once: true });
        const timer = setTimeout(stop, SEAT_CONFIRMATION_MS);
        stopWaitingForSeat = () => {
          clearTimeout(timer);
          signal.removeEventListener('abort', stop);
        };
      });
      let request: Promise<Game> | undefined;
      try {
        // Only stop waiting locally. A lost response may follow a committed
        // seat, so refresh the lobby without posting again or leaving it.
        request = gameApi.joinGame(gameId, currentUserId).then((reply) => {
          // Check late replies too. A conflict must not dismiss a timeout warning.
          if (!matchesPublicOffer(offer, reply)) throw new UnconfirmedSeatChange(timeout.message);
          return reply;
        });
        await Promise.race([request, stopWaiting]);
        if (!signal.aborted) navigate(`/game/${gameId}`);
      } catch (error: unknown) {
        if (signal.aborted) return;
        const notice = { message: extractErrorMessage(error, 'Failed to join game') };
        setJoinError(notice);
        refreshSeats(gameId);
        if (error === timeout && request) {
          // The first refresh can beat the server commit. Recover the seat even
          // without a socket, but never navigate or erase a newer error.
          void request.then(
            () => {
              if (!lobbyActive.current) return;
              setJoinError((current) => (current === notice ? null : current));
              refreshSeats(gameId);
            },
            (reason: unknown) => recheckLostReply(gameId, reason)
          );
        }
      } finally {
        stopWaitingForSeat?.();
        if (!signal.aborted) setIsJoining(false);
      }
    });
  };

  const handleSpectate = (gameId: string) => {
    // Spectate via the dedicated read-only spectator route so that backend
    // games treat this viewer as a spectator rather than a participant.
    navigate(`/spectate/${gameId}`);
  };

  const handleCancelGame = async (gameId: string, rediscover: boolean) => {
    // A render can lag the first click. Lock this room, leaving other rooms usable.
    const pending = leaveTimers.current;
    if (!lobbyActive.current || pending.has(gameId)) return;
    const notice = {
      message: 'Could not confirm you left the game. Check your games before trying again.',
    };
    const finish = () => {
      if (pending.get(gameId) !== timer) return false;
      clearTimeout(timer);
      pending.delete(gameId);
      setLeavingRooms(new Set(pending.keys()));
      return true;
    };
    const timer = setTimeout(() => {
      if (!finish()) return;
      setJoinError(notice);
      refreshSeats(gameId);
    }, SEAT_CONFIRMATION_MS);
    pending.set(gameId, timer);
    setLeavingRooms(new Set(pending.keys()));
    setJoinError(null);
    try {
      await gameApi.leaveGame(gameId, 'waiting', currentUserId);
      if (!lobbyActive.current) return;
      if (finish()) {
        removeGame(gameId);
        // Another player may have joined even a solo host's room, and the
        // open-seat notice can arrive before this reply. Read the new roster.
        if (rediscover) refreshSeats(gameId);
      } else {
        // After the deadline the seat may already have been reclaimed.
        setJoinError((current) => (current === notice ? null : current));
        refreshSeats(gameId);
      }
    } catch (error: unknown) {
      if (!finish()) {
        recheckLostReply(gameId, error);
        return;
      }
      setJoinError({ message: extractErrorMessage(error, 'Failed to leave game') });
      refreshSeats(gameId);
    }
  };

  const handleAIQuickPlay = async (option: AIQuickPlayOption) => {
    if (!beginLaunch()) return;
    await launch.run(async (signal) => {
      try {
        setIsSubmitting(true);
        setError(null);
        const aiCount = option.numPlayers - 1;
        // C2: option-level persona wins over the lobby-level selector when
        // the preset carries one. Otherwise fall back to the lobby-level
        // picker value (which itself is undefined when no persona chosen
        // or when the feature flag is off).
        const effectivePersona: PersonaId | undefined = option.personaId ?? selectedPersonaId;
        const payload: CreateGameRequest = {
          boardType: option.boardType,
          maxPlayers: option.numPlayers,
          isRated: false,
          isPrivate: false,
          timeControl: {
            type: 'rapid',
            initialTime: 600,
            increment: 15,
          },
          aiOpponents: {
            count: aiCount,
            difficulty: Array(aiCount).fill(option.difficulty),
            mode: 'service',
            // Broadcast the single selected persona to every AI seat.
            // Server tolerates undefined entries and undefined-length array.
            ...(effectivePersona && {
              personaIds: Array(aiCount).fill(effectivePersona),
            }),
          },
        };
        await prepareAIRequest(payload, signal);
        if (signal.aborted) return;
        const game = await gameApi.createGame(payload, currentUserId);
        if (!signal.aborted) navigate(`/game/${game.id}`);
      } catch (error: unknown) {
        if (!signal.aborted) creationFailed(error, 'Failed to start AI game');
      } finally {
        if (!signal.aborted) setIsSubmitting(false);
      }
    });
  };

  const handleFindMatch = () => {
    if (!beginLaunch()) return;
    const rawRating = user?.rating;
    const userRating =
      typeof rawRating === 'number' && Number.isFinite(rawRating) ? rawRating : 1200;
    const ratingRange = 200; // +/- 200 rating points

    joinQueue({
      boardType: matchmakingBoardType,
      ratingRange: {
        min: Math.max(0, userRating - ratingRange),
        max: userRating + ratingRange,
      },
      timeControl: {
        min: 300, // 5 minutes minimum
        max: 1800, // 30 minutes maximum
      },
    });
    setMatchCheck('offer');
    setShowFindMatchForm(false);
  };

  // Discovery currently lists waiting rooms. Personal games have their own
  // Resume links and must never be offered as public spectator results.
  const rooms = availableGames.filter((game) => {
    if (game.status === 'waiting') return true;
    if (personalRoomIds.has(game.id)) return false;
    if (game.status !== 'active' || game.allowSpectators !== true || checkingSeatIds.has(game.id))
      return false;
    const seats = roomSeats(game);
    return seats?.complete && Boolean(seats.hostId) && !seats.humanIds.includes(currentUserId);
  });
  const roomLabels = gameIdLabels(rooms);
  const hasLiveGames = rooms.some((game) => game.status === 'active');
  const filteredGames = filterGames(rooms, filters);
  const sortedGames = sortGames(filteredGames, sortBy);
  // Including games in progress broadens the results. It cannot exclude a room.
  const hasFilters =
    filters.boardType !== undefined ||
    filters.isRated !== undefined ||
    filters.playerCount !== undefined ||
    Boolean(filters.searchTerm?.trim());

  return (
    <div className="space-y-6 pt-2 pb-10">
      <header className="flex flex-col gap-4 lg:flex-row lg:justify-between lg:items-center">
        <div>
          <h1 className="mb-2 text-4xl leading-none font-extrabold break-words sm:text-5xl">
            Game Lobby
          </h1>
          <p className="text-base text-soft mt-1">Find and join games in real-time</p>
        </div>
        <div className="flex flex-col gap-2 lg:items-end">
          <p className="text-sm text-soft lg:text-right lg:max-w-md">
            New to RingRift? <span className="font-semibold text-ink">First game with hints</span>{' '}
            explains each step of an 8x8 game against an easy computer.
          </p>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:flex lg:flex-wrap lg:items-center lg:justify-end lg:gap-3">
            <Button
              type="button"
              size="lg"
              disabled={isSubmitting || isJoining}
              onClick={() => {
                setError(null);
                setShowCreateForm(!showCreateForm);
              }}
            >
              {showCreateForm ? '← Back to Lobby' : '+ Create Game'}
            </Button>
            <Button
              type="button"
              size="lg"
              variant="outline"
              onClick={() => setShowFindMatchForm(!showFindMatchForm)}
              disabled={launchDisabled}
            >
              {connectingToQueue ? 'Connecting…' : inQueue ? 'In Queue...' : 'Find Match'}
            </Button>
            <Button
              type="button"
              size="lg"
              variant="secondary"
              onClick={() => navigate('/sandbox?preset=learn-basics')}
              disabled={launchDisabled}
            >
              First game with hints
            </Button>
            <Button
              type="button"
              size="lg"
              variant="secondary"
              onClick={handleGuidedIntro}
              disabled={launchDisabled}
              data-testid="guided-intro-button"
            >
              Guided Intro vs AI (online level 2)
            </Button>
          </div>
        </div>
      </header>

      {/* Queue Status - shown when in matchmaking queue */}
      {(inQueue || matchFound) && (
        <QueueStatus
          inQueue={inQueue}
          estimatedWaitTime={estimatedWaitTime}
          queuePosition={queuePosition}
          searchCriteria={searchCriteria}
          matchFound={matchFound}
          onLeaveQueue={leaveQueue}
        />
      )}

      {/* Matchmaking error */}
      {matchmakingError && <InlineAlert variant="error">{matchmakingError}</InlineAlert>}
      {matchCheck && currentUserId && !launchDisabled && (
        <div className="flex flex-wrap items-center gap-2 text-sm text-soft">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={isCheckingActive}
            onClick={() => {
              setShowCreateForm(false);
              setMatchCheck(refreshActiveGames() ? 'requested' : 'signed-out');
            }}
          >
            Check my games
          </Button>
          <span role="status">
            {isCheckingActive && 'Checking for active games…'}
            {!isCheckingActive &&
              matchCheck === 'offer' &&
              !matchmakingError &&
              'A match can start just before you cancel.'}
            {matchCheck === 'signed-out' && 'Your sign-in changed. Sign in again to check.'}
            {!isCheckingActive &&
              matchCheck === 'requested' &&
              !activeIncomplete &&
              !showCreateForm &&
              (activeGames.length ? 'See Games in progress below.' : 'No active games found.')}
          </span>
        </div>
      )}

      {connectingToQueue && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-base text-ink">
          <p role="status">Waiting for matchmaking confirmation…</p>
          <Button type="button" variant="ghost" size="sm" onClick={leaveQueue}>
            Cancel search
          </Button>
        </div>
      )}
      {inQueue && !matchFound && (
        <p className="text-base text-ink">Cancel the search to start a different game.</p>
      )}
      {isJoining && <p role="status">Waiting for seat confirmation…</p>}
      {isSubmitting && (
        <p className="text-base text-emerald-200" role="status">
          {showCreateForm && !hasAI
            ? 'Creating game…'
            : 'Checking opponent availability and preparing your game…'}
        </p>
      )}
      {!showCreateForm && error && (
        <InlineAlert variant="error">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>{error.message}</span>
            {error.unconfirmed && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={isRefreshingGames || launchDisabled}
                onClick={() => {
                  if (hasFilters) setFilters({});
                  checkCreatedGame();
                }}
              >
                {hasFilters ? 'Clear filters and check for new game' : 'Check for new game'}
              </Button>
            )}
          </div>
        </InlineAlert>
      )}

      {/* Find Match Form */}
      {showFindMatchForm && !inQueue && (
        <section className="bg-raised rounded-2xl border-2 border-transparent p-6">
          <h2 className="text-2xl font-bold text-ink mb-4">Find a Match</h2>
          <p className="text-base text-ink mb-6">
            Find an opponent of similar skill for a rated game. Each player starts with 5 to 30
            minutes and no increment.
          </p>

          <div className="space-y-4">
            <div>
              <label
                htmlFor="matchmaking-board"
                className="block text-base font-medium mb-1 text-ink"
              >
                Board Type
              </label>
              <Select
                id="matchmaking-board"
                value={matchmakingBoardType}
                onChange={(e) => setMatchmakingBoardType(e.target.value as BoardType)}
              >
                <option value="square8">8x8 (compact)</option>
                <option value="square19">19x19 (full)</option>
                <option value="hex8">Hex 8 (small)</option>
                <option value="hexagonal">Hexagonal</option>
              </Select>
            </div>

            <div className="flex gap-3">
              <Button type="button" onClick={handleFindMatch} disabled={launchDisabled}>
                Start Searching
              </Button>
              <Button type="button" variant="secondary" onClick={() => setShowFindMatchForm(false)}>
                Cancel
              </Button>
            </div>
          </div>
        </section>
      )}

      {showCreateForm ? (
        <section className="bg-raised rounded-2xl border-2 border-transparent p-6">
          <h2 className="text-2xl font-bold text-ink mb-4">Create Backend Game</h2>
          <p className="text-base text-ink mb-6">
            Choose board size, time control, and optional AI opponents. This creates a server-side
            game.
          </p>

          <form onSubmit={handleSubmit} className="space-y-4">
            {error && <InlineAlert variant="error">{error.message}</InlineAlert>}

            <fieldset disabled={isSubmitting} className="min-w-0 space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label
                    htmlFor="create-boardType"
                    className="block text-base font-medium mb-1 text-ink"
                  >
                    Board type
                  </label>
                  <Select
                    id="create-boardType"
                    disabled={form.isCalibrationGame}
                    value={form.boardType}
                    onChange={(e) => handleChange('boardType', e.target.value as BoardType)}
                  >
                    <option value="square8">8x8 (compact) — Recommended for new players</option>
                    <option value="square19">19x19 (full)</option>
                    <option value="hex8">Hex 8 (small)</option>
                    <option value="hexagonal">Hexagonal</option>
                  </Select>
                </div>

                <div>
                  <label
                    htmlFor="create-maxPlayers"
                    className="block text-base font-medium mb-1 text-ink"
                  >
                    Max players
                  </label>
                  <Select
                    id="create-maxPlayers"
                    disabled={form.isCalibrationGame}
                    value={form.maxPlayers}
                    onChange={(e) => handleChange('maxPlayers', Number(e.target.value))}
                  >
                    {[2, 3, 4].map((n) => (
                      <option key={n} value={n}>
                        {n}
                      </option>
                    ))}
                  </Select>
                  <p className="mt-1 text-sm text-soft">
                    {form.maxPlayers === 2 && '2-player: Pure strategy, no politics'}
                    {form.maxPlayers === 3 && '3-player: Moderate politics, dynamic alliances'}
                    {form.maxPlayers === 4 && '4-player: High politics, kingmaking possible'}
                  </p>
                </div>

                <div>
                  <label
                    htmlFor="create-timeControlType"
                    className="block text-base font-medium mb-1 text-ink"
                  >
                    Time control
                  </label>
                  <div className="flex flex-wrap gap-2">
                    <Select
                      id="create-timeControlType"
                      value={form.timeControlType}
                      onChange={(e) =>
                        handleChange(
                          'timeControlType',
                          e.target.value as FormState['timeControlType']
                        )
                      }
                    >
                      <option value="blitz">Blitz</option>
                      <option value="rapid">Rapid</option>
                      <option value="classical">Classical</option>
                    </Select>
                    <input
                      type="number"
                      min={60}
                      max={7200}
                      inputMode="numeric"
                      className="w-28 px-3 py-2 rounded-lg bg-slate-900 border border-slate-600 text-base text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
                      value={form.initialTime}
                      onChange={(e) => handleChange('initialTime', Number(e.target.value))}
                      title="Initial time in seconds"
                      aria-label="Initial time (seconds)"
                    />
                    <input
                      type="number"
                      min={0}
                      max={60}
                      inputMode="numeric"
                      className="w-24 px-3 py-2 rounded-lg bg-slate-900 border border-slate-600 text-base text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
                      value={form.increment}
                      onChange={(e) => handleChange('increment', Number(e.target.value))}
                      title="Increment in seconds per move"
                      aria-label="Increment per move (seconds)"
                    />
                  </div>
                </div>

                <div className="flex flex-col justify-center gap-2">
                  <label className="inline-flex items-center text-base text-ink">
                    <input
                      type="checkbox"
                      className="mr-2 rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                      checked={!hasAI && form.isRated}
                      disabled={hasAI}
                      onChange={(e) => handleChange('isRated', e.target.checked)}
                    />
                    Rated game
                  </label>
                  <label className="inline-flex items-center text-base text-ink">
                    <input
                      type="checkbox"
                      className="mr-2 rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                      checked={form.isPrivate}
                      onChange={(e) => handleChange('isPrivate', e.target.checked)}
                    />
                    Private (not listed in public lobby)
                  </label>
                  {form.maxPlayers === 2 && (
                    <label
                      className="inline-flex items-center text-base text-ink"
                      title="Pie rule: After Player 1's first turn, Player 2 may swap sides"
                    >
                      <input
                        type="checkbox"
                        className="mr-2 rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                        checked={form.pieRuleEnabled}
                        onChange={(e) => handleChange('pieRuleEnabled', e.target.checked)}
                      />
                      Pie rule (swap sides)
                    </label>
                  )}
                </div>
              </div>

              {!form.isCalibrationGame && (
                <div className="mt-4 border-t border-slate-700 pt-4">
                  <RulesPicker
                    online
                    boardType={form.boardType}
                    numPlayers={form.maxPlayers}
                    value={form.rules}
                    onChange={({ classic, claim, leaveRing }) =>
                      handleChange('rules', {
                        ...(classic && { classic }),
                        ...(claim && { claim }),
                        ...(leaveRing === false && { leaveRing }),
                      })
                    }
                  />
                </div>
              )}

              <div className="mt-4 border-t border-slate-700 pt-4 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-base font-semibold text-ink">AI opponent</h3>
                  <button
                    type="button"
                    className="text-sm text-ink hover:text-emerald-300 underline underline-offset-2"
                    onClick={() => setShowDifficultyInfo(true)}
                  >
                    About difficulty levels
                  </button>
                </div>
                <div className="flex flex-col sm:flex-row sm:items-center gap-3 text-base">
                  <label className="inline-flex items-center gap-2 text-ink">
                    <input
                      type="checkbox"
                      className="rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                      checked={form.isCalibrationGame ? true : form.aiCount > 0}
                      disabled={form.isCalibrationGame}
                      onChange={(e) => handleChange('aiCount', e.target.checked ? 1 : 0)}
                    />
                    <span>Play vs AI</span>
                  </label>
                  <p className="text-sm text-soft">
                    {form.aiCount > 0 || form.isCalibrationGame
                      ? 'AI games are unrated. Higher levels may take longer to move.'
                      : 'Only human players will join.'}
                  </p>
                </div>
                <div className="flex flex-col sm:flex-row sm:items-center gap-3 text-base">
                  <label className="inline-flex items-center gap-2 text-ink">
                    <input
                      type="checkbox"
                      className="rounded border-slate-600 bg-slate-900 text-emerald-600 focus:ring-emerald-500"
                      checked={form.isCalibrationGame}
                      onChange={(e) => {
                        const enabled = e.target.checked;
                        handleChange('isCalibrationGame', enabled);
                        if (enabled) {
                          handleChange('boardType', 'square8' as BoardType);
                          handleChange('maxPlayers', 2);
                          handleChange('aiCount', 1);
                          handleChange('isRated', false);
                          if (!calibrationLevels.includes(form.aiDifficulty)) {
                            handleChange('aiDifficulty', 4);
                          }
                        }
                      }}
                    />
                    <span>Contribute to AI difficulty calibration (Square-8 vs AI)</span>
                  </label>
                  <p className="text-sm text-soft">
                    Calibration games are unrated, 2-player Square-8 vs AI at a canonical tier (D2,
                    D4, D6, or D8), with the classic rules.
                  </p>
                </div>
                {(form.aiCount > 0 || form.isCalibrationGame) && (
                  <LobbyLevelChoice
                    board={form.isCalibrationGame ? 'square8' : form.boardType}
                    players={form.isCalibrationGame ? 2 : form.maxPlayers}
                    rules={form.rules}
                    calibration={form.isCalibrationGame}
                    value={form.aiDifficulty}
                    onChange={(level) => handleChange('aiDifficulty', level)}
                  />
                )}
              </div>
            </fieldset>
            <div className="flex justify-end pt-2">
              <Button type="submit" size="sm" disabled={launchDisabled}>
                {isSubmitting ? 'Creating game…' : 'Create Game'}
              </Button>
            </div>
          </form>
          <Dialog
            isOpen={showDifficultyInfo}
            onClose={() => setShowDifficultyInfo(false)}
            labelledBy="difficulty-info-title"
            describedBy="difficulty-info-description"
            initialFocusRef={difficultyInfoCloseButtonRef}
            overlayClassName="z-40 items-center justify-center"
            backdropClassName="bg-slate-950/80"
            className="max-w-xl w-full mx-4 rounded-2xl bg-slate-900 border border-slate-700 p-4 space-y-3"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 id="difficulty-info-title" className="text-lg font-semibold text-ink">
                  About AI difficulty levels
                </h3>
                <p id="difficulty-info-description" className="text-sm text-ink">
                  Methods and model availability vary by board and player count. Tiers D2, D4, D6,
                  and D8 are the main anchors for voluntary two-player Square 8×8 calibration games.
                  Human ratings are still unknown.
                </p>
              </div>
              <button
                ref={difficultyInfoCloseButtonRef}
                type="button"
                onClick={() => setShowDifficultyInfo(false)}
                className="ml-2 text-soft hover:text-slate-100"
                aria-label="Close difficulty information"
              >
                ✕
              </button>
            </div>
            <div className="max-h-80 overflow-y-auto mt-2 space-y-2">
              {DIFFICULTY_DESCRIPTORS.map((descriptor) => (
                <div
                  key={descriptor.id}
                  className="p-2 rounded-2xl border-2 border-transparent bg-raised text-sm text-ink"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="font-semibold text-ink">
                      {descriptor.name} <span className="text-soft">(D{descriptor.id})</span>
                    </div>
                    <span className="text-sm text-soft">{descriptor.recommendedAudience}</span>
                  </div>
                  <p className="mt-1 text-ink">{descriptor.detailedDescription}</p>
                </div>
              ))}
              <div className="pt-2 border-t border-slate-700 text-sm text-soft">
                Experimental tiers D9–D10 may take longer per decision. A higher number does not
                guarantee a stronger opponent.
              </div>
            </div>
          </Dialog>
        </section>
      ) : (
        <div className="space-y-6">
          {(updatesPaused || activeIncomplete || roomsIncomplete) && (
            <InlineAlert variant="warning">
              <div
                ref={warningRef}
                tabIndex={-1}
                className="flex flex-wrap items-center justify-between gap-2"
              >
                <div>
                  {updatesPaused && <p>Live updates are paused. Refresh to check for changes.</p>}
                  {activeIncomplete && <p>Your games in progress may be out of date.</p>}
                  {roomsIncomplete && <p>Some waiting rooms may be missing.</p>}
                </div>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  ref={recoveryRef(LIST_REFRESH)}
                  disabled={isRefreshingGames}
                  onClick={(event) => {
                    focusTarget.current =
                      event.currentTarget === document.activeElement ? LIST_REFRESH : null;
                    void fetchAvailableGames();
                  }}
                >
                  Refresh games
                </Button>
              </div>
            </InlineAlert>
          )}
          {activeGames.length > 0 && (
            <section aria-labelledby="active-heading" className="rounded-xl bg-ground p-4">
              <h2 id="active-heading" className="text-lg font-semibold text-ink">
                Games in progress
              </h2>
              <ul className="mt-1 max-h-64 divide-y divide-slate-700 overflow-y-auto">
                {activeGames.map((game, index) => (
                  <li
                    key={game.id}
                    ref={roomFocus(game.id).titleRef}
                    tabIndex={-1}
                    className="flex flex-wrap items-center justify-between gap-2 py-3"
                  >
                    <div id={resumeId + '-' + index} className="min-w-0 text-base text-ink">
                      {boardNames[game.boardType]} · {game.playerCount} players · {game.moveCount}{' '}
                      actions
                      <div className="text-sm text-soft">
                        {ratedLabel(game.isRated)} · {formatCreatedAt(game.createdAt)} ·{' '}
                        <span title={game.id} className="font-mono [overflow-wrap:anywhere]">
                          Game ID {resumeLabels.get(game.id)}
                        </span>
                      </div>
                    </div>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      aria-describedby={resumeId + '-' + index}
                      ref={recoveryRef(game.id)}
                      onClick={() => navigate('/game/' + game.id)}
                    >
                      Resume game
                    </Button>
                  </li>
                ))}
              </ul>
            </section>
          )}
          {/* AI Quick Play Panel */}
          <AIQuickPlayPanel onStartGame={handleAIQuickPlay} isLoading={launchDisabled} />

          {/* C2 persona selector — renders nothing when
              VITE_RINGRIFT_PERSONAS_ENABLED is off. Sits between the
              quick-play grid and the multiplayer games section so
              players can pick a personality before firing off a game. */}
          {personasFeatureEnabled() && (
            <div className="rounded-lg border border-gray-700 bg-gray-900/30 p-4">
              <AIPersonaPicker
                value={selectedPersonaId}
                onChange={setSelectedPersonaId}
                disabled={isSubmitting}
              />
            </div>
          )}

          {/* Multiplayer Games Section */}
          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* Filters Sidebar */}
            <div className="lg:col-span-1">
              <LobbyFilters
                filters={filters}
                hasLiveGames={hasLiveGames}
                onFilterChange={setFilters}
              />
            </div>

            {/* Games List */}
            <div className="lg:col-span-3">
              <h2 ref={listHeading} tabIndex={-1} className="text-2xl font-bold text-ink mb-4">
                Open Games (Multiplayer)
              </h2>
              <div className="flex justify-between items-center mb-4">
                <div className="text-soft text-base">
                  {isLoadingGames
                    ? 'Loading games…'
                    : `${filteredGames.length} game${filteredGames.length === 1 ? '' : 's'} ${roomsIncomplete || publicLimit ? 'shown' : 'available'}`}
                </div>
                <SortControls sortBy={sortBy} onSortChange={setSortBy} />
              </div>

              {publicLimit && (
                <p className="mb-4 text-soft text-base">
                  Search covers the newest {publicLimit} public games and your waiting rooms. For an
                  older game, ask the host for an invite link.
                </p>
              )}

              {joinError && (
                <InlineAlert variant="error" className="mb-4">
                  {joinError.message}
                </InlineAlert>
              )}

              {isLoadingGames ? (
                <div className="flex justify-center py-16">
                  <LoadingSpinner size="lg" />
                </div>
              ) : sortedGames.length === 0 ? (
                !roomsIncomplete && (
                  <EmptyLobby
                    limited={Boolean(publicLimit)}
                    hasFilters={hasFilters}
                    onClearFilters={() => setFilters({})}
                    onCreate={() => {
                      setError(null);
                      setShowCreateForm(true);
                    }}
                  />
                )
              ) : (
                <div className="space-y-3">
                  {sortedGames.map((game) => (
                    <GameCard
                      key={game.id}
                      game={game}
                      idLabel={roomLabels.get(game.id) ?? game.id}
                      personal={personalRoomIds.has(game.id)}
                      roomFocus={roomFocus}
                      checkingSeats={checkingSeatIds.has(game.id)}
                      onJoin={handleJoinGame}
                      joinDisabled={launchDisabled}
                      onSpectate={handleSpectate}
                      onReturn={(id) => navigate('/game/' + id)}
                      onCancel={handleCancelGame}
                      recoveryRef={cardRecoveryRef(game.id)}
                      onRefresh={(event) => {
                        focusTarget.current =
                          event.currentTarget === document.activeElement ? game.id : null;
                        refreshSeats(game.id);
                      }}
                      leaving={leavingRooms.has(game.id)}
                      currentUserId={currentUserId}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
