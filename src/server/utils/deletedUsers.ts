/**
 * Placeholder username prefix for deleted users.
 * Used to identify anonymized accounts in game history displays.
 */
export const DELETED_USER_PREFIX = 'DeletedPlayer_';

/**
 * Display name shown in UI for deleted/anonymized users.
 */
export const DELETED_USER_DISPLAY_NAME = 'Deleted Player';

/**
 * Check if a username represents a deleted/anonymized user.
 */
export function isDeletedUserUsername(username: string): boolean {
  return username.startsWith(DELETED_USER_PREFIX);
}

/**
 * Get a user-friendly display name, showing "Deleted Player" for anonymized users.
 * @param username The username to format
 * @returns The display-friendly name
 */
export function getDisplayUsername(username: string | null | undefined): string {
  if (!username) {
    return DELETED_USER_DISPLAY_NAME;
  }
  if (isDeletedUserUsername(username)) {
    return DELETED_USER_DISPLAY_NAME;
  }
  return username;
}

type Named = { username: string } | null;

/**
 * A player as sent to clients: a deleted account is called "Deleted Player". The id
 * stays, so two deleted players in one game are still different players.
 */
export function withDisplayName<P extends Named>(player: P): P {
  return player?.username ? { ...player, username: getDisplayUsername(player.username) } : player;
}

/** The same for all four seats of a saved game. */
export function withDisplayNames<
  T extends { player1: Named; player2: Named; player3: Named; player4: Named },
>(game: T): T {
  return {
    ...game,
    player1: withDisplayName(game.player1),
    player2: withDisplayName(game.player2),
    player3: withDisplayName(game.player3),
    player4: withDisplayName(game.player4),
  };
}
