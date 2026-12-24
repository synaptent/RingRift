/**
 * Placeholder username prefix for deleted users.
 * Used to identify anonymized accounts in game history displays.
 */
export const DELETED_USER_PREFIX = 'DeletedPlayer_';

const DELETED_EMAIL_PREFIX = 'deleted+';
const DELETED_EMAIL_DOMAIN = '@example.invalid';

/** Matches accounts whose email address was already replaced by `deletedAccountData`. */
export const REPLACED_EMAIL = {
  startsWith: DELETED_EMAIL_PREFIX,
  endsWith: DELETED_EMAIL_DOMAIN,
};

/**
 * What changes in the user record when an account is deleted, besides `deletedAt`.
 * The placeholders free the email address and the username, which are unique, for
 * a new account. The id stays, so finished games keep their players.
 *
 * The username ends in the last eight characters of the id, not the first: ids are
 * Prisma cuid values whose first characters are a millisecond timestamp, so accounts
 * created within a few tens of milliseconds share them.
 */
export function deletedAccountData(userId: string) {
  return {
    isActive: false,
    tokenVersion: { increment: 1 },
    verificationToken: null,
    verificationTokenExpires: null,
    passwordResetToken: null,
    passwordResetExpires: null,
    email: `${DELETED_EMAIL_PREFIX}${userId}${DELETED_EMAIL_DOMAIN}`,
    username: `${DELETED_USER_PREFIX}${userId.slice(-8)}`,
  };
}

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

/**
 * Accounts deleted since the server started. A game that was loaded before that
 * still holds the name its player had then.
 */
const deletedSinceStart = new Set<string>();

/** Call this once the deletion is stored in the database. */
export function rememberDeletedUser(userId: string): void {
  deletedSinceStart.add(userId);
}

type Named = { id?: string; username: string } | null;

/**
 * A player as sent to clients: a deleted account is called "Deleted Player". The id
 * stays, so two deleted players in one game are still different players.
 */
export function withDisplayName<P extends Named>(player: P): P {
  if (!player?.username) return player;
  const deleted = player.id !== undefined && deletedSinceStart.has(player.id);
  const username = deleted ? DELETED_USER_DISPLAY_NAME : getDisplayUsername(player.username);
  return { ...player, username };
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
