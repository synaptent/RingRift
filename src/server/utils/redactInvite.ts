/**
 * Invitation links are sufficient to take a private seat. Keep only the
 * route shape in diagnostics, including the client URL in Referer headers.
 */
// Match literal or single percent-encoded ASCII letters for "invite" and "join"
// as well as repeated slashes before the invite code (e.g. "/%69nvite/CODE" or
// "/invite//CODE"), using a single leading "/" to avoid O(n^2) backtracking on
// long slash runs while leaving any preceding slashes intact.
const INVITE_SEGMENT =
  '(?:i|%69|%49)(?:n|%6e|%4e)(?:v|%76|%56)(?:i|%69|%49)(?:t|%74|%54)(?:e|%65|%45)';
const JOIN_SEGMENT = '(?:j|%6a|%4a)(?:o|%6f|%4f)(?:i|%69|%49)(?:n|%6e|%4e)';
const INVITE_PATH_PATTERN = new RegExp(
  `/(${INVITE_SEGMENT}|${JOIN_SEGMENT})(/+)([^/?#\\s]+)`,
  'gi'
);

export function redactInvitePath(value: string): string {
  return value.replace(INVITE_PATH_PATTERN, '/$1$2:code');
}
