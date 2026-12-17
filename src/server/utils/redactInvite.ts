/**
 * Invitation links are sufficient to take a private seat. Keep only the
 * route shape in diagnostics, including the client URL in Referer headers.
 */
export function redactInvitePath(value: string): string {
  return value.replace(/\/(invite|join)\/[^/?#\s]+/gi, '/$1/:code');
}
