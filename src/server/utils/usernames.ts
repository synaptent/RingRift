/**
 * Prisma filter for a username that ignores capital letters. Prisma compares with
 * ILIKE here, where `_` stands for any character, so it is escaped.
 */
export const usernameIgnoringCase = (username: string) => ({
  equals: username.replace(/[\\%_]/g, '\\$&'),
  mode: 'insensitive' as const,
});
