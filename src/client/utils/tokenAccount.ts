/** The account an access token names, or undefined when it cannot be read. The server checks the token itself. */
export function tokenAccount(token: string): string | undefined {
  try {
    const payload = token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/');
    const { userId } = JSON.parse(atob(payload)) as { userId?: unknown };
    return typeof userId === 'string' ? userId : undefined;
  } catch {
    return undefined;
  }
}
