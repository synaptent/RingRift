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

/** The account that requests from this browser are sent for, if any. */
export function storedAccount(): string | undefined {
  try {
    return tokenAccount(localStorage.getItem('token') ?? '');
  } catch {
    return undefined;
  }
}
