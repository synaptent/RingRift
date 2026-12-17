// The protected routes and invitation page store only a local pathname.
// Keep that path when switching forms, without copying any other form state.
export function authDestination(state: unknown): string {
  if (!state || typeof state !== 'object' || !('from' in state)) return '/';
  const path = state.from;
  if (
    typeof path !== 'string' ||
    !path.startsWith('/') ||
    path.startsWith('//') ||
    /[\\?#\s]/.test(path)
  )
    return '/';
  return path;
}
