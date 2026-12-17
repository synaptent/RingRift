/**
 * Python replay DBs, puzzle schema v1 and FastAPI's GameState store the top
 * ring last. TypeScript stores it first. Convert exactly once at a known
 * boundary. Testing the controller is ambiguous for e.g. [1, 1, 2, 1].
 */
export function reverseStackOrder<T extends { rings: number[] }>(
  stacks: Record<string, T>
): Record<string, T> {
  return Object.fromEntries(
    Object.entries(stacks).map(([key, stack]) => [
      key,
      { ...stack, rings: [...stack.rings].reverse() },
    ])
  );
}
