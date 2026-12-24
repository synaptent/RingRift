/**
 * Field names or constraint name behind a Prisma P2002, as a string list.
 * Classic engine: `meta.target` (array of fields, or a constraint name).
 * Driver adapters (PrismaPg): `meta.driverAdapterError.cause.constraint` is
 * `{ fields: [...] }` or `{ index: '<constraint name>' }`, and there is no target.
 * Returns [] when the meta has none of these shapes.
 */
export function p2002Target(meta: unknown): string[] {
  const m = meta as
    | {
        target?: unknown;
        driverAdapterError?: { cause?: { constraint?: { fields?: unknown; index?: unknown } } };
      }
    | null
    | undefined;
  const rawTarget = m?.target;
  if (Array.isArray(rawTarget)) return rawTarget.map(String);
  if (rawTarget) return [String(rawTarget)];
  const constraint = m?.driverAdapterError?.cause?.constraint;
  if (Array.isArray(constraint?.fields)) return constraint.fields.map(String);
  if (typeof constraint?.index === 'string') return [constraint.index];
  return [];
}
