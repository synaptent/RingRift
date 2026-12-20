import { CATEGORY_LABELS, DIFFICULTY_LABELS, type ScenarioMetadata } from './scenarioTypes';

function hasLabel<K extends string>(labels: Record<K, string>, value: unknown): value is K {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(labels, value);
}

export function scenarioTags(tags: unknown): string[] {
  return Array.isArray(tags) ? tags.filter((tag): tag is string => typeof tag === 'string') : [];
}

type DisplayFields = Pick<ScenarioMetadata, 'description' | 'tags' | 'category' | 'difficulty'>;

/** Files enter the picker directly, before any read from local storage. */
export function scenarioDisplayMetadata(fields: {
  [K in keyof DisplayFields]?: unknown;
}): DisplayFields {
  return {
    description: typeof fields.description === 'string' ? fields.description : '',
    tags: scenarioTags(fields.tags),
    category: hasLabel(CATEGORY_LABELS, fields.category) ? fields.category : 'custom',
    difficulty: hasLabel(DIFFICULTY_LABELS, fields.difficulty) ? fields.difficulty : undefined,
  };
}
