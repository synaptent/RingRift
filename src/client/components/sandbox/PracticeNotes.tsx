import type { RulesOptions } from '../../../shared/types/game';
import { CLASSIC_POSITION_NOTE, usesClassicRules } from '../../sandbox/scenarioRules';
import type { LoadedScenario } from '../../hooks/useSandboxScenarios';

/** What a practice position is about, shown above the tools beside the board. */
export function PracticeNotes({
  practice,
  name,
  state,
}: {
  practice: LoadedScenario | null;
  name: string | undefined;
  state: { rulesOptions?: RulesOptions | undefined } | null;
}) {
  if (!practice?.rulesSnippet) {
    return name ? (
      <p className="pb-3 text-soft [overflow-wrap:anywhere] lg:hidden">Scenario: {name}</p>
    ) : null;
  }
  return (
    <section className="grid gap-1.5 pb-3">
      <h2 className="text-xl">Scenario: {practice.name}</h2>
      {state && usesClassicRules(state) && <p>{CLASSIC_POSITION_NOTE}</p>}
      {practice.description && <p>{practice.description}</p>}
      <p className="text-soft">{practice.rulesSnippet}</p>
    </section>
  );
}
