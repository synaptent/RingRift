import { useId } from 'react';
import type { BoardType } from '../../shared/types/game';
import { getEffectiveRingsPerPlayer } from '../../shared/engine/rulesConfig';
import {
  canJoinEdges,
  rulesForNewGame,
  standardClaim,
  type RulesChoice,
} from '../../shared/engine/standardRules';

type RulesId = 'standard' | 'other-claim' | 'classic';

const rulesId = ({ classic, claim }: RulesChoice, boardType: BoardType): RulesId =>
  classic ? 'classic' : claim && claim !== standardClaim(boardType) ? 'other-claim' : 'standard';

/** The board's other claim rule: "Sudden death" where a stack must normally be left. */
const otherClaim = (boardType: BoardType) =>
  standardClaim(boardType) === 'keep-a-stack'
    ? ({
        claim: 'last-stack',
        name: 'Sudden death',
        note: 'Your last stack may pay for a claim, so one turn can win from nowhere.',
      } as const)
    : ({
        claim: 'keep-a-stack',
        name: 'Keep a stack',
        note: 'You may claim territory only if you still control a stack afterwards.',
      } as const);

/** A short name for rules that are not the standard ones. */
export function rulesName(
  boardType: BoardType,
  numPlayers: number,
  choice: RulesChoice = {}
): string | null {
  const id = rulesId(choice, boardType);
  const names = [
    id === 'classic' ? 'classic rules' : null,
    id === 'other-claim' ? otherClaim(boardType).name.toLowerCase() : null,
    id !== 'classic' && choice.edges && canJoinEdges(boardType, numPlayers) ? 'joined edges' : null,
  ].filter(Boolean);
  return names.length ? names.join(', ') : null;
}

function Choices<T extends string>({
  title,
  value,
  choices,
  onChange,
}: {
  title: string;
  value: T;
  choices: readonly { id: T; name: string; note: string }[];
  onChange: (id: T) => void;
}) {
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">{title}</legend>
      <div className="grid gap-3 sm:grid-cols-3">
        {choices.map((choice) => (
          <label key={choice.id} className="choice block px-4 py-3">
            <input
              type="radio"
              name={name}
              value={choice.id}
              checked={value === choice.id}
              onChange={() => onChange(choice.id)}
              className="sr-only"
            />
            <span className="block text-lg font-bold">{choice.name}</span>
            <span className="block text-soft">{choice.note}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** The board's standard rules, or one of the other offered rules. */
export function RulesPicker({
  boardType,
  numPlayers,
  value = {},
  online = false,
  onChange,
}: {
  boardType: BoardType;
  numPlayers: number;
  value?: RulesChoice | undefined;
  /** Online games do not have joined edges. */
  online?: boolean;
  onChange: (rules: RulesChoice) => void;
}) {
  const other = otherClaim(boardType);
  const id = rulesId(value, boardType);
  const rules = rulesForNewGame(boardType, numPlayers, value);
  const joinable = !online && canJoinEdges(boardType, numPlayers);
  const edges = joinable ? value.edges : undefined;
  return (
    <div className="space-y-6">
      <Choices<RulesId>
        title="Rules"
        value={id}
        choices={[
          { id: 'standard', name: 'Standard', note: 'The game as the rules page explains it.' },
          { id: 'other-claim', name: other.name, note: other.note },
          { id: 'classic', name: 'Classic', note: 'The earlier rules: rings you take out win.' },
        ]}
        onChange={(next) =>
          onChange(
            next === 'classic'
              ? { classic: true }
              : { edges, ...(next === 'other-claim' && { claim: other.claim }) }
          )
        }
      />
      {joinable && id !== 'classic' && (
        <Choices
          title="Board edges"
          value={edges ?? 'normal'}
          choices={[
            { id: 'normal', name: 'Normal', note: 'The board ends at its edges.' },
            { id: 'sides', name: 'Joined sides', note: 'Left meets right, top meets bottom.' },
            {
              id: 'corners',
              name: 'Joined sides and corners',
              note: 'The same, and territory also connects over corners.',
            },
          ]}
          onChange={(next) => onChange({ ...value, edges: next === 'normal' ? undefined : next })}
        />
      )}
      <ul className="list-disc space-y-1 pl-5" aria-live="polite">
        <li>Each player has {getEffectiveRingsPerPlayer(boardType, rules)} rings.</li>
        {rules.scoring && (
          <li>
            Points for a turn are the rings you took out times the stacks you control when it ends.{' '}
            {rules.pointsTarget} points win.
          </li>
        )}
        {rules.territoryClaim && (
          <li>You may claim territory only if you still control a stack after paying.</li>
        )}
        {rules.boardEdges && (
          <>
            <li>
              Moves, jumps, lines and territory go over the edges. A move goes at most 7 spaces.
              Long jump chains can go around the board more than once.
            </li>
            <li className="text-soft">
              These games stay on this device: the computer opponent is the simple one, and they are
              not saved.
            </li>
          </>
        )}
      </ul>
    </div>
  );
}
