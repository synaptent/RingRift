import { useId } from 'react';
import { SQUARE8_MODES, type Square8ModeId } from '../../shared/engine/square8Modes';

const TEXT: Record<Square8ModeId, { name: string; note: string }> = {
  points: { name: 'Points', note: 'Trial rules. Keeping several stacks pays.' },
  wrap: { name: 'Points, joined edges', note: 'The same, on a board without edges.' },
};

/** Normal rules or one of the optional ones, for two players on the small square board. */
export function RulesModePicker({
  value,
  onChange,
}: {
  value: Square8ModeId | undefined;
  onChange: (mode: Square8ModeId | undefined) => void;
}) {
  const name = useId();
  const rules = SQUARE8_MODES.find(({ id }) => id === value)?.rulesOptions;
  const choices = [
    { id: undefined, name: 'Normal rules', note: 'The game as the rules page explains it.' },
    ...SQUARE8_MODES.map(({ id }) => ({ id, ...TEXT[id] })),
  ];
  return (
    <fieldset className="min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">Rules</legend>
      <div className="grid gap-3 sm:grid-cols-3">
        {choices.map((choice) => (
          <label key={choice.name} className="choice block px-4 py-3">
            <input
              type="radio"
              name={name}
              value={choice.id ?? 'normal'}
              checked={value === choice.id}
              onChange={() => onChange(choice.id)}
              className="sr-only"
            />
            <span className="block text-lg font-bold">{choice.name}</span>
            <span className="block text-soft">{choice.note}</span>
          </label>
        ))}
      </div>
      {rules && (
        <ul className="mt-3 list-disc space-y-1 pl-5" aria-live="polite">
          <li>
            Points for a turn are the rings you took out times the stacks you control when it ends.{' '}
            {rules.pointsTarget} points win.
          </li>
          <li>Each player has {rules.ringsPerPlayer} rings.</li>
          {rules.boardEdges && (
            <li>
              Left joins right and top joins bottom, for moves, jumps, lines and territory. A move
              goes at most 7 spaces.
              {rules.territoryJoins && ' Territory also connects over corners.'}
            </li>
          )}
          <li>
            You may claim territory only if you still control a stack after paying for it. More than
            half the board still wins at once.
          </li>
          <li className="text-soft">
            The computer opponent was not made for these rules, and these games are not saved.
          </li>
        </ul>
      )}
    </fieldset>
  );
}
