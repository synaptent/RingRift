import { useId } from 'react';
import { BOARD_CONFIGS, type BoardType } from '../../shared/types/game';
import { computeTerritoryVictoryMinimum } from '../../shared/engine/core';
import { getEffectiveRingsPerPlayer } from '../../shared/engine/rulesConfig';
import { getClientEnv } from '../utils/clientEnv';
import {
  canJoinEdges,
  canLeaveRings,
  claimsNeedOneOwner,
  rulesForNewGame,
  type RulesChoice,
} from '../../shared/engine/standardRules';

/**
 * Rules that are decided but not yet in use are offered only on the practice board of a local copy
 * that was built or started with VITE_TRIAL_RULES=1.
 */
const offersTrialRules = (): boolean => getClientEnv().VITE_TRIAL_RULES === '1';

type RulesId = 'standard' | 'starter' | 'sudden-death' | 'classic';

/** The starter rules are a choice only where the standard game lets a stack leave a ring. */
const rulesId = (
  boardType: BoardType,
  numPlayers: number,
  { classic, claim, edges, leaveRing }: RulesChoice
): RulesId => {
  if (classic) return 'classic';
  if (claim === 'last-stack') return 'sudden-death';
  return leaveRing === false && canLeaveRings(boardType, numPlayers, edges)
    ? 'starter'
    : 'standard';
};

/** A short name for rules that are not the standard ones. */
export function rulesName(
  boardType: BoardType,
  numPlayers: number,
  choice: RulesChoice = {}
): string | null {
  const id = rulesId(boardType, numPlayers, choice);
  const rules = rulesForNewGame(boardType, numPlayers, choice);
  const usual = rulesForNewGame(boardType, numPlayers, { ...choice, realMoves: undefined });
  const names = [
    id === 'classic' ? 'classic rules' : null,
    id === 'starter' ? 'starter rules' : null,
    id === 'sudden-death' ? 'sudden death' : null,
    id !== 'classic' && choice.edges && canJoinEdges(boardType, numPlayers) ? 'joined edges' : null,
    id === 'classic' || !!rules.claimStacks === claimsNeedOneOwner(boardType, numPlayers)
      ? null
      : rules.claimStacks
        ? 'stricter claims'
        : 'looser claims',
    !!rules.realMoves === !!usual.realMoves
      ? null
      : rules.realMoves
        ? 'real moves only'
        : 'a lost ring is a real move',
    id === 'sudden-death' && rules.leaveRing ? 'stacks may leave a ring' : null,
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
    <fieldset className="@container min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">{title}</legend>
      <div
        className={`grid gap-3 ${choices.length === 4 ? 'sm:@min-[30rem]:grid-cols-2' : 'sm:@min-[30rem]:grid-cols-3'}`}
      >
        {choices.map((choice) => (
          <label
            key={choice.id}
            className="choice block px-4 py-3 wrap-anywhere @max-[8rem]:px-1.5"
          >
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
  const rules = rulesForNewGame(boardType, numPlayers, value);
  const joinable = !online && canJoinEdges(boardType, numPlayers);
  const edges = joinable ? value.edges : undefined;
  const id = rulesId(boardType, numPlayers, { ...value, edges });
  const trials = [
    numPlayers > 2
      ? (['claimStacks', 'Claims: stacks of one player at most'] as const)
      : (['realMoves', 'A lost single ring is no real move'] as const),
  ] as const;
  return (
    <div className="space-y-6">
      <Choices<RulesId>
        title="Rules"
        value={id}
        choices={[
          { id: 'standard', name: 'Standard', note: 'The game as the rules page explains it.' },
          ...(canLeaveRings(boardType, numPlayers, edges)
            ? ([
                {
                  id: 'starter',
                  name: 'Starter',
                  note: 'A simpler game: a stack that moves always leaves a marker.',
                },
              ] as const)
            : []),
          {
            id: 'sudden-death',
            name: 'Sudden death',
            note: 'Your last stack may pay for a claim, so one turn can win from nowhere.',
          },
          { id: 'classic', name: 'Classic', note: 'The earlier rules: rings you take out win.' },
        ]}
        onChange={(next) =>
          onChange(
            next === 'classic'
              ? { classic: true }
              : {
                  edges,
                  claimStacks: value.claimStacks,
                  realMoves: value.realMoves,
                  ...(next === 'starter' && { leaveRing: false }),
                  ...(next === 'sudden-death' && { claim: 'last-stack' }),
                }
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
      {!online && id !== 'classic' && offersTrialRules() && (
        <fieldset className="min-w-0">
          <legend className="mb-3 font-display text-xl font-bold">New rules to try</legend>
          {trials.map(([key, name]) => (
            <label key={key} className="flex min-h-11 cursor-pointer items-center gap-3">
              <input
                type="checkbox"
                checked={!!rules[key]}
                onChange={(e) => {
                  const { checked } = e.target;
                  const usual = !!rulesForNewGame(boardType, numPlayers, {
                    ...value,
                    [key]: undefined,
                  })[key];
                  onChange({ ...value, [key]: checked === usual ? undefined : checked });
                }}
                className="h-5 w-5 shrink-0"
              />
              {name}
            </label>
          ))}
        </fieldset>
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
        {rules.landTarget && (
          <li>
            {computeTerritoryVictoryMinimum(
              BOARD_CONFIGS[boardType].totalSpaces,
              numPlayers,
              rules
            )}{' '}
            spaces win, whatever the others hold.
          </li>
        )}
        {rules.claimStacks && (
          <li>You may claim an area only if at most one player has stacks in it.</li>
        )}
        {rules.realMoves && (
          <>
            <li>
              Placing one ring and losing it on a marker is no real move, unless you also make a
              line or claim an area. The ring still counts for points.
            </li>
            <li>
              A full round without a real move ends the game, and the most territory wins. A lost
              ring counts for this only if its player had no real move.
            </li>
            <li>If only you make real moves for 3 rounds, you win.</li>
          </>
        )}
        {rules.leaveRing && (
          <>
            <li>
              When a stack of two or more rings{' '}
              {rules.leaveRing === 'jumps' ? 'jumps' : 'moves or jumps'}, it may leave its top or
              its bottom ring on the space instead of a marker. That ring is a stack of its own, for
              the player of its colour.
            </li>
            <li>
              If your stack then has another player&apos;s ring on top, it is theirs, and you cannot
              jump on.
            </li>
            {(rules.leftRings || rules.boardEdges) && (
              <li>A ring you have just left cannot be jumped again in the same turn.</li>
            )}
            <li>
              To choose, press your stack again before you press where it goes. If that adds a ring,
              hold down on the stack instead. Or hold Shift for the top ring, Option or Alt for the
              bottom ring.
            </li>
          </>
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
