import { useId } from 'react';
import { BOARD_CONFIGS, type BoardType } from '../../shared/types/game';
import { computeTerritoryVictoryMinimum } from '../../shared/engine/core';
import { getEffectiveRingsPerPlayer } from '../../shared/engine/rulesConfig';
import { getClientEnv } from '../utils/clientEnv';
import {
  canJoinEdges,
  claimsNeedOneOwner,
  DEFAULT_LEVEL,
  hasLevels,
  rulesForNewGame,
  type RulesChoice,
  type RulesLevel,
} from '../../shared/engine/standardRules';

/**
 * Rules that are decided but not yet in use are offered only on the practice board of a local copy
 * that was built or started with VITE_TRIAL_RULES=1.
 */
const offersTrialRules = (): boolean => getClientEnv().VITE_TRIAL_RULES === '1';

type RulesId = RulesLevel | 'standard' | 'starter' | 'sudden-death' | 'classic';

interface Option<T extends string> {
  id: T;
  name: string;
  note: string;
}

const LEVELS: readonly Option<RulesId>[] = [
  { id: 'simple', name: 'Simple', note: 'A stack that moves or jumps always leaves a marker.' },
  { id: 'skilled', name: 'Skilled', note: 'A stack that jumps may leave a ring instead.' },
  {
    id: 'expert',
    name: 'Expert',
    note: 'A stack that moves or jumps may leave a ring, and a leader by far is easier to catch.',
  },
];

const SETS: readonly Option<RulesId>[] = [
  { id: 'standard', name: 'Standard', note: 'The game as the rules page explains it.' },
  {
    id: 'sudden-death',
    name: 'Sudden death',
    note: 'Your last stack may pay for a claim, so one turn can win from nowhere.',
  },
];

const STARTER: Option<RulesId> = {
  id: 'starter',
  name: 'Starter',
  note: 'A simpler game: a stack that moves always leaves a marker.',
};

const CLASSIC: Option<RulesId> = {
  id: 'classic',
  name: 'Classic',
  note: 'The earlier rules: rings you take out win.',
};

/** The starter rules are a choice only on joined sides. `edges` is undefined where they do not exist. */
const rulesId = (
  boardType: BoardType,
  { classic, level, claim, edges, leaveRing }: RulesChoice
): RulesId => {
  if (classic) return 'classic';
  if (!edges && hasLevels(boardType)) return level ?? DEFAULT_LEVEL;
  if (claim === 'last-stack') return 'sudden-death';
  return edges === 'sides' && leaveRing === false ? 'starter' : 'standard';
};

/** A short name for the chosen rules, or null for the only standard ones of a board. */
export function rulesName(
  boardType: BoardType,
  numPlayers: number,
  choice: RulesChoice = {}
): string | null {
  const edges = canJoinEdges(boardType, numPlayers) ? choice.edges : undefined;
  const id = rulesId(boardType, { ...choice, edges });
  const rules = rulesForNewGame(boardType, numPlayers, choice);
  const names = [
    id === 'standard' ? null : id === 'sudden-death' ? 'sudden death' : `${id} rules`,
    id !== 'classic' && edges ? 'joined edges' : null,
    id === 'classic' || !!rules.claimStacks === claimsNeedOneOwner(boardType, numPlayers)
      ? null
      : rules.claimStacks
        ? 'stricter claims'
        : 'looser claims',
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
  choices: readonly Option<T>[];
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

/** One of the rulesets that new games on this board have. */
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
  const id = rulesId(boardType, { ...value, edges });
  const levels = !edges && hasLevels(boardType);
  const starter = edges === 'sides' ? [STARTER] : [];
  const spaces = BOARD_CONFIGS[boardType].totalSpaces;
  const land = computeTerritoryVictoryMinimum(spaces, numPlayers, rules);
  return (
    <div className="space-y-6">
      <Choices<RulesId>
        title="Rules"
        value={id}
        choices={levels ? [...LEVELS, CLASSIC] : [...SETS, ...starter, CLASSIC]}
        onChange={(next) =>
          onChange(
            next === 'classic'
              ? { classic: true }
              : {
                  edges,
                  claimStacks: value.claimStacks,
                  ...(LEVELS.some((level) => level.id === next) && { level: next as RulesLevel }),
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
      {!online && numPlayers > 2 && id !== 'classic' && offersTrialRules() && (
        <fieldset className="min-w-0">
          <legend className="mb-3 font-display text-xl font-bold">New rules to try</legend>
          <label className="flex min-h-11 cursor-pointer items-center gap-3">
            <input
              type="checkbox"
              checked={!!rules.claimStacks}
              onChange={({ target: { checked } }) => {
                const usual = claimsNeedOneOwner(boardType, numPlayers);
                onChange({ ...value, claimStacks: checked === usual ? undefined : checked });
              }}
              className="h-5 w-5 shrink-0"
            />
            Claims: stacks of one player at most
          </label>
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
        <li>
          {rules.landTarget
            ? `${land} spaces win, whatever the others hold.`
            : `${land} spaces win if you hold more than ${numPlayers > 2 ? 'all others together' : 'the other player'}.`}
        </li>
        {rules.territoryClaim === 'keep-a-stack' && (
          <li>You may claim territory only if you still control a stack after paying.</li>
        )}
        {rules.territoryClaim && rules.territoryClaim !== 'keep-a-stack' && (
          <li>
            Your last stack may pay for a claim. If you controlled no stack when your turn began,
            you may claim nothing that turn, except after sliding a marker to recover.
          </li>
        )}
        {rules.territoryClaim === 'any-when-ahead' && (
          <li>
            While a player is far ahead, that limit is off and every player may claim. Far ahead
            means more than half the points that win and more than twice the points of anyone else
            when the turn begins.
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
        {rules.recovery && (
          <li>
            Recovery: you may slide a marker to bring back a buried ring{' '}
            {rules.recovery === 'no-placement'
              ? 'when you control no stack and cannot place a ring.'
              : rules.recovery === 'empty-hand'
                ? 'when you have no rings left to place, also with stacks, or when you control no stack and cannot place a ring.'
                : 'when you control no stack, or when you have no rings left to place, also with stacks.'}
          </li>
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
