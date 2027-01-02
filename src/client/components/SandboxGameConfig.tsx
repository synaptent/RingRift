import React, { useEffect, useId, useState } from 'react';
import clsx from 'clsx';
import { LocalConfig, LocalPlayerType } from '../contexts/SandboxContext';
import { guided, guidedRules, type QuickStartPreset } from '../config/quickStartPresets';
import { useOfferedLevels } from '../hooks/useOfferedLevels';
import type { OfferedLevel } from '../utils/aiLevels';
import { AILevelAvailability } from './AILevelAvailability';
import { BOARD_CHOICES, BoardPicker } from './BoardPicker';
import { UnfinishedGameCard } from './UnfinishedGameCard';
import type { UnfinishedGameOffer } from '../hooks/useUnfinishedGame';
import { RulesPicker, rulesName } from './RulesPicker';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { GuestReplays } from './GuestReplays';
import { NotationImportButton } from './NotationImportDialog';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import { Button } from './ui/Button';
import { InlineAlert } from './ui/InlineAlert';
import { Select } from './ui/Select';

export interface SandboxTimeControl {
  initialTimeMs: number;
  incrementMs: number;
}

export interface SandboxGameConfigProps {
  config: LocalConfig;
  onConfigChange: (partial: Partial<LocalConfig>) => void;
  onPlayerTypeChange: (index: number, type: LocalPlayerType) => void;
  onAIDifficultyChange: (index: number, difficulty: number) => void;

  clockEnabled: boolean;
  onClockEnabledChange: (enabled: boolean) => void;
  timeControl: SandboxTimeControl;
  onResetPlayerTimes: () => void;

  onStartGame: () => void;
  onQuickStartPreset: (preset: QuickStartPreset) => void;
  onShowScenarioPicker: () => void;
  onShowSelfPlayBrowser: () => void;
  onImportScenario?: (scenario: LoadableScenario) => void;
  /** A local game that was left before it ended. */
  unfinished?: UnfinishedGameOffer;
  onShowIntro: (lesson: QuickStartPreset) => void;

  isBeginnerMode: boolean;
  onModeChange: (mode: 'beginner' | 'debug') => void;
  developerToolsEnabled: boolean;
  isLoggedIn: boolean;

  backendSandboxError: string | null;
}

const SEAT_LABELS: Record<LocalPlayerType, string> = { human: 'Person', ai: 'Computer' };

function LevelPicker({
  label = 'Computer’s level',
  levels,
  value,
  onChange,
}: {
  label?: string;
  levels: readonly OfferedLevel[];
  value: number;
  onChange: (level: number) => void;
}) {
  const name = useId();
  const level = levels.find(({ id }) => id === value);
  return (
    <fieldset className="@container min-w-0">
      <legend className="mb-3 font-display text-xl font-bold">{label}</legend>
      <div
        className={clsx(
          'grid grid-cols-4 gap-2 @min-[11rem]:grid-cols-5',
          levels.length > 10 ? 'sm:@min-[17rem]:grid-cols-7' : 'sm:@min-[24rem]:grid-cols-10'
        )}
      >
        {levels.map(({ id, name: title }) => (
          <label
            key={id}
            className="choice flex min-h-12 items-center justify-center font-display text-lg font-bold"
          >
            <input
              type="radio"
              name={name}
              value={id}
              checked={value === id}
              onChange={() => onChange(id)}
              aria-label={`Level ${id}, ${title}`}
              className="sr-only"
            />
            {id}
          </label>
        ))}
      </div>
      {level && (
        <p className="mt-3 text-soft" aria-live="polite">
          <b className="text-ink">{level.name}.</b> {level.shortDescription}
        </p>
      )}
    </fieldset>
  );
}

/**
 * The screen before a game in this browser: who plays, on which board, against
 * which computer level. Everything else sits under "More options".
 */
export const SandboxGameConfig: React.FC<SandboxGameConfigProps> = ({
  config,
  onConfigChange,
  onPlayerTypeChange,
  onAIDifficultyChange,
  clockEnabled,
  onClockEnabledChange,
  timeControl,
  onResetPlayerTimes,
  onStartGame,
  onQuickStartPreset,
  onShowScenarioPicker,
  onShowSelfPlayBrowser,
  onImportScenario,
  unfinished,
  onShowIntro,
  isBeginnerMode,
  onModeChange,
  developerToolsEnabled,
  isLoggedIn,
  backendSandboxError,
}) => {
  const [showMore, setShowMore] = useState(false);
  const moreId = useId();
  const opponentName = useId();

  const { levels, loaded } = useOfferedLevels(config.boardType, config.numPlayers, config.rules);
  useEffect(() => {
    if (!loaded) return;
    config.aiDifficulties.forEach((level, i) => {
      if (level > levels.length) onAIDifficultyChange(i, levels.length);
    });
  }, [loaded, levels.length, config.aiDifficulties, onAIDifficultyChange]);

  const seats = config.playerTypes.slice(0, config.numPlayers);
  const aiSeats = seats.flatMap((type, i) => (type === 'ai' ? [i] : []));
  const opponent = ({ 'human,ai': 'computer', 'human,human': 'friend', 'ai,ai': 'watch' } as const)[
    seats.join()
  ];
  const watching = aiSeats.length === seats.length;

  const setSeats = (numPlayers: number, types: LocalPlayerType[]) =>
    onConfigChange({
      numPlayers,
      playerTypes: config.playerTypes.map((type, i) => types[i] ?? type),
    });
  const setAllSeats = (type: LocalPlayerType) =>
    setSeats(config.numPlayers, Array(config.numPlayers).fill(type));

  const minutes = Math.round(timeControl.initialTimeMs / 60000);
  const seconds = Math.round(timeControl.incrementMs / 1000);
  const board = BOARD_CHOICES.find(({ value }) => value === config.boardType);
  const lesson = guided('practice', config.boardType, config.numPlayers);
  const lessonRules = guidedRules(lesson, config.rules);
  const { pointsTarget } = rulesForNewGame(config.boardType, config.numPlayers, lessonRules);
  const lessonSummary = [
    board?.name,
    `${config.numPlayers} players`,
    rulesName(config.boardType, config.numPlayers, lessonRules),
    pointsTarget && `${pointsTarget} points win`,
  ]
    .filter(Boolean)
    .join(', ');

  const summary = [
    board?.name,
    rulesName(config.boardType, config.numPlayers, config.rules),
    opponent === 'friend'
      ? 'two people'
      : opponent === 'computer'
        ? `level ${config.aiDifficulties[1]}`
        : opponent === 'watch'
          ? `level ${config.aiDifficulties[0]} against level ${config.aiDifficulties[1]}`
          : `${config.numPlayers} players`,
    watching ? null : clockEnabled ? `${minutes} minutes each` : 'no clock',
  ]
    .filter(Boolean)
    .join(', ');

  return (
    <div className="@container mx-auto max-w-5xl space-y-8 sm:pb-6">
      <h1 tabIndex={-1} className="text-4xl leading-none font-extrabold sm:text-5xl">
        Start a game
      </h1>

      {backendSandboxError && <InlineAlert variant="error">{backendSandboxError}</InlineAlert>}

      {unfinished?.game && (
        <UnfinishedGameCard game={unfinished.game} onContinue={unfinished.continueGame} />
      )}

      <section className="flex flex-wrap items-center justify-between gap-x-8 gap-y-4 rounded-2xl bg-wood p-5 text-on-wood sm:p-6">
        <div>
          <h2 className="text-2xl font-bold">First game?</h2>
          <p className="max-w-[46ch]">
            Each step is explained as you reach it. The computer, called Best of two, thinks of two
            turns and plays the better one. This game: {lessonSummary}.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          <Button type="button" data-game-start="" onClick={() => onQuickStartPreset(lesson)}>
            Start the guided game
          </Button>
          <button
            type="button"
            onClick={() => onShowIntro(lesson)}
            className="min-h-11 font-bold underline underline-offset-4"
          >
            See the rules first
          </button>
        </div>
      </section>

      <fieldset className="@container min-w-0">
        <legend className="mb-3 font-display text-xl font-bold">Who is playing?</legend>
        <div className="grid gap-3 sm:@min-[28rem]:grid-cols-3">
          {(
            [
              [
                'computer',
                'You and the computer',
                `Pick a level from 1 to ${levels.length}.`,
                ['human', 'ai'],
              ],
              [
                'friend',
                'You and a friend',
                'Pass this device across after each turn.',
                ['human', 'human'],
              ],
              ['watch', 'Two computers', 'Watch them play each other.', ['ai', 'ai']],
            ] as [string, string, string, LocalPlayerType[]][]
          ).map(([value, title, note, types]) => (
            <label key={value} className="choice block px-4 py-3 wrap-anywhere">
              <input
                type="radio"
                name={opponentName}
                value={value}
                checked={opponent === value}
                onChange={() => setSeats(2, types)}
                className="sr-only"
              />
              <span className="block text-lg font-bold">{title}</span>
              <span className="block text-soft">{note}</span>
            </label>
          ))}
        </div>
        {!opponent && (
          <p className="mt-3 text-soft">
            You have set up {config.numPlayers} players under More options.
          </p>
        )}
      </fieldset>

      {opponent === 'computer' && (
        <LevelPicker
          levels={levels}
          value={config.aiDifficulties[1]}
          onChange={(level) => onAIDifficultyChange(1, level)}
        />
      )}
      {opponent === 'watch' &&
        ['First computer’s level', 'Second computer’s level'].map((label, seat) => (
          <LevelPicker
            key={label}
            label={label}
            levels={levels}
            value={config.aiDifficulties[seat]}
            onChange={(level) => onAIDifficultyChange(seat, level)}
          />
        ))}

      <BoardPicker
        value={config.boardType}
        onChange={(boardType) => onConfigChange({ boardType })}
      />

      {/* The computers are never timed. */}
      {!watching && (
        <label className="flex min-h-11 cursor-pointer items-start gap-3">
          <input
            type="checkbox"
            aria-label="Use a clock"
            checked={clockEnabled}
            onChange={(e) => {
              onClockEnabledChange(e.target.checked);
              if (e.target.checked) onResetPlayerTimes();
            }}
            className="mt-0.5 h-6 w-6 shrink-0"
          />
          <span>
            <span className="block font-display text-xl leading-7 font-bold">Use a clock</span>
            <span className="text-soft">
              {minutes} minutes for each person, and {seconds} seconds back after every turn. The
              computer isn’t timed.
            </span>
          </span>
        </label>
      )}

      <div>
        <button
          type="button"
          aria-expanded={showMore}
          aria-controls={moreId}
          onClick={() => setShowMore(!showMore)}
          className="inline-flex min-h-11 items-center gap-2 text-lg font-bold"
        >
          <span
            aria-hidden="true"
            className={clsx('inline-block transition-transform', showMore && 'rotate-90')}
          >
            ▸
          </span>
          {showMore ? 'Fewer options' : 'More options'}
        </button>

        {showMore && (
          <div id={moreId} className="mt-4 space-y-7 rounded-2xl bg-raised p-4 sm:p-6">
            <section className="space-y-3">
              <h2 className="text-xl font-bold">Players</h2>
              <div className="flex flex-wrap gap-2">
                {[2, 3, 4].map((count) => (
                  <Button
                    key={count}
                    type="button"
                    size="sm"
                    variant={config.numPlayers === count ? 'primary' : 'secondary'}
                    aria-pressed={config.numPlayers === count}
                    onClick={() => onConfigChange({ numPlayers: count })}
                  >
                    {count} players
                  </Button>
                ))}
              </div>
              <ul className="space-y-2">
                {seats.map((type, i) => (
                  <li
                    key={i}
                    role="group"
                    aria-label={`Player ${i + 1}`}
                    className="flex flex-wrap items-center gap-x-4 gap-y-2"
                  >
                    <span className="flex w-24 items-center gap-2 font-bold">
                      <span
                        aria-hidden="true"
                        className={clsx(
                          'h-4 w-4 rounded-full shadow-[0_0_0_2px_var(--color-rim)]',
                          ['bg-p1', 'bg-p2', 'bg-p3', 'bg-p4'][i]
                        )}
                      />
                      Player {i + 1}
                    </span>
                    <span className="flex flex-wrap gap-2 wrap-anywhere">
                      {(['human', 'ai'] as const).map((candidate) => (
                        <Button
                          key={candidate}
                          type="button"
                          size="sm"
                          variant={type === candidate ? 'primary' : 'secondary'}
                          aria-pressed={type === candidate}
                          onClick={() => onPlayerTypeChange(i, candidate)}
                        >
                          {SEAT_LABELS[candidate]}
                        </Button>
                      ))}
                    </span>
                    {type === 'ai' && (
                      <Select
                        aria-label={`Player ${i + 1} level`}
                        value={config.aiDifficulties[i]}
                        onChange={(e) => onAIDifficultyChange(i, Number(e.target.value))}
                        className="max-w-56"
                      >
                        {levels.map((level) => (
                          <option key={level.id} value={level.id}>
                            {level.id}, {level.name}
                          </option>
                        ))}
                      </Select>
                    )}
                  </li>
                ))}
              </ul>
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => setAllSeats('human')}
                >
                  All people
                </Button>
                <Button type="button" size="sm" variant="outline" onClick={() => setAllSeats('ai')}>
                  All computers
                </Button>
              </div>
              {aiSeats.length > 0 && (
                <AILevelAvailability board={config.boardType} players={config.numPlayers} />
              )}
            </section>

            <RulesPicker
              boardType={config.boardType}
              numPlayers={config.numPlayers}
              value={config.rules}
              onChange={(rules) => onConfigChange({ rules })}
            />

            <section className="space-y-3">
              <h2 className="text-xl font-bold">Study a position</h2>
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={onShowScenarioPicker}
                onKeyDown={preventHeldEnter}
              >
                Browse saved positions
              </Button>
              <label className="flex min-h-11 cursor-pointer items-center gap-3">
                <input
                  type="checkbox"
                  checked={!isBeginnerMode}
                  onChange={(e) => onModeChange(e.target.checked ? 'debug' : 'beginner')}
                  className="h-5 w-5 shrink-0"
                />
                Show analysis tools during the game
              </label>
              {!isBeginnerMode && developerToolsEnabled && (
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={onShowSelfPlayBrowser}
                  onKeyDown={preventHeldEnter}
                >
                  Browse self-play games
                </Button>
              )}
            </section>
          </div>
        )}
      </div>

      {/* Keep Start in reach on phones unless enlarged text needs the full width for the summary. */}
      <div className="sticky bottom-0 z-30 flex items-center gap-4 border-t border-line bg-ground px-4 pt-3 pb-[max(1rem,env(safe-area-inset-bottom))] @min-[18rem]:max-sm:-mx-4 @max-[18rem]:static @max-[18rem]:flex-col @max-[18rem]:items-stretch @max-[18rem]:border-0 @max-[18rem]:px-0 sm:static sm:border-0 sm:p-0">
        <Button
          type="button"
          size="lg"
          data-game-start=""
          onClick={onStartGame}
          className="shrink-0 sm:order-first"
        >
          Start game
        </Button>
        <p className="min-w-0 text-sm text-soft sm:text-base">{summary}</p>
      </div>

      <div className="space-y-2 text-sm text-soft">
        <p>
          {isLoggedIn
            ? 'With auto-save on, recordings of local games may sync to the server.'
            : 'Guest games with auto-save enabled are stored on this device.'}{' '}
          {isLoggedIn &&
            (clockEnabled
              ? 'With a person in the first seat and computers in the others, we try to save this game to your account.'
              : 'Untimed games run on a local board.')}
        </p>
        {!isLoggedIn && <GuestReplays />}
        {onImportScenario && <NotationImportButton onImportScenario={onImportScenario} />}
      </div>
    </div>
  );
};
