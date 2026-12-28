import { AILevelAvailability } from './AILevelAvailability';
import React, { useState } from 'react';
import { BoardType } from '../../shared/types/game';
import { AIQuickPlayOption, getOptionsForConfig, DifficultyTier } from '../config/aiQuickPlay';

interface AIQuickPlayPanelProps {
  onStartGame: (option: AIQuickPlayOption) => void;
  isLoading: boolean;
}

const BOARD_OPTIONS: { value: BoardType; label: string; subtitle: string }[] = [
  { value: 'square8', label: 'Sq 8×8', subtitle: 'Compact' },
  { value: 'hex8', label: 'Hex 8', subtitle: 'Small hex' },
  { value: 'square19', label: 'Sq 19×19', subtitle: 'Classic' },
  { value: 'hexagonal', label: 'Hex 24', subtitle: 'Full Hex' },
];

function DifficultyCard({
  option,
  onClick,
  disabled,
}: {
  option: AIQuickPlayOption;
  onClick: () => void;
  disabled: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="min-w-0 rounded-xl border-2 border-line bg-ground p-3 text-left break-words hover:border-accent disabled:cursor-not-allowed disabled:opacity-50 sm:p-4"
    >
      <span className="block font-display text-lg font-bold">{option.displayName}</span>
      <span className="block text-soft">D{option.difficulty}</span>
      <span className="mt-1 block text-soft">{option.description}</span>
    </button>
  );
}

export function AIQuickPlayPanel({ onStartGame, isLoading }: AIQuickPlayPanelProps) {
  const [selectedBoard, setSelectedBoard] = useState<BoardType>('square8');
  const [selectedPlayers, setSelectedPlayers] = useState<number>(2);

  const filteredOptions = getOptionsForConfig(selectedBoard, selectedPlayers);

  // Sort options by difficulty tier order
  const tierOrder: DifficultyTier[] = ['easy', 'medium', 'hard', 'expert'];
  const sortedOptions = [...filteredOptions].sort(
    (a, b) => tierOrder.indexOf(a.difficultyTier) - tierOrder.indexOf(b.difficultyTier)
  );

  return (
    <div className="rounded-2xl bg-raised p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
        <h2 className="flex items-center gap-3 text-2xl font-bold text-ink">
          Play vs AI
          <span className="font-sans text-base font-normal text-soft">Unrated</span>
        </h2>
        <p className="text-soft">Choose a level to check availability.</p>
      </div>

      {/* Board selector - card grid */}
      <div className="mb-4">
        <p className="mb-2 font-display font-bold">Board</p>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {BOARD_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => setSelectedBoard(opt.value)}
              disabled={isLoading}
              aria-pressed={selectedBoard === opt.value}
              className={`rounded-xl border-2 bg-ground p-3 text-left ${
                selectedBoard === opt.value
                  ? 'border-accent'
                  : 'border-transparent hover:border-line'
              }`}
            >
              <p className="font-display font-bold">{opt.label}</p>
              <p className="text-soft">{opt.subtitle}</p>
            </button>
          ))}
        </div>
      </div>

      {/* Player count selector - pill buttons */}
      <div className="mb-6">
        <p className="mb-2 font-display font-bold">Players</p>
        <div className="flex flex-wrap gap-2">
          {[2, 3, 4].map((count) => (
            <button
              key={count}
              type="button"
              onClick={() => setSelectedPlayers(count)}
              disabled={isLoading}
              aria-pressed={selectedPlayers === count}
              className={`min-h-11 rounded-xl border-2 bg-ground px-4 font-display font-bold ${
                selectedPlayers === count ? 'border-accent' : 'border-transparent hover:border-line'
              }`}
            >
              1v{count - 1} AI
            </button>
          ))}
        </div>
      </div>

      {/* Difficulty cards */}
      <div className="mb-2">
        <p className="mb-2 font-display font-bold">Difficulty</p>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 sm:gap-3">
        {sortedOptions.map((option) => (
          <DifficultyCard
            key={option.id}
            option={option}
            onClick={() => onStartGame(option)}
            disabled={isLoading}
          />
        ))}
      </div>

      <AILevelAvailability board={selectedBoard} players={selectedPlayers} />
      <p className="mt-4 text-soft">
        AI games are unrated. Actual strength varies by board and player count.
      </p>
    </div>
  );
}

export type { AIQuickPlayOption };
