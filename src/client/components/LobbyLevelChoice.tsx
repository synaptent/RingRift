import { useEffect } from 'react';
import type { RulesChoice } from '../../shared/engine/standardRules';
import type { BoardType } from '../../shared/types/game';
import { useOfferedLevels } from '../hooks/useOfferedLevels';
import { calibrationLevels } from '../utils/difficultyUx';
import { AILevelAvailability } from './AILevelAvailability';
import { Select } from './ui/Select';

interface LobbyLevelChoiceProps {
  board: BoardType;
  players: number;
  rules: RulesChoice | undefined;
  /** Calibration games use only the levels being measured. */
  calibration: boolean;
  value: number;
  onChange: (level: number) => void;
}

/** The computer's level in the lobby's form for a new game. */
export function LobbyLevelChoice({
  board,
  players,
  rules,
  calibration,
  value,
  onChange,
}: LobbyLevelChoiceProps) {
  const { levels, loaded } = useOfferedLevels(board, players, rules);
  useEffect(() => {
    if (loaded && value > levels.length) onChange(levels.length);
  }, [loaded, levels.length, value, onChange]);
  const chosen = levels.find(({ id }) => id === value);

  return (
    <div className="space-y-2">
      <div>
        <label htmlFor="create-aiDifficulty" className="block text-base font-medium mb-1 text-ink">
          AI difficulty
        </label>
        <Select
          id="create-aiDifficulty"
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        >
          {levels
            .filter(({ id }) => !calibration || calibrationLevels.includes(id))
            .map(({ id, name }) => (
              <option key={id} value={id}>
                {name} (D{id})
              </option>
            ))}
        </Select>
      </div>
      <AILevelAvailability board={board} players={players} calibration={calibration} />
      {chosen && (
        <div className="text-sm text-ink space-y-1">
          <div className="font-semibold text-ink">
            {chosen.name} <span className="text-soft">(D{chosen.id})</span>
          </div>
          <p>{chosen.shortDescription}</p>
          {chosen.recommendedAudience && <p className="text-soft">{chosen.recommendedAudience}</p>}
        </div>
      )}
    </div>
  );
}
