/** @jest-environment jsdom */
import { useState } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import type { RulesChoice } from '../../../src/shared/engine/standardRules';
import type { BoardType } from '../../../src/shared/types/game';
import { LobbyLevelChoice } from '../../../src/client/components/LobbyLevelChoice';
import { SandboxGameConfig } from '../../../src/client/components/SandboxGameConfig';
import type { LocalConfig } from '../../../src/client/contexts/SandboxContext';

const rules = {
  scoring: 'multiplier',
  pointsTarget: 48,
  ringsPerPlayer: 24,
  territoryClaim: 'keep-a-stack',
};
const tiers = Array.from({ length: 13 }, (_, i) => ({
  board_type: 'square8',
  num_players: 2,
  difficulty: i + 1,
  availability: 'available',
  ai_type: 'easy',
  ...(i > 0 && { rules, artifacts: { new_ladder: { player: i === 12 ? 'best_first' : 'half' } } }),
}));

/** The ladder with 13 levels was measured with these rules. */
const STARTER: RulesChoice = { leaveRing: false };

const original = global.fetch;
beforeEach(() => {
  // Cast: only `ok` and `json` are read.
  global.fetch = jest.fn(async () => ({ ok: true, json: async () => ({ tiers }) })) as jest.Mock;
});
afterEach(() => {
  global.fetch = original;
});

function Lobby({ board = 'square8', choice }: { board?: BoardType; choice?: RulesChoice }) {
  const [level, setLevel] = useState(5);
  return (
    <LobbyLevelChoice
      board={board}
      players={2}
      rules={choice}
      calibration={false}
      value={level}
      onChange={setLevel}
    />
  );
}
const options = () => screen.getByLabelText('AI difficulty').querySelectorAll('option').length;

test('the lobby offers 13 levels and goes back to the tenth for rules without them', async () => {
  const { rerender } = render(<Lobby choice={STARTER} />);
  expect(options()).toBe(10);
  expect(await screen.findByRole('option', { name: 'Max Challenge (D13)' })).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('AI difficulty'), { target: { value: '13' } });
  expect(screen.getByLabelText('AI difficulty')).toHaveValue('13');
  const classic = { classic: true };
  rerender(<Lobby choice={classic} />);
  expect(options()).toBe(10);
  expect(screen.getByLabelText('AI difficulty')).toHaveValue('10');
});

test('the lobby keeps ten levels on a board whose ladder has ten', () => {
  render(<Lobby board="square19" />);
  expect(options()).toBe(10);
});

function Setup() {
  const [config, setConfig] = useState<LocalConfig>({
    numPlayers: 2,
    boardType: 'square8',
    playerTypes: ['human', 'ai', 'ai', 'ai'],
    aiDifficulties: [4, 4, 4, 4],
    rules: STARTER,
  });
  const nothing = jest.fn();
  return (
    <MemoryRouter>
      <SandboxGameConfig
        config={config}
        onConfigChange={(partial) => setConfig((prev) => ({ ...prev, ...partial }))}
        onPlayerTypeChange={nothing}
        onAIDifficultyChange={(seat, level) =>
          setConfig((prev) => ({
            ...prev,
            aiDifficulties: prev.aiDifficulties.map((old, i) => (i === seat ? level : old)),
          }))
        }
        clockEnabled={false}
        onClockEnabledChange={nothing}
        timeControl={{ initialTimeMs: 600000, incrementMs: 0 }}
        onResetPlayerTimes={nothing}
        onStartGame={nothing}
        onQuickStartPreset={nothing}
        onShowScenarioPicker={nothing}
        onShowSelfPlayBrowser={nothing}
        onShowIntro={nothing}
        isBeginnerMode
        onModeChange={nothing}
        developerToolsEnabled={false}
        isLoggedIn={false}
        backendSandboxError={null}
      />
    </MemoryRouter>
  );
}

test('the page before a local game offers 13 levels, and ten after a change of board', async () => {
  render(<Setup />);
  expect(screen.getByText('Pick a level from 1 to 10.')).toBeInTheDocument();
  fireEvent.click(await screen.findByRole('radio', { name: 'Level 13, Max Challenge' }));
  expect(screen.getByText('Pick a level from 1 to 13.')).toBeInTheDocument();
  expect(screen.getByRole('radio', { name: 'Level 13, Max Challenge' })).toBeChecked();
  fireEvent.click(screen.getByRole('radio', { name: /Large square/ }));
  expect(screen.queryByRole('radio', { name: /^Level 13/ })).not.toBeInTheDocument();
  expect(screen.getByRole('radio', { name: /^Level 10,/ })).toBeChecked();
});
