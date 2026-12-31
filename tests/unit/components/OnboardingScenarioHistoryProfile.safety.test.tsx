/**
 * Safety & correctness regression tests for:
 * - src/client/components/OnboardingModal.tsx
 * - src/client/components/ScenarioPickerModal.tsx
 * - src/client/components/GameHistoryPanel.tsx
 * - src/client/pages/ProfilePage.tsx
 *
 * @jest-environment jsdom
 */

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { OnboardingModal } from '../../../src/client/components/OnboardingModal';
import { ScenarioPickerModal } from '../../../src/client/components/ScenarioPickerModal';
import { GameHistoryPanel } from '../../../src/client/components/GameHistoryPanel';
import ProfilePage from '../../../src/client/pages/ProfilePage';
import { authApi, gameApi, userApi } from '../../../src/client/services/api';
import * as scenarioLoader from '../../../src/client/sandbox/scenarioLoader';

jest.mock('../../../src/client/services/api', () => ({
  authApi: {
    getProfile: jest.fn(),
    updateProfile: jest.fn(),
  },
  gameApi: {
    getGameHistory: jest.fn(),
    getGameDetails: jest.fn(),
    getUserGames: jest.fn(),
  },
  userApi: {
    getStats: jest.fn(),
  },
}));

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: { id: 'u1', username: 'Alice', email: 'alice@example.com', role: 'USER' },
    isLoading: false,
  }),
}));

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => {
  const actual = jest.requireActual('../../../src/client/utils/rulesUxTelemetry');
  return {
    ...actual,
    logHelpOpenEvent: jest.fn().mockResolvedValue(undefined),
    sendRulesUxEvent: jest.fn().mockResolvedValue(undefined),
  };
});

describe('OnboardingModal safety regressions', () => {
  it('does not hijack Enter key when focus is on a button (prevents double-advancing or overriding Skip/Back)', () => {
    const onClose = jest.fn();
    const onStartTutorial = jest.fn();
    render(<OnboardingModal isOpen={true} onClose={onClose} onStartTutorial={onStartTutorial} />);

    // Step 0 is WelcomeStep. Pressing Enter on Skip button must NOT advance to Step 1!
    const skipButton = screen.getByRole('button', { name: /skip introduction/i });
    fireEvent.keyDown(skipButton, { key: 'Enter' });

    // Still on WelcomeStep (not How a turn goes)
    expect(screen.queryByText('How a turn goes')).not.toBeInTheDocument();
  });

  it('ignores modified ArrowRight/ArrowLeft shortcuts (e.g. Alt+ArrowRight / Meta+ArrowLeft)', () => {
    render(<OnboardingModal isOpen={true} onClose={jest.fn()} onStartTutorial={jest.fn()} />);

    fireEvent.keyDown(window, { key: 'ArrowRight', altKey: true });
    fireEvent.keyDown(window, { key: 'ArrowRight', metaKey: true });
    expect(screen.queryByText('How a turn goes')).not.toBeInTheDocument();
    expect(screen.queryByText('Three ways to win')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /^back$/i })).toBeDisabled();
  });
});

describe('ScenarioPickerModal safety regressions', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('handles custom scenarios with missing tags and Object.prototype category/difficulty keys without crashing', async () => {
    jest.spyOn(scenarioLoader, 'loadCuratedScenarios').mockResolvedValue([]);
    jest.spyOn(scenarioLoader, 'loadVectorScenarios').mockResolvedValue([]);
    jest.spyOn(scenarioLoader, 'loadCustomScenarios').mockReturnValue([
      {
        id: 'custom-bad',
        name: 'Malformed Custom',
        source: 'custom',
        createdAt: 'not-a-valid-timestamp',
        description: 'Missing tags array and prototype category',
        category: 'toString' as never,
        difficulty: 'toString' as never,
        boardType: 'square8',
        playerCount: 2,
        tags: undefined as never,
        state: {} as never,
      },
    ]);

    render(
      <ScenarioPickerModal
        isOpen={true}
        onClose={jest.fn()}
        onSelectScenario={jest.fn()}
        developerToolsEnabled={true}
      />
    );

    const myTab = await screen.findByRole('button', { name: /my scenarios/i });
    expect(() => fireEvent.click(myTab)).not.toThrow();
    expect(await screen.findByText('Malformed Custom')).toBeInTheDocument();
    expect(screen.getByText('Device save 1')).toBeInTheDocument();
    expect(screen.getAllByText('toString').length).toBeGreaterThanOrEqual(2);
  });
});

describe('GameHistoryPanel safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('does not render "Invalid Date" for unparseable move timestamps', async () => {
    const history = Promise.resolve({
      gameId: 'g1',
      totalMoves: 1,
      moves: [
        {
          moveNumber: 1,
          playerId: 'p1',
          playerName: 'Alice',
          moveType: 'place_ring',
          moveData: { to: { x: 1, y: 1 } },
          timestamp: 'not-a-valid-timestamp',
        },
      ],
    });
    jest.mocked(gameApi.getGameHistory).mockReturnValue(history);

    const { container } = render(<GameHistoryPanel gameId="g1" defaultCollapsed={false} />);

    // Let React commit the move before checking its timestamp.
    await act(async () => {
      await history;
    });
    expect(screen.getByText('Alice')).toBeInTheDocument();
    expect(screen.getByText('—')).toBeInTheDocument();
    expect(container.textContent).not.toContain('Invalid Date');
  });
});

describe('ProfilePage safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('handles invalid createdAt, clamps corrupt win rate, and blocks duplicate concurrent profile saves', async () => {
    let resolveSave!: (value: unknown) => void;
    (authApi.getProfile as jest.Mock).mockResolvedValue({
      id: 'u1',
      username: 'Alice',
      email: 'alice@example.com',
      role: 'USER',
      rating: 1500,
      gamesPlayed: 10,
      gamesWon: 14, // corrupt > gamesPlayed
      createdAt: 'not-a-date',
    });
    (userApi.getStats as jest.Mock).mockResolvedValue({ stats: { ratingHistory: [] } });
    (gameApi.getUserGames as jest.Mock).mockResolvedValue({
      games: [],
      pagination: { total: 0, limit: 100, offset: 0, hasMore: false },
    });
    (authApi.updateProfile as jest.Mock).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveSave = resolve;
        })
    );

    const { container } = render(
      <MemoryRouter>
        <ProfilePage />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText('Alice')).toBeInTheDocument();
    });

    expect(container.textContent).not.toContain('Invalid Date');
    expect(container.textContent).not.toContain('140%');

    fireEvent.click(screen.getByRole('button', { name: /edit profile/i }));
    const saveButton = screen.getByRole('button', { name: /save changes/i });
    const form = saveButton.closest('form');
    expect(form).not.toBeNull();
    fireEvent.submit(form as HTMLFormElement);
    fireEvent.submit(form as HTMLFormElement);

    expect(authApi.updateProfile).toHaveBeenCalledTimes(1);

    await act(async () => {
      resolveSave({
        id: 'u1',
        username: 'Alice',
        email: 'alice@example.com',
        role: 'USER',
        rating: 1500,
        gamesPlayed: 10,
        gamesWon: 10,
        createdAt: '2025-01-01T00:00:00Z',
      });
    });
  });
});
