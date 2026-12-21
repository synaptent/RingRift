import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import {
  SandboxGameSidebar,
  type SandboxGameSidebarProps,
  type SyncState,
} from '../../../src/client/components/sandbox/SandboxGameSidebar';
import { GameSyncService } from '../../../src/client/services/GameSyncService';

jest.mock('../../../src/client/components/ReplayPanel', () => ({ ReplayPanel: () => null }));
jest.mock('../../../src/client/components/GameEventLog', () => ({ GameEventLog: () => null }));
jest.mock('../../../src/client/components/SandboxTouchControlsPanel', () => ({
  SandboxTouchControlsPanel: () => null,
}));
jest.mock('../../../src/client/services/GameSyncService', () => ({
  GameSyncService: { triggerSync: jest.fn() },
}));
const mockConfigured = jest.fn();
jest.mock('../../../src/client/services/ReplayService', () => ({
  getReplayService: () => ({ isConfigured: mockConfigured }),
}));

function sidebar(count: number, status: SyncState['status'] = 'idle') {
  // Only the recording panel is under test. No board or live game is mounted.
  const props: Partial<SandboxGameSidebarProps> = {
    config: {
      boardType: 'square8',
      numPlayers: 2,
      aiDifficulties: [4, 4],
      playerTypes: ['human', 'human'],
    },
    boardTypeValue: 'square8',
    gameState: null,
    isLoggedIn: true,
    showAdvancedSidebarPanels: true,
    onAdvancedPanelsToggle: jest.fn(),
    autoSaveGames: true,
    gameSaveStatus: 'saved-local',
    overlays: {
      showMovementGrid: false,
      showValidTargets: false,
      showLineOverlays: false,
      showTerritoryOverlays: false,
    },
    pendingLocalGames: count,
    syncState: { status },
  };
  return <SandboxGameSidebar {...(props as SandboxGameSidebarProps)} />;
}

describe('recording sync availability', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockConfigured.mockReturnValue(true);
  });

  it.each([1, 2])('shows local storage instead of a dead upload for %i recording(s)', (count) => {
    mockConfigured.mockReturnValue(false);
    render(sidebar(count));
    expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
    expect(
      screen.getByText(count === 1 ? '1 game saved on this device' : '2 games saved on this device')
    ).toBeInTheDocument();
    expect(screen.queryByText(/pending/i)).toBeNull();
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });

  it('allows manual sync when configured again and removes the row after upload', () => {
    mockConfigured.mockReturnValue(false);
    const { rerender } = render(sidebar(2));
    mockConfigured.mockReturnValue(true);
    rerender(sidebar(2));
    expect(screen.getByText('2 games pending')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Sync' }));
    expect(GameSyncService.triggerSync).toHaveBeenCalledTimes(1);
    rerender(sidebar(0));
    expect(screen.queryByRole('button', { name: 'Sync' })).toBeNull();
    expect(screen.queryByText(/pending|on this device/i)).toBeNull();
  });

  it.each(['offline', 'syncing'] as const)('keeps upload disabled while %s', (status) => {
    render(sidebar(1, status));
    const button = screen.getByRole('button', { name: 'Sync' });
    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(GameSyncService.triggerSync).not.toHaveBeenCalled();
  });
});
