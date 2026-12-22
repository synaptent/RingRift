import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  SandboxBoardSection,
  type SandboxBoardSectionProps,
} from '../../../src/client/components/sandbox/SandboxBoardSection';

jest.mock('../../../src/client/components/BoardView', () => {
  const ReactMock = require('react');
  return {
    BoardView: (props: { validTargets?: unknown[]; selectedPosition?: unknown }) =>
      ReactMock.createElement('div', {
        'data-testid': 'mock-board-view',
        'data-valid-targets': Array.isArray(props.validTargets)
          ? props.validTargets.length
          : 'invalid',
      }),
  };
});

jest.mock('../../../src/client/components/GameHUD', () => {
  const ReactMock = require('react');
  return {
    VictoryConditionsPanel: () =>
      ReactMock.createElement('div', { 'data-testid': 'mock-victory-panel' }),
  };
});

function makeProps(overrides: Partial<SandboxBoardSectionProps> = {}): SandboxBoardSectionProps {
  return {
    boardState: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8',
    },
    boardViewModel: {} as SandboxBoardSectionProps['boardViewModel'],
    gameState: {} as SandboxBoardSectionProps['gameState'],
    selectedPosition: { x: 0, y: 0 },
    validTargets: [{ x: 1, y: 1 }],
    isInReplayMode: false,
    pendingAnimation: null,
    replayAnimation: null,
    chainCapturePath: undefined,
    shakingCellKey: null,
    overlays: {
      showMovementGrid: false,
      showLineOverlays: false,
      showTerritoryOverlays: false,
    },
    boardDisplayLabel: '8×8 Square',
    boardDisplaySubtitle: 'Standard 8×8 board',
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai', 'ai', 'ai'],
      aiDifficulties: [5, 5, 5, 5],
    },
    playersList: [
      {
        playerNumber: 1,
        username: '   ',
        type: 'human',
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        playerNumber: 2,
        username: 'AI Bot',
        type: 'ai',
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
    ],
    currentPlayerNumber: 1,
    phaseDetails: { label: 'Placement', summary: 'Place a ring' },
    humanSeatCount: 1,
    aiSeatCount: 1,
    isBeginnerMode: false,
    developerToolsEnabled: true,
    lastLoadedScenario: null,
    gameEndExplanation: null,
    isRingEliminationChoice: false,
    isRegionOrderChoice: false,
    isChainCaptureContinuationStep: false,
    onCellClick: jest.fn(),
    onCellDoubleClick: jest.fn(),
    onCellContextMenu: jest.fn(),
    onAnimationComplete: jest.fn(),
    onReplayAnimationComplete: jest.fn(),
    onShowBoardControls: jest.fn(),
    onSaveState: jest.fn(),
    onExportScenario: jest.fn(),
    onCopyFixture: jest.fn(),
    onLoadScenario: jest.fn(),
    onResetScenario: jest.fn(),
    onChangeSetup: jest.fn(),
    onModeChange: jest.fn(),
    ...overrides,
  };
}

describe('SandboxBoardSection edge cases', () => {
  it('suppresses live interactive decision alerts while viewing a read-only replay', () => {
    render(
      <SandboxBoardSection
        {...makeProps({
          isInReplayMode: true,
          isRingEliminationChoice: true,
          isRegionOrderChoice: true,
          isChainCaptureContinuationStep: true,
        })}
      />
    );

    expect(screen.getByText(/Viewing replay - board is read-only/i)).toBeInTheDocument();
    expect(screen.queryByText(/SELF-ELIMINATION REQUIRED/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Territory claimed/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Continue Chain Capture/i)).not.toBeInTheDocument();
    expect(screen.getByText('Standard 8×8 board')).toBeInTheDocument();
  });

  it('falls back to Player N when username is whitespace-only', () => {
    render(<SandboxBoardSection {...makeProps()} />);
    expect(screen.getByText('P1 • Player 1 (Human)')).toBeInTheDocument();
  });

  it('does not crash when gameEndExplanation contains circular references in debug mode', () => {
    const circular: Record<string, unknown> = { outcomeType: 'ring_elimination' };
    circular.self = circular;

    expect(() =>
      render(
        <SandboxBoardSection
          {...makeProps({
            isBeginnerMode: false,
            developerToolsEnabled: true,
            gameEndExplanation:
              circular as unknown as SandboxBoardSectionProps['gameEndExplanation'],
          })}
        />
      )
    ).not.toThrow();
    expect(screen.getByTestId('sandbox-game-end-explanation-debug')).toBeInTheDocument();
  });

  it('guards against nullish validTargets when rendering BoardView', () => {
    render(
      <SandboxBoardSection
        {...makeProps({
          validTargets: undefined as unknown as SandboxBoardSectionProps['validTargets'],
        })}
      />
    );
    expect(screen.getByTestId('mock-board-view')).toHaveAttribute('data-valid-targets', '0');
  });
});
