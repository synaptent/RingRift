import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  BackendBoardSection,
  type BackendBoardSectionProps,
} from '../../../src/client/components/backend/BackendBoardSection';

jest.mock('../../../src/client/components/BoardView', () => {
  const ReactMock = require('react');
  return {
    BoardView: (props: { validTargets?: unknown[] }) =>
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

function makeProps(overrides: Partial<BackendBoardSectionProps> = {}): BackendBoardSectionProps {
  return {
    boardType: 'square8',
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: {},
      size: 8,
      type: 'square8',
    },
    viewModel: {} as BackendBoardSectionProps['viewModel'],
    selectedPosition: undefined,
    validTargets: [],
    isSpectator: false,
    pendingAnimation: undefined,
    chainCapturePath: undefined,
    shakingCellKey: null,
    phaseLabel: 'Capture',
    boardDisplayLabel: '8×8 Square',
    boardDisplaySubtitle: 'Turn 5 • Active',
    players: [
      { playerNumber: 1, username: '   ', type: 'human' },
      { playerNumber: 2, username: 'Bot', type: 'ai' },
    ],
    currentPlayerNumber: 1,
    onCellClick: jest.fn(),
    onCellDoubleClick: jest.fn(),
    onCellContextMenu: jest.fn(),
    onAnimationComplete: jest.fn(),
    onShowBoardControls: jest.fn(),
    ...overrides,
  };
}

describe('BackendBoardSection edge cases', () => {
  it('suppresses imperative player decision alerts and placement-preview controls for spectators', () => {
    render(
      <BackendBoardSection
        {...makeProps({
          isSpectator: true,
          isRingEliminationChoice: true,
          isRegionOrderChoice: true,
          isChainCaptureContinuationStep: true,
          pendingRingPlacement: {
            positionKey: '1,1',
            count: 2,
            playerNumber: 1,
            onConfirm: jest.fn(),
            onCancel: jest.fn(),
          },
        })}
      />
    );

    expect(screen.queryByTestId('placement-preview')).not.toBeInTheDocument();
    expect(screen.queryByText(/SELF-ELIMINATION REQUIRED/i)).not.toBeInTheDocument();
    expect(screen.getByText('Turn 5 • Active')).toBeInTheDocument();
  });

  it('falls back to Player N for whitespace-only usernames and guards nullish validTargets', () => {
    render(
      <BackendBoardSection
        {...makeProps({
          validTargets: undefined as unknown as BackendBoardSectionProps['validTargets'],
        })}
      />
    );

    expect(screen.getByText('P1 • Player 1 (Human)')).toBeInTheDocument();
    expect(screen.getByTestId('mock-board-view')).toHaveAttribute('data-valid-targets', '0');
    expect(screen.getByRole('button', { name: /show board controls/i })).toBeInTheDocument();
  });
});
