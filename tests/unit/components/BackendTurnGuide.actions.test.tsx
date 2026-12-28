import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { BackendTurnGuide } from '../../../src/client/components/backend/BackendTurnGuide';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import type { Move, RegionOrderChoice } from '../../../src/shared/types/game';
import { createTestGameState } from '../../utils/fixtures';

// Supply the real panel without the socket countdown.
jest.mock('../../../src/client/components/backend/BackendDecisionClock', () => ({
  TimedTurnGuide: jest.requireActual('../../../src/client/components/game/TurnGuidePanel')
    .TurnGuidePanel,
}));

function claim(x: number): RegionOrderChoice {
  return {
    gameId: 'game',
    id: 'regions',
    type: 'region_order',
    playerNumber: 1,
    prompt: 'Choose a region',
    options: [
      { regionId: '0', size: 2, representativePosition: { x, y: 1 }, moveId: 'claim-' + x },
      { regionId: 'skip', size: 0, representativePosition: { x: 0, y: 0 }, moveId: 'leave' },
    ],
  };
}

function guide(choice: RegionOrderChoice | null, onDecline: () => void, moveHistory: Move[] = []) {
  const gameState = createTestGameState({
    id: 'game',
    currentPlayer: 1,
    moveHistory,
    currentPhase: choice ? 'territory_processing' : 'capture',
  });
  const viewModel = toHUDViewModel(gameState, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
    pendingChoice: choice,
  });
  return (
    <AccessibilityProvider>
      <BackendTurnGuide
        gameState={gameState}
        viewModel={viewModel}
        helpContext={{}}
        mySeat={1}
        isMyTurn
        isConnected
        isSendingMove={false}
        result={null}
        validMoves={[]}
        pendingChoice={choice}
        onChoose={jest.fn()}
        selected={undefined}
        landings={[]}
        placement={null}
        onPlacementCount={jest.fn()}
        onCancelPlacement={jest.fn()}
        mustPay={false}
        optionalStep={choice ? 'territory' : 'capture'}
        onDecline={onDecline}
        onSwapColours={undefined}
        warning={null}
        isTimeNearlyUp={false}
        autoResolved={null}
        thinkingAI={null}
      />
    </AccessibilityProvider>
  );
}

describe('turn guide decisions during a socket update', () => {
  const leave = () => screen.getByRole('button', { name: 'Leave it for now' });

  it.each([
    ['a jump', null],
    ['another claim', claim(1)],
  ] as const)('does not give up territory on release of a press for %s', async (_, initial) => {
    const user = userEvent.setup();
    const before = jest.fn();
    const after = jest.fn();
    const { rerender } = render(guide(initial, before));
    const target = initial ? leave() : screen.getByRole('button', { name: "Don't jump" });
    await user.pointer({ target, keys: '[MouseLeft>]' });
    rerender(guide(claim(3), after));
    await user.pointer({ target: leave(), keys: '[/MouseLeft]' });
    expect(before).not.toHaveBeenCalled();
    expect(after).not.toHaveBeenCalled();
    await user.click(leave());
    expect(after).toHaveBeenCalledTimes(1);
  });

  it('does not decline a later jump after play has advanced', async () => {
    const user = userEvent.setup();
    const decline = jest.fn();
    const jump = () => screen.getByRole('button', { name: "Don't jump" });
    const { rerender } = render(guide(null, jest.fn()));
    await user.pointer({ target: jump(), keys: '[MouseLeft>]' });
    rerender(
      guide(null, decline, [
        { type: 'move_stack', player: 1, from: { x: 0, y: 0 }, to: { x: 1, y: 0 } } as Move,
      ])
    );
    await user.pointer({ target: jump(), keys: '[/MouseLeft]' });
    expect(decline).not.toHaveBeenCalled();
    await user.click(jump());
    expect(decline).toHaveBeenCalledTimes(1);
  });

  it('preserves a press across an update to the same claim', async () => {
    const user = userEvent.setup();
    const same = claim(2);
    const decline = jest.fn();
    const { rerender } = render(guide(same, jest.fn()));
    await user.pointer({ target: leave(), keys: '[MouseLeft>]' });
    rerender(guide(same, decline));
    await user.pointer({ target: leave(), keys: '[/MouseLeft]' });
    expect(decline).toHaveBeenCalledTimes(1);
  });
});
