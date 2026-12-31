import { act, render, renderHook, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ResignButton } from '../../../src/client/components/ResignButton';

import { toast } from 'react-hot-toast';
import { gameApi } from '../../../src/client/services/api';
import { useBackendGameStatus } from '../../../src/client/hooks/useBackendGameStatus';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('../../../src/client/services/api', () => ({ gameApi: { leaveGame: jest.fn() } }));
jest.mock('../../../src/client/utils/rulesUxTelemetry', () => ({ sendRulesUxEvent: jest.fn() }));
jest.mock('react-hot-toast', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));

describe('resign intent', () => {
  const leave = jest.mocked(gameApi.leaveGame);
  const boardSession = new AbortController().signal;
  const first = { gameId: 'first', viewerId: 'player-1', routeGameId: 'first' };
  const second = { ...first, gameId: 'second', routeGameId: 'second' };
  function useStatus(props: typeof first) {
    return useBackendGameStatus({
      ...props,
      boardSession,
      gameState: createTestGameState({ id: props.gameId }),
      victoryState: null,
      weirdStateType: 'none',
      weirdStateFirstSeenAt: null,
      weirdStateResignReported: new Set(),
      markWeirdStateResignReported: jest.fn(),
    });
  }
  function Control(props: typeof first) {
    const game = useStatus(props);
    return (
      <ResignButton
        isConfirmOpen={game.isResignConfirmOpen}
        onConfirmOpenChange={game.setIsResignConfirmOpen}
        isResigning={game.isResigning}
        onResign={game.handleResign}
      />
    );
  }
  beforeEach(() => {
    jest.clearAllMocks();
    leave.mockReset().mockResolvedValue(undefined);
  });

  it.each([second, { ...first, viewerId: 'player-2' }])(
    'closes confirmation on a change to $gameId for $viewerId',
    (props) => {
      const { rerender } = render(<Control {...first} />);
      fireEvent.click(screen.getByTestId('resign-button'));
      rerender(<Control {...first} />);
      expect(screen.getByRole('alertdialog')).toBeTruthy();
      rerender(<Control {...props} />);
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(leave).not.toHaveBeenCalled();
    }
  );

  it('ignores outdated commands and waits for the active room to match the route', async () => {
    const { result, rerender } = renderHook(useStatus, { initialProps: first });
    const retired = result.current;
    rerender({ ...first, routeGameId: 'second' });
    await act(async () => {
      await result.current.handleResign();
    });
    rerender(second);
    await act(async () => {
      retired.setIsResignConfirmOpen(true);
      await retired.handleResign();
    });
    expect(leave).not.toHaveBeenCalled();
    expect(result.current.isResignConfirmOpen).toBe(false);
    await act(async () => {
      await result.current.handleResign();
    });
    expect(leave).toHaveBeenCalledWith('second', 'active', first.viewerId);
  });

  it('sends once on rapid confirmation, allows a retry after rejection and resets for a rematch', async () => {
    leave.mockRejectedValueOnce(new Error('offline'));
    const { result, rerender } = renderHook(useStatus, { initialProps: first });
    await act(async () => {
      await Promise.all([result.current.handleResign(), result.current.handleResign()]);
    });
    expect(leave).toHaveBeenCalledTimes(1);
    expect(result.current.isResigning).toBe(false);
    await act(async () => {
      await result.current.handleResign();
    });
    expect(leave).toHaveBeenCalledTimes(2);
    expect(result.current.isResigning).toBe(true);
    rerender(second);
    expect(result.current.isResigning).toBe(false);
  });

  it.each(['resolve', 'reject'])(
    'discards a late %s after entering a different game',
    async (outcome) => {
      let finish!: () => void;
      leave.mockReturnValueOnce(
        new Promise<void>((resolve, reject) => {
          finish = () => (outcome === 'resolve' ? resolve() : reject(new Error('old game')));
        })
      );
      const { result, rerender } = renderHook(useStatus, { initialProps: first });
      let pending!: Promise<void>;
      act(() => {
        pending = result.current.handleResign();
      });
      rerender(second);
      await act(async () => {
        finish();
        await pending;
      });
      expect(toast.success).not.toHaveBeenCalled();
      expect(toast.error).not.toHaveBeenCalled();
      expect(result.current.isResigning).toBe(false);
    }
  );
});

describe('ResignButton', () => {
  it('renders resign button', () => {
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    expect(screen.getByTestId('resign-button')).toBeInTheDocument();
    expect(screen.getByText('Resign')).toBeInTheDocument();
  });

  it('shows confirmation dialog when clicked', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    await user.click(screen.getByTestId('resign-button'));

    expect(screen.getByRole('alertdialog')).toBeInTheDocument();
    expect(screen.getByText('Resign this game?')).toBeInTheDocument();
    expect(screen.getByText(/counts as a loss for you/)).toBeInTheDocument();
    expect(screen.getByTestId('resign-cancel-button')).toBeInTheDocument();
    expect(screen.getByTestId('resign-confirm-button')).toBeInTheDocument();
  });

  it('calls onResign when confirmed', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    await user.click(screen.getByTestId('resign-button'));
    await user.pointer({
      target: screen.getByTestId('resign-confirm-button'),
      coords: { clientX: 270, clientY: 360 },
      keys: '[MouseLeft]',
    });

    expect(onResign).toHaveBeenCalledTimes(1);
    // Dialog should close after confirmation
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
  });

  it('does not call onResign when cancelled', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    await user.click(screen.getByTestId('resign-button'));
    await user.pointer({
      target: screen.getByTestId('resign-cancel-button'),
      coords: { clientX: 120, clientY: 360 },
      keys: '[MouseLeft]',
    });

    expect(onResign).not.toHaveBeenCalled();
    // Dialog should close after cancellation
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
  });

  it('closes dialog on escape key', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    await user.click(screen.getByTestId('resign-button'));
    expect(screen.getByRole('alertdialog')).toBeInTheDocument();

    fireEvent.keyDown(screen.getByRole('alertdialog'), { key: 'Escape' });

    await waitFor(() => {
      expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
    });
    expect(onResign).not.toHaveBeenCalled();
  });

  it('closes dialog on backdrop click', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    await user.click(screen.getByTestId('resign-button'));
    expect(screen.getByRole('alertdialog')).toBeInTheDocument();

    // Click the fullscreen overlay/backdrop, not the dialog content.
    fireEvent.click(screen.getByTestId('resign-dialog-overlay'));

    await waitFor(() => {
      expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument();
    });
    expect(onResign).not.toHaveBeenCalled();
  });

  it('disables button when disabled prop is true', () => {
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} disabled />);

    const button = screen.getByTestId('resign-button');
    expect(button).toBeDisabled();
  });

  it('shows loading state when isResigning is true', () => {
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} isResigning />);

    expect(screen.getByText('Resigning…')).toBeInTheDocument();
    expect(screen.getByTestId('resign-button')).toBeDisabled();
  });

  it('has proper accessibility attributes', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    // Button should have aria-haspopup
    const button = screen.getByTestId('resign-button');
    expect(button).toHaveAttribute('aria-haspopup', 'dialog');

    // Open dialog
    await user.click(button);

    const dialog = screen.getByRole('alertdialog');
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(dialog).toHaveAttribute('aria-labelledby', 'resign-dialog-title');
    expect(dialog).toHaveAttribute('aria-describedby', 'resign-dialog-description');
  });

  it('opens confirmation dialog when activated via keyboard', async () => {
    const user = userEvent.setup();
    const onResign = jest.fn();
    render(<ResignButton onResign={onResign} />);

    const button = screen.getByTestId('resign-button');
    button.focus();
    expect(button).toHaveFocus();

    await user.keyboard('{Enter}');
    expect(screen.getByRole('alertdialog')).toBeInTheDocument();
  });

  it('says what resigning means when the others play on', () => {
    const { rerender } = render(<ResignButton onResign={jest.fn()} />);
    fireEvent.click(screen.getByTestId('resign-button'));
    expect(screen.getByRole('alertdialog')).toHaveTextContent('The game ends now');
    rerender(<ResignButton onResign={jest.fn()} othersPlayOn />);
    expect(screen.getByRole('alertdialog')).toHaveTextContent(
      'Your rings come off the board and the others play on.'
    );
    expect(screen.getByRole('alertdialog')).not.toHaveTextContent('The game ends now');
  });
});
