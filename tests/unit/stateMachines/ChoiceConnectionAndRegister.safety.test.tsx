/**
 * Safety & correctness regression tests for:
 * - src/shared/stateMachines/choice.ts
 * - src/shared/stateMachines/connection.ts
 * - src/client/pages/RegisterPage.tsx
 *
 * @jest-environment jsdom
 */

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { makePendingChoiceStatus } from '../../../src/shared/stateMachines/choice';
import { markDisconnectedPendingReconnect } from '../../../src/shared/stateMachines/connection';
import RegisterPage from '../../../src/client/pages/RegisterPage';
import type { PlayerChoice } from '../../../src/shared/types/game';

const mockRegister = jest.fn();

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    register: mockRegister,
    user: null,
    isLoading: false,
  }),
}));

describe('stateMachines choice & connection timeout safety', () => {
  const sampleChoice: PlayerChoice = {
    id: 'c1',
    gameId: 'g1',
    playerNumber: 1,
    type: 'line_order',
    prompt: 'Select line',
    options: [],
  };

  it('clamps non-finite and negative timeoutMs in makePendingChoiceStatus so deadlineAt >= requestedAt', () => {
    const now = 10_000;
    const neg = makePendingChoiceStatus(sampleChoice, -5000, now);
    const nan = makePendingChoiceStatus(sampleChoice, Number.NaN, now);
    const inf = makePendingChoiceStatus(sampleChoice, Number.POSITIVE_INFINITY, now);

    expect(neg.kind).toBe('pending');
    expect(nan.kind).toBe('pending');
    expect(inf.kind).toBe('pending');
    if (neg.kind === 'pending' && nan.kind === 'pending' && inf.kind === 'pending') {
      expect(neg.deadlineAt).toBe(now);
      expect(nan.deadlineAt).toBe(now);
      expect(inf.deadlineAt).toBe(now);
    }
  });

  it('clamps non-finite and negative timeoutMs in markDisconnectedPendingReconnect so deadlineAt >= now', () => {
    const now = 20_000;
    const neg = markDisconnectedPendingReconnect(undefined, 'g1', 'u1', 1, -1000, now);
    const nan = markDisconnectedPendingReconnect(undefined, 'g1', 'u1', 1, Number.NaN, now);
    const inf = markDisconnectedPendingReconnect(
      undefined,
      'g1',
      'u1',
      1,
      Number.POSITIVE_INFINITY,
      now
    );

    if (
      neg.kind === 'disconnected_pending_reconnect' &&
      nan.kind === 'disconnected_pending_reconnect' &&
      inf.kind === 'disconnected_pending_reconnect'
    ) {
      expect(neg.deadlineAt).toBe(now);
      expect(nan.deadlineAt).toBe(now);
      expect(inf.deadlineAt).toBe(now);
    }
  });
});

describe('RegisterPage safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('guards Object.prototype errorCode lookup, rejects whitespace-only fields, and prevents duplicate concurrent submits', async () => {
    mockRegister.mockRejectedValueOnce({
      response: {
        data: {
          error: { code: 'toString', message: 'Backend validation error' },
        },
      },
    });

    render(
      <MemoryRouter initialEntries={[{ pathname: '/register', state: { email: 12345 } }]}>
        <RegisterPage />
      </MemoryRouter>
    );

    // Non-string location.state.email should default to ''
    expect(screen.getByLabelText(/^email$/i)).toHaveValue('');

    // Whitespace-only email/username should be rejected without calling register
    fireEvent.change(screen.getByLabelText(/^email$/i), { target: { value: '   ' } });
    fireEvent.change(screen.getByLabelText(/^username$/i), { target: { value: '   ' } });
    fireEvent.change(screen.getByLabelText(/^password$/i), { target: { value: 'Pass1234' } });
    fireEvent.change(screen.getByLabelText(/confirm password/i), { target: { value: 'Pass1234' } });

    const form = screen.getByRole('button', { name: /create account/i }).closest('form');
    expect(form).not.toBeNull();
    fireEvent.submit(form as HTMLFormElement);
    expect(screen.getByText('Please fill in all fields.')).toBeInTheDocument();
    expect(mockRegister).not.toHaveBeenCalled();

    // Valid inputs + Object.prototype error code ('toString')
    fireEvent.change(screen.getByLabelText(/^email$/i), {
      target: { value: 'alice@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/^username$/i), { target: { value: 'alice1' } });
    fireEvent.submit(form as HTMLFormElement);

    await waitFor(() => {
      expect(screen.getByText('Backend validation error')).toBeInTheDocument();
    });

    // Duplicate concurrent submits should call register only once
    let resolveReg!: () => void;
    mockRegister.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          resolveReg = resolve;
        })
    );
    fireEvent.submit(form as HTMLFormElement);
    fireEvent.submit(form as HTMLFormElement);
    expect(mockRegister).toHaveBeenCalledTimes(2); // 1 previous + 1 current (not 3!)

    await act(async () => {
      resolveReg();
    });
  });
});
