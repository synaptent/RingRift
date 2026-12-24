/**
 * Safety & correctness regression tests for:
 * - src/client/components/OnboardingModal.tsx
 *
 * @jest-environment jsdom
 */

import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { OnboardingModal } from '../../../src/client/components/OnboardingModal';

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
