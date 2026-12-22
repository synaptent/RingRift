/**
 * Safety & correctness regression tests for:
 * - src/client/components/AccessibilitySettingsPanel.tsx
 * - src/client/components/Layout.tsx
 * - src/client/components/SandboxTouchControlsPanel.tsx
 *
 * @jest-environment jsdom
 */

import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { AccessibilitySettingsPanel } from '../../../src/client/components/AccessibilitySettingsPanel';
import Layout from '../../../src/client/components/Layout';
import { SandboxTouchControlsPanel } from '../../../src/client/components/SandboxTouchControlsPanel';

const mockSetPreference = jest.fn();
const mockResetPreferences = jest.fn();

jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  useAccessibility: () => ({
    highContrastMode: false,
    colorVisionMode: 'normal',
    reducedMotion: false,
    largeText: false,
    systemPrefersReducedMotion: false,
    setPreference: mockSetPreference,
    resetPreferences: mockResetPreferences,
    getPlayerColor: () => '#10b981',
  }),
}));

const mockLogout = jest.fn();
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    user: { id: 'u1', username: 'Alice', rating: Number.NaN },
    logout: mockLogout,
  }),
}));

describe('AccessibilitySettingsPanel safety regressions', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('uses explicit type="button" on switch toggles and reset button, and ignores invalid colorVisionMode values', () => {
    render(<AccessibilitySettingsPanel />);

    for (const sw of screen.getAllByRole('switch')) {
      expect(sw).toHaveAttribute('type', 'button');
    }
    expect(screen.getByRole('button', { name: /reset to defaults/i })).toHaveAttribute(
      'type',
      'button'
    );

    const select = screen.getByLabelText(/color vision mode/i);
    fireEvent.change(select, { target: { value: 'invalid_mode' } });
    expect(mockSetPreference).not.toHaveBeenCalled();
  });
});

describe('Layout safety regressions', () => {
  it('does not render "Rating NaN" when user.rating is non-finite and closes mobile menu on Escape', () => {
    const { container } = render(
      <MemoryRouter>
        <Layout />
      </MemoryRouter>
    );

    expect(container.textContent).not.toContain('Rating NaN');

    const menuToggle = screen.getByRole('button', { name: /open menu/i });
    fireEvent.click(menuToggle);
    expect(menuToggle).toHaveAttribute('aria-expanded', 'true');

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(menuToggle).toHaveAttribute('aria-expanded', 'false');
  });
});

describe('SandboxTouchControlsPanel safety regressions', () => {
  it('handles nullish validTargets/captureTargets without throwing TypeError', () => {
    expect(() =>
      render(
        <SandboxTouchControlsPanel
          validTargets={undefined as never}
          isCaptureDirectionPending={false}
          captureTargets={undefined as never}
          canUndoSegment={false}
          onClearSelection={jest.fn()}
          onUndoSegment={jest.fn()}
          onApplyMove={jest.fn()}
          showMovementGrid={false}
          onToggleMovementGrid={jest.fn()}
          showValidTargets={true}
          onToggleValidTargets={jest.fn()}
          phaseLabel="Movement"
        />
      )
    ).not.toThrow();

    expect(screen.getByTestId('sandbox-touch-controls')).toBeInTheDocument();
    expect(screen.getByText('Targets: 0')).toBeInTheDocument();
  });
});
