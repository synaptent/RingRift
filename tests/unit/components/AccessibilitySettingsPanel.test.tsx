import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { AccessibilitySettingsPanel } from '../../../src/client/components/AccessibilitySettingsPanel';
import * as AccessibilityContext from '../../../src/client/contexts/AccessibilityContext';

// Mock the useAccessibility hook
const mockSetPreference = jest.fn();
const mockResetPreferences = jest.fn();
const mockGetPlayerColor = jest.fn(
  (index: number) => ['#10b981', '#3b82f6', '#f59e0b', '#ef4444'][index]
);

jest.mock('../../../src/client/contexts/AccessibilityContext', () => ({
  ...jest.requireActual('../../../src/client/contexts/AccessibilityContext'),
  useAccessibility: jest.fn(),
}));

const mockUseAccessibility = AccessibilityContext.useAccessibility as jest.Mock;

describe('AccessibilitySettingsPanel', () => {
  const defaultAccessibilityState = {
    highContrastMode: false,
    colorVisionMode: 'normal' as AccessibilityContext.ColorVisionMode,
    reducedMotion: false,
    largeText: false,
    systemPrefersReducedMotion: false,
    setPreference: mockSetPreference,
    resetPreferences: mockResetPreferences,
    getPlayerColor: mockGetPlayerColor,
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockUseAccessibility.mockReturnValue(defaultAccessibilityState);
  });

  describe('rendering', () => {
    it('renders the panel heading', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByRole('heading', { name: 'Accessibility' })).toBeInTheDocument();
    });

    it('renders reset to defaults button', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByRole('button', { name: /Reset to defaults/i })).toBeInTheDocument();
    });

    it('renders High contrast toggle', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/High contrast/i)).toBeInTheDocument();
      expect(screen.getByText('Stronger borders and colors')).toBeInTheDocument();
    });

    it('renders Reduce motion toggle', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/Reduce motion/i)).toBeInTheDocument();
      expect(screen.getByText(/without moving across the board/)).toBeInTheDocument();
    });

    it('renders Large text toggle', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/Large text/i)).toBeInTheDocument();
      expect(screen.getByText('About a quarter larger')).toBeInTheDocument();
    });

    it('renders Color vision select', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/Color vision/i)).toBeInTheDocument();
      expect(screen.getByText(/if you see some colors alike/)).toBeInTheDocument();
    });

    it('renders color preview section', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByRole('img', { name: 'Player 1' })).toBeInTheDocument();
      expect(screen.getByRole('img', { name: 'Player 2' })).toBeInTheDocument();
      expect(screen.getByRole('img', { name: 'Player 3' })).toBeInTheDocument();
      expect(screen.getByRole('img', { name: 'Player 4' })).toBeInTheDocument();
    });
  });

  describe('toggle states', () => {
    it('shows High Contrast toggle as unchecked when false', () => {
      render(<AccessibilitySettingsPanel />);

      const toggle = screen.getByLabelText(/High contrast/i);
      expect(toggle).toHaveAttribute('aria-checked', 'false');
    });

    it('shows High Contrast toggle as checked when true', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        highContrastMode: true,
      });
      render(<AccessibilitySettingsPanel />);

      const toggle = screen.getByLabelText(/High contrast/i);
      expect(toggle).toHaveAttribute('aria-checked', 'true');
    });

    it('shows Reduce motion toggle as checked when reducedMotion is true', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        reducedMotion: true,
      });
      render(<AccessibilitySettingsPanel />);

      const toggle = screen.getByLabelText(/Reduce motion/i);
      expect(toggle).toHaveAttribute('aria-checked', 'true');
    });

    it('shows Reduce motion toggle as checked when system prefers reduced motion', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        systemPrefersReducedMotion: true,
      });
      render(<AccessibilitySettingsPanel />);

      const toggle = screen.getByLabelText(/Reduce motion/i);
      expect(toggle).toHaveAttribute('aria-checked', 'true');
    });

    it('shows Large text toggle state correctly', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        largeText: true,
      });
      render(<AccessibilitySettingsPanel />);

      const toggle = screen.getByLabelText(/Large text/i);
      expect(toggle).toHaveAttribute('aria-checked', 'true');
    });
  });

  describe('interactions', () => {
    it('calls setPreference when High Contrast toggle is clicked', async () => {
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel />);

      await user.click(screen.getByLabelText(/High contrast/i));

      expect(mockSetPreference).toHaveBeenCalledWith('highContrastMode', true);
    });

    it('calls setPreference when Reduce motion toggle is clicked', async () => {
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel />);

      await user.click(screen.getByLabelText(/Reduce motion/i));

      expect(mockSetPreference).toHaveBeenCalledWith('reducedMotion', true);
    });

    it('calls setPreference when Large text toggle is clicked', async () => {
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel />);

      await user.click(screen.getByLabelText(/Large text/i));

      expect(mockSetPreference).toHaveBeenCalledWith('largeText', true);
    });

    it('calls setPreference when Color vision select changes', async () => {
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel />);

      await user.selectOptions(screen.getByLabelText(/Color vision/i), 'deuteranopia');

      expect(mockSetPreference).toHaveBeenCalledWith('colorVisionMode', 'deuteranopia');
    });

    it('calls resetPreferences when reset button is clicked', async () => {
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel />);

      await user.click(screen.getByRole('button', { name: /Reset to defaults/i }));

      expect(mockResetPreferences).toHaveBeenCalled();
    });

    it('calls onSettingsChange callback when a setting changes', async () => {
      const onSettingsChange = jest.fn();
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel onSettingsChange={onSettingsChange} />);

      await user.click(screen.getByLabelText(/High contrast/i));

      expect(onSettingsChange).toHaveBeenCalled();
    });

    it('calls onSettingsChange callback when reset is clicked', async () => {
      const onSettingsChange = jest.fn();
      const user = userEvent.setup();
      render(<AccessibilitySettingsPanel onSettingsChange={onSettingsChange} />);

      await user.click(screen.getByRole('button', { name: /Reset to defaults/i }));

      expect(onSettingsChange).toHaveBeenCalled();
    });
  });

  describe('color vision options', () => {
    it('has all color vision mode options', () => {
      render(<AccessibilitySettingsPanel />);

      const select = screen.getByLabelText(/Color vision/i);
      const options = select.querySelectorAll('option');

      expect(options).toHaveLength(4);
      expect(options[0]).toHaveValue('normal');
      expect(options[1]).toHaveValue('deuteranopia');
      expect(options[2]).toHaveValue('protanopia');
      expect(options[3]).toHaveValue('tritanopia');
    });

    it('shows current color vision mode as selected', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        colorVisionMode: 'protanopia',
      });
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/Color vision/i)).toHaveValue('protanopia');
    });
  });

  describe('system preference detection', () => {
    it('shows system preference in description when system prefers reduced motion', () => {
      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        systemPrefersReducedMotion: true,
      });
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByText(/your device asks for less motion/i)).toBeInTheDocument();
    });
  });

  describe('color preview', () => {
    it('draws the pieces in the colors of the chosen mode', () => {
      const face = () =>
        screen.getByRole('img', { name: 'Player 2' }).querySelector('ellipse[fill^="#ea"]');
      const { rerender } = render(<AccessibilitySettingsPanel />);
      expect(face()).toBeNull();

      mockUseAccessibility.mockReturnValue({
        ...defaultAccessibilityState,
        colorVisionMode: 'deuteranopia',
      });
      rerender(<AccessibilitySettingsPanel />);
      expect(face()).toHaveAttribute('fill', '#ea580c');
    });
  });

  describe('accessibility', () => {
    it('all toggles have switch role', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/High contrast/i)).toHaveAttribute('role', 'switch');
      expect(screen.getByLabelText(/Reduce motion/i)).toHaveAttribute('role', 'switch');
      expect(screen.getByLabelText(/Large text/i)).toHaveAttribute('role', 'switch');
    });

    it('all toggles have aria-checked attribute', () => {
      render(<AccessibilitySettingsPanel />);

      expect(screen.getByLabelText(/High contrast/i)).toHaveAttribute('aria-checked');
      expect(screen.getByLabelText(/Reduce motion/i)).toHaveAttribute('aria-checked');
      expect(screen.getByLabelText(/Large text/i)).toHaveAttribute('aria-checked');
    });

    it('labels are associated with inputs', () => {
      render(<AccessibilitySettingsPanel />);

      // Verify labels are clickable and associated with toggles
      expect(screen.getByLabelText(/High contrast/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/Reduce motion/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/Large text/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/Color vision/i)).toBeInTheDocument();
    });
  });
});
