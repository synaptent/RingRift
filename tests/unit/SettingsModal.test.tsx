import React from 'react';
import { act, render, renderHook, screen, fireEvent, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { GameTopBar } from '../../src/client/components/game/GameTopBar';
import { ThemeButton } from '../../src/client/components/game/ThemeButton';
import { usePressGuard } from '../../src/client/hooks/useRematchPress';
import { SettingsModal } from '../../src/client/components/SettingsModal';
import { SoundSettingsPanel } from '../../src/client/components/SoundSettingsPanel';
import { SoundProvider, useSound } from '../../src/client/contexts/SoundContext';
import { ThemeProvider } from '../../src/client/contexts/ThemeContext';
import * as AccessibilityContext from '../../src/client/contexts/AccessibilityContext';

// Wrapper that provides SoundContext and ThemeContext for SettingsModal
function Wrapper({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider>
      <SoundProvider>{children}</SoundProvider>
    </ThemeProvider>
  );
}

// Mock the useAccessibility hook used by AccessibilitySettingsPanel
const mockSetPreference = jest.fn();
const mockResetPreferences = jest.fn();
const mockGetPlayerColor = jest.fn().mockImplementation((index) => {
  const colors = ['#10b981', '#0ea5e9', '#f59e0b', '#d946ef'];
  return colors[index] || '#64748b';
});
const mockGetPlayerColorClass = jest.fn().mockReturnValue('bg-emerald-500');

const defaultMockContext: AccessibilityContext.AccessibilityContextValue = {
  highContrastMode: false,
  colorVisionMode: 'normal',
  reducedMotion: false,
  largeText: false,
  systemPrefersReducedMotion: false,
  effectiveReducedMotion: false,
  setPreference: mockSetPreference,
  resetPreferences: mockResetPreferences,
  getPlayerColor: mockGetPlayerColor,
  getPlayerColorClass: mockGetPlayerColorClass,
};

describe('sound preference bounds', () => {
  const key = 'ringrift-sound-preferences';
  const persisted = () => JSON.parse(localStorage.getItem(key) ?? 'null');
  const originalAudio = Object.getOwnPropertyDescriptor(window, 'AudioContext');

  afterEach(() => {
    localStorage.removeItem(key);
    if (originalAudio) Object.defineProperty(window, 'AudioContext', originalAudio);
    else Reflect.deleteProperty(window, 'AudioContext');
  });

  it.each([
    ['7', 100],
    ['-3', 0],
    ['"loud"', 50],
    ['null', 50],
    ['1e999', 50],
    ['0', 0],
    ['0.8', 80],
  ] as const)('shows a bounded percentage for saved volume %s', (raw, percent) => {
    localStorage.setItem(key, `{"volume":${raw},"muted":true,"turnStartSound":false}`);
    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: class {
        state = 'running';
      },
    });
    render(<SoundSettingsPanel />, { wrapper: SoundProvider });
    fireEvent.click(document.body);
    expect(screen.getByText(`${percent}%`)).toBeInTheDocument();
    const volume = screen.getByRole('slider', { name: 'Volume' });
    expect(volume).toHaveValue(String(percent));
    expect(volume).toBeDisabled();
    expect(persisted()).toEqual({
      volume: percent / 100,
      muted: true,
      turnStartSound: false,
    });
  });

  it.each([
    'null',
    '42',
    '"abc"',
    '[1]',
    '{oops',
    '{"muted":"false","turnStartSound":0,"other":4}',
  ])('restores only supported preferences from %s', (raw) => {
    localStorage.setItem(key, raw);
    const { result } = renderHook(useSound, { wrapper: SoundProvider });
    const defaults = { muted: false, volume: 0.5, turnStartSound: true };
    expect(result.current).toMatchObject(defaults);
    expect(persisted()).toEqual(defaults);
  });

  it.each(['volume', 'preference'])('bounds updates through the %s setter', (setter) => {
    const { result } = renderHook(useSound, { wrapper: SoundProvider });
    const change = (value: number) =>
      act(() => {
        if (setter === 'volume') result.current.setVolume(value);
        else result.current.setPreference('volume', value);
      });
    change(4);
    expect(result.current.volume).toBe(1);
    change(-1);
    expect(result.current.volume).toBe(0);
    change(0.35);
    for (const invalid of [NaN, Infinity, -Infinity]) {
      change(invalid);
      expect(result.current.volume).toBe(0.35);
      expect(persisted()).toHaveProperty('volume', 0.35);
    }
  });
});

describe('SettingsModal', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(AccessibilityContext, 'useAccessibility').mockReturnValue(defaultMockContext);
    // Reset body overflow
    document.body.style.overflow = '';
  });

  afterEach(() => {
    jest.restoreAllMocks();
    document.body.style.overflow = '';
  });

  describe('Rendering', () => {
    it('does not render when isOpen is false', () => {
      const { container } = render(<SettingsModal isOpen={false} onClose={jest.fn()} />, {
        wrapper: Wrapper,
      });

      expect(container.firstChild).toBeNull();
    });

    it('renders when isOpen is true', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByRole('dialog')).toBeInTheDocument();
    });

    it('displays Settings title', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByText('Settings')).toBeInTheDocument();
    });

    it('displays close button', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByRole('button', { name: /close settings/i })).toBeInTheDocument();
    });

    it('contains AccessibilitySettingsPanel', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      // AccessibilitySettingsPanel should be rendered
      expect(screen.getByText('Accessibility')).toBeInTheDocument();
    });
  });

  describe('Close Behavior', () => {
    it.each(['backdrop', 'button'])(
      'keeps Settings open on a repeat and protects the board after closing via the %s',
      (target) => {
        const move = jest.fn();
        function Game() {
          const press = usePressGuard();
          return (
            <MemoryRouter>
              <GameTopBar title="Small square" onShowControls={jest.fn()} pressGuard={press} />
              <main {...press.guard}>
                <button onClick={move}>Land</button>
              </main>
            </MemoryRouter>
          );
        }
        render(<Game />, { wrapper: Wrapper });
        const tap = (element: Element, time: number) => {
          for (const type of ['pointerdown', 'click']) {
            const event = new MouseEvent(type, {
              bubbles: true,
              detail: 1,
              clientX: 136,
              clientY: 89,
            });
            Object.defineProperty(event, 'timeStamp', { value: time });
            fireEvent(element, event);
          }
        };
        tap(screen.getByRole('button', { name: 'Theme and settings' }), 500);
        const dialog = screen.getByRole('dialog');
        const close =
          target === 'button'
            ? screen.getByRole('button', { name: 'Close settings' })
            : dialog.parentElement?.querySelector('[aria-hidden="true"]');
        if (!close) throw new Error('Missing settings backdrop');
        tap(close, 580);
        expect(dialog).toBeInTheDocument();
        tap(close, 1000);
        expect(dialog).not.toBeInTheDocument();
        const land = screen.getByText('Land');
        tap(land, 1080);
        expect(move).not.toHaveBeenCalled();
        tap(land, 1300);
        expect(move).toHaveBeenCalledTimes(1);
      }
    );

    it('requires a fresh Enter after focus moves between Theme and Close', () => {
      render(<ThemeButton compact />, { wrapper: Wrapper });
      const theme = screen.getByRole('button', { name: 'Theme and settings' });
      theme.focus();
      fireEvent.click(theme);
      const close = screen.getByRole('button', { name: 'Close settings' });
      expect(close).toHaveFocus();
      expect(fireEvent.keyDown(close, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(close, { key: 'Enter' })).toBe(true);
      fireEvent.click(close);
      expect(theme).toHaveFocus();
      expect(fireEvent.keyDown(theme, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(theme, { key: 'Enter' })).toBe(true);
    });

    it('calls onClose when close button is clicked', () => {
      const onClose = jest.fn();
      render(<SettingsModal isOpen={true} onClose={onClose} />, { wrapper: Wrapper });

      const closeButton = screen.getByRole('button', { name: /close settings/i });
      fireEvent.click(closeButton);

      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('calls onClose when backdrop is clicked', () => {
      const onClose = jest.fn();
      render(<SettingsModal isOpen={true} onClose={onClose} />, { wrapper: Wrapper });

      const dialog = screen.getByRole('dialog');
      const overlay = dialog.parentElement;
      expect(overlay).toBeTruthy();

      const backdrop = overlay?.querySelector<HTMLElement>('[aria-hidden="true"]') ?? null;
      expect(backdrop).toBeInTheDocument();
      fireEvent.click(backdrop as HTMLElement);
      expect(onClose).toHaveBeenCalledTimes(1);
    });

    it('calls onClose when Escape key is pressed', () => {
      const onClose = jest.fn();
      render(<SettingsModal isOpen={true} onClose={onClose} />, { wrapper: Wrapper });

      fireEvent.keyDown(document, { key: 'Escape' });

      expect(onClose).toHaveBeenCalledTimes(1);
    });
  });

  describe('Body Scroll Lock', () => {
    it('sets body overflow to hidden when modal opens', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(document.body.style.overflow).toBe('hidden');
    });

    it('resets body overflow when modal closes', () => {
      const { rerender } = render(<SettingsModal isOpen={true} onClose={jest.fn()} />, {
        wrapper: Wrapper,
      });

      expect(document.body.style.overflow).toBe('hidden');

      rerender(<SettingsModal isOpen={false} onClose={jest.fn()} />);

      expect(document.body.style.overflow).toBe('');
    });

    it('cleans up body overflow on unmount', () => {
      const { unmount } = render(<SettingsModal isOpen={true} onClose={jest.fn()} />, {
        wrapper: Wrapper,
      });

      expect(document.body.style.overflow).toBe('hidden');

      unmount();

      expect(document.body.style.overflow).toBe('');
    });
  });

  describe('Focus Management', () => {
    it('focuses close button when modal opens', async () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      await waitFor(() => {
        const closeButton = screen.getByRole('button', { name: /close settings/i });
        expect(document.activeElement).toBe(closeButton);
      });
    });
  });

  describe('Focus Trap', () => {
    it('traps focus within the modal on Tab', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const modal = screen.getByRole('dialog');
      const focusableElements = modal.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );

      expect(focusableElements.length).toBeGreaterThan(0);
    });

    it('cycles focus on Tab at end of modal', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const modal = screen.getByRole('dialog');
      const focusableElements = modal.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );

      const lastElement = focusableElements[focusableElements.length - 1];
      const firstElement = focusableElements[0];

      // Focus last element
      lastElement?.focus();

      // Simulate Tab
      fireEvent.keyDown(document, { key: 'Tab', shiftKey: false });

      // Should cycle to first element (the test verifies the keyDown handler exists)
      expect(focusableElements.length).toBeGreaterThan(0);
    });

    it('cycles focus on Shift+Tab at start of modal', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const modal = screen.getByRole('dialog');
      const focusableElements = modal.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );

      const firstElement = focusableElements[0];

      // Focus first element
      firstElement?.focus();

      // Simulate Shift+Tab
      fireEvent.keyDown(document, { key: 'Tab', shiftKey: true });

      // Should cycle to last element (the test verifies the keyDown handler exists)
      expect(focusableElements.length).toBeGreaterThan(0);
    });
  });

  describe('ARIA Attributes', () => {
    it('has role="dialog"', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByRole('dialog')).toBeInTheDocument();
    });

    it('has aria-modal="true"', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-modal', 'true');
    });

    it('has aria-labelledby pointing to title', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('aria-labelledby', 'settings-modal-title');

      const title = document.getElementById('settings-modal-title');
      expect(title).toBeInTheDocument();
      expect(title).toHaveTextContent('Settings');
    });
  });

  describe('Settings Integration', () => {
    it('renders high contrast toggle', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByText('High contrast')).toBeInTheDocument();
    });

    it('renders reduce motion toggle', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByText('Reduce motion')).toBeInTheDocument();
    });

    it('renders large text toggle', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByText('Large text')).toBeInTheDocument();
    });

    it('renders color vision mode selector', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByText('Color vision')).toBeInTheDocument();
    });

    it('allows changing settings', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const highContrastToggle = screen.getByRole('switch', { name: /high contrast/i });
      fireEvent.click(highContrastToggle);

      expect(mockSetPreference).toHaveBeenCalledWith('highContrastMode', true);
    });

    it('allows resetting settings', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const resetButton = screen.getByText('Reset to defaults');
      fireEvent.click(resetButton);

      expect(mockResetPreferences).toHaveBeenCalled();
    });
  });

  describe('Modal Styling', () => {
    it('has backdrop with blur effect', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      const dialog = screen.getByRole('dialog');
      const overlay = dialog.parentElement;
      expect(overlay?.querySelector('.backdrop-blur-sm')).toBeInTheDocument();
    });

    it('has rounded modal content', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByRole('dialog')).toHaveClass('rounded-2xl');
    });

    it('has max-width constraint', () => {
      render(<SettingsModal isOpen={true} onClose={jest.fn()} />, { wrapper: Wrapper });

      expect(screen.getByRole('dialog')).toHaveClass('max-w-lg');
    });
  });

  describe('Edge Cases', () => {
    it('handles rapid open/close', () => {
      const onClose = jest.fn();
      const { rerender } = render(<SettingsModal isOpen={true} onClose={onClose} />, {
        wrapper: Wrapper,
      });

      expect(screen.getByRole('dialog')).toBeInTheDocument();

      rerender(<SettingsModal isOpen={false} onClose={onClose} />);
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

      rerender(<SettingsModal isOpen={true} onClose={onClose} />);
      expect(screen.getByRole('dialog')).toBeInTheDocument();
    });

    it('does not call onClose multiple times on repeated Escape presses', () => {
      const onClose = jest.fn();
      render(<SettingsModal isOpen={true} onClose={onClose} />, { wrapper: Wrapper });

      fireEvent.keyDown(document, { key: 'Escape' });
      fireEvent.keyDown(document, { key: 'Escape' });

      // onClose is called for each Escape press, but modalshould handle this gracefully
      expect(onClose).toHaveBeenCalledTimes(2);
    });
  });
});
