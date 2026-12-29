import React from 'react';
import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { ThemeSettingsPanel } from '../../src/client/components/ThemeSettingsPanel';
import { LOOKS, ThemeProvider, useTheme } from '../../src/client/contexts/ThemeContext';

describe('saved theme', () => {
  const key = 'ringrift:theme';
  const mount = () => renderHook(useTheme, { wrapper: ThemeProvider });
  const root = document.documentElement;
  const initialClass = root.className;

  function expectTheme(theme: string) {
    expect(root.classList.contains('light')).toBe(theme === 'light');
    expect(root.classList.contains('dark')).toBe(theme === 'dark');
  }

  afterEach(() => {
    jest.restoreAllMocks();
    localStorage.removeItem(key);
    localStorage.removeItem('ringrift:look');
    for (const look of LOOKS) localStorage.removeItem(`ringrift:stacks:${look}`);
    root.className = initialClass;
    delete root.dataset.look;
  });

  it.each([null, 'unknown', 'light', 'dark'])('displays %p without rewriting it', (stored) => {
    if (stored !== null) localStorage.setItem(key, stored);
    const write = jest.spyOn(Storage.prototype, 'setItem');
    const { result } = mount();
    expect(result.current.theme).toBe(stored === 'light' ? 'light' : 'dark');
    expectTheme(result.current.theme);
    expect(localStorage.getItem(key)).toBe(stored);
    expect(write).not.toHaveBeenCalledWith(key, expect.anything());
  });

  it('never persists the fallback after a failed read', () => {
    localStorage.setItem(key, 'light');
    jest.spyOn(Storage.prototype, 'getItem').mockImplementationOnce(() => {
      throw new Error('Unavailable');
    });
    expect(mount().result.current.theme).toBe('dark');
    expect(localStorage.getItem(key)).toBe('light');
  });

  it('preserves another tab’s change between reading and mounting', () => {
    localStorage.setItem(key, 'light');
    jest.spyOn(Storage.prototype, 'getItem').mockReturnValueOnce('dark');
    mount();
    expect(localStorage.getItem(key)).toBe('light');
  });

  it('keeps a deliberate choice even if it matches the displayed theme', () => {
    render(
      <ThemeProvider>
        <ThemeSettingsPanel />
      </ThemeProvider>
    );
    localStorage.setItem(key, 'light');
    fireEvent.click(screen.getByRole('radio', { name: 'Dark' }));
    expect(localStorage.getItem(key)).toBe('dark');
  });

  it('remembers the chosen look and starts from Tabletop', () => {
    render(
      <ThemeProvider>
        <ThemeSettingsPanel />
      </ThemeProvider>
    );
    expect(root.dataset.look).toBe('tabletop');
    expect(screen.getByRole('radio', { name: 'Tabletop' })).toBeChecked();
    fireEvent.click(screen.getByRole('radio', { name: 'Chart' }));
    expect(screen.getByRole('radio', { name: 'Chart' })).toBeChecked();
    expect(root.dataset.look).toBe('chart');
    expect(localStorage.getItem('ringrift:look')).toBe('chart');
    expect(mount().result.current.look).toBe('chart');
  });

  it.each([
    ['Approachable', 'approachable'],
    ['Lattice', 'lattice'],
    ['Original', 'original'],
  ])('offers the %s look', (name, look) => {
    render(
      <ThemeProvider>
        <ThemeSettingsPanel />
      </ThemeProvider>
    );
    fireEvent.click(screen.getByRole('radio', { name }));
    expect(root.dataset.look).toBe(look);
    expect(localStorage.getItem('ringrift:look')).toBe(look);
  });

  it('lets every look show its stacks either way, and remembers each choice', () => {
    const mountPanel = () =>
      render(
        <ThemeProvider>
          <ThemeSettingsPanel />
        </ThemeProvider>
      );
    const choose = (name: string) => fireEvent.click(screen.getByRole('radio', { name }));
    const shown = (name: string) => expect(screen.getByRole('radio', { name })).toBeChecked();
    const { unmount } = mountPanel();
    // Each look starts with the view it was drawn for.
    shown('3D');
    choose('Poster');
    shown('From above');
    choose('3D');
    choose('Chart');
    shown('From above');
    choose('Tabletop');
    choose('From above');
    unmount();

    mountPanel();
    shown('Tabletop');
    shown('From above');
    choose('Poster');
    shown('3D');
    choose('Chart');
    shown('From above');
  });

  it('starts from the usual view when the saved one is unknown', () => {
    localStorage.setItem('ringrift:stacks:tabletop', 'sideways');
    expect(mount().result.current.stackView).toBe('3d');
  });

  it('mounts without writes under StrictMode', () => {
    const write = jest.spyOn(Storage.prototype, 'setItem');
    render(
      <React.StrictMode>
        <ThemeProvider>
          <ThemeSettingsPanel />
        </ThemeProvider>
      </React.StrictMode>
    );
    expect(write).not.toHaveBeenCalledWith(key, expect.anything());
  });

  it('applies explicit choices and toggles in order, even in the same event', () => {
    const { result } = mount();
    act(() => result.current.setTheme('light'));
    expectTheme('light');
    expect(localStorage.getItem(key)).toBe('light');
    act(() => result.current.toggleTheme());
    expectTheme('dark');
    expect(localStorage.getItem(key)).toBe('dark');
    act(() => {
      result.current.toggleTheme();
      result.current.toggleTheme();
    });
    expect(result.current.theme).toBe('dark');
    expectTheme('dark');
    expect(localStorage.getItem(key)).toBe('dark');
  });

  it('keeps the visible theme usable when saving fails', () => {
    jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Blocked');
    });
    const { result } = mount();
    act(() => result.current.setTheme('light'));
    expectTheme('light');
    act(() => result.current.toggleTheme());
    expectTheme('dark');
    expect(localStorage.getItem(key)).toBeNull();
  });
});
