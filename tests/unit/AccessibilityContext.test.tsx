import { act, renderHook } from '@testing-library/react';
import {
  AccessibilityProvider,
  useAccessibility,
} from '../../src/client/contexts/AccessibilityContext';

describe('saved accessibility settings', () => {
  const key = 'ringrift-accessibility-preferences';
  const defaults = {
    highContrastMode: false,
    colorVisionMode: 'normal',
    reducedMotion: false,
    largeText: false,
  };
  const mount = () => renderHook(useAccessibility, { wrapper: AccessibilityProvider });
  const saved = () => JSON.parse(localStorage.getItem(key) ?? 'null');
  const root = document.documentElement;

  afterEach(() => {
    jest.restoreAllMocks();
    localStorage.removeItem(key);
    root.classList.remove('reduce-motion', 'high-contrast', 'large-text');
    delete root.dataset.colorVision;
  });

  it.each([null, JSON.stringify(defaults), '{"largeText":true}'])(
    'leaves untouched settings alone on mount (%s)',
    (raw) => {
      if (raw !== null) localStorage.setItem(key, raw);
      const write = jest.spyOn(Storage.prototype, 'setItem');
      mount();
      expect(write).not.toHaveBeenCalledWith(key, expect.anything());
    }
  );

  it('keeps a larger text size saved in another tab when choosing a palette', () => {
    const first = mount();
    const second = mount();
    act(() => first.result.current.setPreference('largeText', true));
    act(() => second.result.current.setPreference('colorVisionMode', 'tritanopia'));
    expect(saved()).toEqual({ ...defaults, largeText: true, colorVisionMode: 'tritanopia' });
    act(() => first.result.current.resetPreferences());
    expect(saved()).toEqual(defaults);
  });

  it('saves both changes in one event', () => {
    const { result } = mount();
    act(() => {
      result.current.setPreference('highContrastMode', true);
      result.current.setPreference('largeText', true);
    });
    const next = { ...defaults, highContrastMode: true, largeText: true };
    expect(result.current).toMatchObject(next);
    expect(saved()).toEqual(next);
  });

  it.each(['false', 'true', 1, null, {}])(
    'ignores invalid switches (%p) without losing the palette',
    (value) => {
      localStorage.setItem(
        key,
        JSON.stringify({
          largeText: value,
          highContrastMode: value,
          reducedMotion: value,
          colorVisionMode: 'protanopia',
        })
      );
      const { result } = mount();
      const next = { ...defaults, colorVisionMode: 'protanopia' };
      expect(result.current).toMatchObject(next);
      for (const name of ['reduce-motion', 'large-text', 'high-contrast'])
        expect(root.classList.contains(name)).toBe(false);
      expect(saved()).toEqual(next);
    }
  );

  it.each(['unknown', 'constructor', '__proto__', 3, null])(
    'ignores invalid palette %p',
    (colorVisionMode) => {
      localStorage.setItem(key, JSON.stringify({ colorVisionMode, largeText: true }));
      const { result } = mount();
      expect(result.current).toMatchObject({ ...defaults, largeText: true });
      expect(root.dataset.colorVision).toBe('normal');
      expect(saved()).toEqual({ ...defaults, largeText: true });
    }
  );

  it.each(['{', '1', 'null', '["x"]'])('recovers from a broken record (%s)', (raw) => {
    localStorage.setItem(key, raw);
    expect(mount().result.current).toMatchObject(defaults);
    expect(saved()).toEqual(defaults);
  });

  it('never repairs over a more recent choice', () => {
    const newer = { ...defaults, largeText: true };
    localStorage.setItem(key, JSON.stringify(newer));
    jest.spyOn(Storage.prototype, 'getItem').mockReturnValueOnce('{');
    mount();
    expect(saved()).toEqual(newer);
  });

  it.each(['getItem', 'setItem'] as const)('allows local changes when %s fails', (method) => {
    const prior = { ...defaults, largeText: true };
    localStorage.setItem(key, JSON.stringify(prior));
    const failure = jest.spyOn(Storage.prototype, method).mockImplementation(() => {
      throw new Error('Storage unavailable');
    });
    const { result } = mount();
    act(() => result.current.setPreference('highContrastMode', true));
    expect(result.current.highContrastMode).toBe(true);
    act(() => result.current.resetPreferences());
    expect(result.current).toMatchObject(defaults);
    failure.mockRestore();
    expect(saved()).toEqual(prior);
  });

  it('applies system motion reduction without saving it as a choice', () => {
    const original = window.matchMedia;
    window.matchMedia = (query) => ({ ...original(query), matches: true });
    try {
      const { result } = mount();
      act(() => result.current.setPreference('largeText', true));
      expect(result.current.effectiveReducedMotion).toBe(true);
      expect(root.classList.contains('reduce-motion')).toBe(true);
      expect(saved().reducedMotion).toBe(false);
    } finally {
      window.matchMedia = original;
    }
  });
});
