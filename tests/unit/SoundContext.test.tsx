import { act, cleanup, fireEvent, renderHook } from '@testing-library/react';
import { SoundProvider, useSound } from '../../src/client/contexts/SoundContext';

describe('independent sound preferences across tabs', () => {
  const key = 'ringrift-sound-preferences';
  const initial = { muted: false, volume: 0.5, turnStartSound: true };
  const mount = () => renderHook(useSound, { wrapper: SoundProvider });
  const saved = () => JSON.parse(localStorage.getItem(key) ?? 'null');

  afterEach(() => {
    jest.restoreAllMocks();
    localStorage.removeItem(key);
  });

  it.each([null, JSON.stringify(initial)])(
    'does not rewrite untouched settings on mount (%s)',
    (raw) => {
      if (raw) localStorage.setItem(key, raw);
      const write = jest.spyOn(Storage.prototype, 'setItem');
      mount();
      expect(write).not.toHaveBeenCalledWith(key, expect.anything());
    }
  );

  it('keeps mute and turn alerts set in another tab when saving volume', () => {
    const first = mount();
    const second = mount();
    act(() => {
      first.result.current.toggleMute();
      first.result.current.setPreference('turnStartSound', false);
      second.result.current.setVolume(0.3);
    });
    expect(saved()).toEqual({ muted: true, volume: 0.3, turnStartSound: false });
    expect(second.result.current).toMatchObject({ ...initial, volume: 0.3 });
    expect(first.result.current.volume).toBe(0.5);
  });

  it('retains a newer volume when toggling mute twice in one event', () => {
    const { result } = mount();
    localStorage.setItem(key, JSON.stringify({ ...initial, volume: 0.7 }));
    act(() => {
      result.current.toggleMute();
      result.current.toggleMute();
    });
    expect(result.current.muted).toBe(false);
    expect(saved()).toEqual({ ...initial, volume: 0.7 });
  });

  it('writes turn alert changes even when unmounted in the same event', () => {
    const { result, unmount } = mount();
    act(() => {
      result.current.setPreference('turnStartSound', false);
      unmount();
    });
    expect(saved()).toEqual({ ...initial, turnStartSound: false });
  });

  it('ignores invalid settings without overwriting newer values', () => {
    const { result } = mount();
    localStorage.setItem(key, JSON.stringify({ ...initial, volume: 0.7 }));
    act(() => result.current.setPreference('volume', NaN));
    expect(result.current.volume).toBe(0.5);
    expect(saved()).toEqual({ ...initial, volume: 0.7 });
  });

  it('uses local values to recover a corrupt record on a deliberate edit', () => {
    const { result } = mount();
    act(() => result.current.setVolume(0.25));
    localStorage.setItem(key, '{');
    act(() => result.current.setPreference('turnStartSound', false));
    expect(saved()).toEqual({ ...initial, volume: 0.25, turnStartSound: false });
  });

  it.each(['getItem', 'setItem'] as const)(
    'still responds locally when %s is unavailable',
    (method) => {
      localStorage.setItem(key, JSON.stringify({ ...initial, volume: 0.7 }));
      const failure = jest.spyOn(Storage.prototype, method).mockImplementation(() => {
        throw new Error('unavailable');
      });
      const { result } = mount();
      act(() => {
        result.current.toggleMute();
        result.current.setVolume(0.4);
      });
      expect(result.current).toMatchObject({ muted: true, volume: 0.4 });
      failure.mockRestore();
      expect(saved()).toEqual({ ...initial, volume: 0.7 });
    }
  );
});

describe('sound playback lifecycle', () => {
  const original = Object.getOwnPropertyDescriptor(window, 'AudioContext');
  const tones = [
    ['chain_capture', 100],
    ['turn_start', 150],
    ['line_formed', 200],
  ] as const;

  beforeEach(() => {
    jest.useFakeTimers();
    localStorage.removeItem('ringrift-sound-preferences');
  });
  afterEach(() => {
    cleanup();
    jest.useRealTimers();
    if (original) Object.defineProperty(window, 'AudioContext', original);
    else Reflect.deleteProperty(window, 'AudioContext');
    localStorage.removeItem('ringrift-sound-preferences');
  });

  function setup() {
    const level = jest.fn();
    const audio = {
      state: 'running',
      currentTime: 0,
      destination: {},
      createOscillator: jest.fn(() => ({
        frequency: { setValueAtTime: jest.fn(), exponentialRampToValueAtTime: jest.fn() },
        connect: jest.fn(),
        start: jest.fn(),
        stop: jest.fn(),
      })),
      createGain: () => ({
        gain: { setValueAtTime: level, exponentialRampToValueAtTime: jest.fn() },
        connect: jest.fn(),
      }),
      close: jest.fn(async () => {}),
      resume: jest.fn(async () => {}),
    };
    const constructor = jest.fn(() => audio);
    Object.defineProperty(window, 'AudioContext', { value: constructor, configurable: true });
    const hook = renderHook(useSound, { wrapper: SoundProvider });
    fireEvent.click(document);
    expect(hook.result.current.audioAvailable).toBe(true);
    return { ...hook, audio, level, constructor };
  }

  it.each(tones)('keeps the original delay for %s', (effect, delay) => {
    const { result, audio } = setup();
    result.current.playSound(effect);
    jest.advanceTimersByTime(delay - 1);
    expect(audio.createOscillator).toHaveBeenCalledTimes(1);
    jest.advanceTimersByTime(1);
    expect(audio.createOscillator).toHaveBeenCalledTimes(2);
    expect(jest.getTimerCount()).toBe(0);
  });

  it.each(tones)('cancels the second tone for %s on mute', (effect, delay) => {
    const { result, audio } = setup();
    result.current.playSound(effect);
    act(() => result.current.toggleMute());
    act(() => result.current.toggleMute());
    jest.advanceTimersByTime(delay);
    expect(audio.createOscillator).toHaveBeenCalledTimes(1);
    result.current.playSound('move');
    expect(audio.createOscillator).toHaveBeenCalledTimes(2);
  });

  it('stays silent for old callbacks and cancels all overlaps while muted', () => {
    const { result, audio } = setup();
    const { playSound } = result.current;
    tones.forEach(([effect]) => playSound(effect));
    act(() => result.current.setPreference('muted', true));
    playSound('move');
    jest.runOnlyPendingTimers();
    expect(audio.createOscillator).toHaveBeenCalledTimes(3);
  });

  it('does not queue audio at zero volume', () => {
    const { result, audio } = setup();
    result.current.playSound('turn_start');
    act(() => result.current.setVolume(0));
    result.current.playSound('chain_capture');
    expect(jest.getTimerCount()).toBe(0);
    expect(audio.createOscillator).toHaveBeenCalledTimes(1);
  });

  it('uses the current nonzero level on the next tone', () => {
    const { result, level } = setup();
    result.current.playSound('turn_start');
    act(() => result.current.setVolume(0.25));
    jest.advanceTimersByTime(150);
    expect(level).toHaveBeenLastCalledWith(0.1, 0);
  });

  it('disposes the context, listeners and pending tones on shutdown', () => {
    const { result, unmount, audio, constructor } = setup();
    const { playSound } = result.current;
    playSound('turn_start');
    playSound('line_formed');
    unmount();
    expect(jest.getTimerCount()).toBe(0);
    fireEvent.click(document);
    playSound('move');
    jest.advanceTimersByTime(201);
    expect(audio.createOscillator).toHaveBeenCalledTimes(2);
    expect(audio.close).toHaveBeenCalledTimes(1);
    expect(constructor).toHaveBeenCalledTimes(1);
  });

  it('handles synchronous shutdown errors and blocked resume requests', () => {
    const { result, audio, unmount } = setup();
    audio.state = 'suspended';
    audio.resume.mockRejectedValue(new Error('Autoplay denied'));
    fireEvent.click(document);
    result.current.playSound('move');
    expect(audio.resume).toHaveBeenCalledTimes(2);
    audio.close.mockImplementationOnce(() => {
      throw new Error('Device already gone');
    });
    expect(unmount).not.toThrow();
  });

  it('isolates a delayed audio failure and a rejected close', () => {
    const { result, audio, unmount } = setup();
    result.current.playSound('chain_capture');
    audio.createOscillator.mockImplementationOnce(() => {
      throw new Error('Audio interrupted');
    });
    expect(() => jest.advanceTimersByTime(100)).not.toThrow();
    audio.close.mockRejectedValueOnce(new Error('Already closed'));
    unmount();
  });
});
