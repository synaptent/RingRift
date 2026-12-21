import { act, cleanup, fireEvent, renderHook } from '@testing-library/react';
import { SoundProvider, useSound } from '../../src/client/contexts/SoundContext';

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
