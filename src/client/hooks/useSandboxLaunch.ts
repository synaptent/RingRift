import { useCallback, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';
import { useGameLaunch, type LaunchStage } from './useGameLaunch';

/** Own the staged launch and keyboard handoff between setup and Cancel check. */
export function useSandboxLaunch() {
  const [launchStage, setLaunchStage] = useState<LaunchStage>(null);
  const [startingPreset, setStartingPreset] = useState(false);
  const setupFields = useRef<HTMLFieldSetElement>(null);
  const setupTrigger = useRef<HTMLButtonElement | null>(null);
  const cancelCheck = useRef<HTMLButtonElement>(null);
  const transferredFocus = useRef<HTMLButtonElement | null>(null);
  const updateLaunchStage = useCallback((stage: LaunchStage) => {
    // A disabled fieldset drops keyboard focus before the next layout effect.
    if (stage === 'checking') {
      const active = document.activeElement;
      setupTrigger.current =
        active instanceof HTMLButtonElement && setupFields.current?.contains(active)
          ? active
          : null;
    }
    setLaunchStage(stage);
    if (!stage) setStartingPreset(false);
  }, []);
  const launch = useGameLaunch(updateLaunchStage);

  useLayoutEffect(() => {
    transferredFocus.current = null;
    const trigger = setupTrigger.current;
    if (!launchStage) setupTrigger.current = null;
    if (!trigger || !setupFields.current?.contains(trigger)) return;
    if (document.activeElement !== document.body && document.activeElement !== trigger) return;
    if (launchStage === 'creating') return;
    const target = launchStage === 'checking' ? cancelCheck.current : trigger;
    transferredFocus.current = target;
    target?.focus();
  }, [launchStage]);

  // A held Enter or a Space release belongs to the old button. Accept the
  // first fresh press on the new one, leaving other setup controls alone.
  const guardSetupPress = (event: KeyboardEvent) => {
    if (event.target !== transferredFocus.current) return;
    if (event.key !== 'Enter' && event.key !== ' ') return;
    if (event.type === 'keyup' || event.repeat) event.preventDefault();
    else transferredFocus.current = null;
  };

  return {
    launch,
    launchStage,
    startingPreset,
    setStartingPreset,
    setup: {
      fields: setupFields,
      cancelCheck,
      keys: { onKeyDownCapture: guardSetupPress, onKeyUpCapture: guardSetupPress },
    },
  };
}
