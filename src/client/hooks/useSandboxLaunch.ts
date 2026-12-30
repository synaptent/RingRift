import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import { activeDialogOpener, isInTopDialog } from '../components/ui/Dialog';
import { useGameLaunch, type LaunchStage } from './useGameLaunch';

/** Own the staged launch and keyboard handoff from setup, the board or a replay to Cancel check. */
export function useSandboxLaunch() {
  const [launchStage, setLaunchStage] = useState<LaunchStage>(null);
  const [startingPreset, setStartingPreset] = useState(false);
  const [loadingPosition, setLoadingPosition] = useState(false);
  const setupFields = useRef<HTMLFieldSetElement>(null);
  const boardReset = useRef<HTMLButtonElement>(null);
  const boardFork = useRef<HTMLButtonElement>(null);
  const boardRematch = useRef<HTMLButtonElement>(null);
  const setupTrigger = useRef<HTMLButtonElement | null>(null);
  const cancelCheck = useRef<HTMLButtonElement>(null);
  const transferredFocus = useRef<HTMLButtonElement | null>(null);
  const isLaunchButton = useCallback(
    (button: HTMLButtonElement) =>
      button === boardReset.current ||
      button === boardFork.current ||
      button === boardRematch.current ||
      setupFields.current?.contains(button),
    []
  );
  const updateLaunchStage = useCallback(
    (stage: LaunchStage) => {
      // A disabled fieldset drops keyboard focus before the next layout effect.
      if (stage === 'checking') {
        const active = document.activeElement;
        setupTrigger.current =
          active instanceof HTMLButtonElement && isLaunchButton(active) ? active : null;
      }
      setLaunchStage(stage);
      if (!stage) {
        setStartingPreset(false);
        setLoadingPosition(false);
      }
    },
    [isLaunchButton]
  );
  const launch = useGameLaunch(updateLaunchStage);

  // Defer a previous result only once a position check actually starts.
  // The stage clears on cancellation even if the opponent never replies.
  const runPosition = useCallback(
    <T>(check: (signal: AbortSignal) => Promise<T>) =>
      launch.run((signal) => {
        const opener = activeDialogOpener();
        if (opener instanceof HTMLButtonElement) setupTrigger.current = opener;
        setLoadingPosition(true);
        return check(signal);
      }),
    [launch]
  );

  const transferFocus = useCallback(() => {
    transferredFocus.current = null;
    const trigger = setupTrigger.current;
    if (!launchStage) setupTrigger.current = null;
    if (!trigger?.isConnected) return;
    if (document.activeElement !== document.body && document.activeElement !== trigger) return;
    if (launchStage === 'creating') return;
    const target = launchStage === 'checking' ? cancelCheck.current : trigger;
    if (!target || !isInTopDialog(target)) return;
    transferredFocus.current = target;
    target.focus();
  }, [launchStage]);

  // A position picker gives focus back in its dialog cleanup. Wait for that
  // before moving to Cancel check. Keep immediate handoff for disabled setup controls.
  useLayoutEffect(() => {
    if (!loadingPosition) transferFocus();
  }, [loadingPosition, transferFocus]);
  useEffect(() => {
    if (loadingPosition) transferFocus();
  }, [loadingPosition, transferFocus]);

  // A held Enter or a Space release belongs to the old button. Accept the
  // first fresh press on the new one, leaving other setup controls alone.
  const guardSetupPress = (event: KeyboardEvent) => {
    // A fast failure may leave focus on the button that started the check.
    if (
      event.key === 'Enter' &&
      event.repeat &&
      (event.target === boardRematch.current || event.target === boardReset.current)
    ) {
      event.preventDefault();
      return;
    }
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
      runPosition,
      loadingPosition,
      fields: setupFields,
      boardRematch,
      boardReset,
      boardFork,
      cancelCheck,
      keys: { onKeyDownCapture: guardSetupPress, onKeyUpCapture: guardSetupPress },
    },
  };
}
