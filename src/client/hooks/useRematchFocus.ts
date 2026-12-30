import { useActionFocus } from './useActionFocus';

export function useRematchFocus() {
  const { titleRef, trackAction } = useActionFocus();
  return { titleRef, trackRematch: trackAction };
}
