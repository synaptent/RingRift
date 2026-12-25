import { useEffect, useRef, useState } from 'react';

const MANUAL_LINK_DELAY_MS = 1500;
export const CHALLENGE_PATH = '/sandbox?preset=sq8-1h-1ai';

interface CopyOptions {
  share?: Pick<ShareData, 'title' | 'text'>;
  fallback?: (url: string) => boolean;
}

/** One link per mounted control. Key the control by path when changing rooms. */
export function useLinkCopy(path: string, { share, fallback }: CopyOptions = {}) {
  const [copied, setCopied] = useState(false);
  const [manualLink, setManualLink] = useState<string | null>(null);
  const latest = useRef(0);
  const timer = useRef<number | undefined>(undefined);

  useEffect(
    () => () => {
      latest.current++;
      window.clearTimeout(timer.current);
    },
    []
  );

  async function copy() {
    const url = window.location.origin + path;
    const attempt = ++latest.current;
    window.clearTimeout(timer.current);
    setCopied(false);

    // The native share sheet can stay open as long as the player wants.
    if (share && navigator.share) {
      try {
        await navigator.share({ ...share, url });
        return;
      } catch (error) {
        if (attempt !== latest.current) return;
        if (error && typeof error === 'object' && 'name' in error && error.name === 'AbortError')
          return;
      }
    }

    let attemptSlow = false;
    timer.current = window.setTimeout(() => {
      if (attempt !== latest.current) return;
      attemptSlow = true;
      setManualLink(url);
    }, MANUAL_LINK_DELAY_MS);
    try {
      await navigator.clipboard.writeText(url);
    } catch {
      if (attempt !== latest.current) return;
      window.clearTimeout(timer.current);
      // Once the player may be copying manually, never change their selection
      // or launch a second clipboard operation on a late refusal.
      if (attemptSlow || !fallback?.(url)) {
        setManualLink(url);
        return;
      }
    }
    if (attempt !== latest.current) return;
    window.clearTimeout(timer.current);
    if (!attemptSlow) setManualLink(null);
    setCopied(true);
    timer.current = window.setTimeout(() => setCopied(false), 2000);
  }

  return { copy, copied, manualLink };
}
