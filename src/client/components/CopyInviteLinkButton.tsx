import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type SyntheticEvent,
} from 'react';
import {
  recheckStoredAccount,
  storedAccount,
  subscribeToStoredAccount,
} from '../utils/tokenAccount';
import { Button } from './ui/Button';

const MANUAL_LINK_DELAY_MS = 1500;

export function CopyInviteLinkButton({
  inviteCode,
  hostId,
}: {
  inviteCode: string;
  hostId: string;
}) {
  const account = useSyncExternalStore(subscribeToStoredAccount, storedAccount);
  if (!hostId || account !== hostId) return null;
  const url = window.location.origin + '/join/' + encodeURIComponent(inviteCode);
  return <InviteCopy key={JSON.stringify([hostId, url])} hostId={hostId} url={url} />;
}

// A click, native copy or delayed clipboard response can beat a storage event.
export function checkInviteOwner(hostId: string, event?: SyntheticEvent) {
  if (hostId && storedAccount() === hostId) return true;
  event?.preventDefault();
  event?.stopPropagation();
  recheckStoredAccount();
  return false;
}

function InviteCopy({ url, hostId }: { url: string; hostId: string }) {
  const latest = useRef(0);
  const [feedback, setFeedback] = useState<{ status: 'pending' | 'copied' } | null>(null);
  // Once shown, keep the input mounted even if permission is granted later.
  // The player may already be selecting the link.
  const [showLink, setShowLink] = useState(false);

  const button = useRef<HTMLButtonElement>(null);
  const manual = useRef<HTMLInputElement>(null);

  // The new field can land below the fold. Leave focus on Copy so Tab
  // selects the link, and don't scroll back after the player moves on.
  useLayoutEffect(() => {
    const trigger = button.current;
    if (!showLink || !trigger || document.activeElement !== trigger) return;
    const { top, bottom } = trigger.getBoundingClientRect();
    if (top < window.innerHeight && bottom >= 0) {
      manual.current?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }
  }, [showLink]);

  useEffect(() => {
    if (!feedback) return;
    const timer =
      feedback.status === 'copied'
        ? window.setTimeout(() => setFeedback(null), 2000)
        : window.setTimeout(() => {
            if (checkInviteOwner(hostId)) setShowLink(true);
          }, MANUAL_LINK_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [feedback, hostId]);

  async function copy(event: SyntheticEvent) {
    if (!checkInviteOwner(hostId, event)) return;
    const attempt = ++latest.current;
    setFeedback({ status: 'pending' });
    try {
      await navigator.clipboard.writeText(url);
      if (attempt === latest.current && checkInviteOwner(hostId)) setFeedback({ status: 'copied' });
    } catch {
      if (attempt === latest.current && checkInviteOwner(hostId)) {
        setFeedback(null);
        setShowLink(true);
      }
    }
  }
  return (
    <>
      <Button ref={button} type="button" variant="outline" onClick={copy}>
        {feedback?.status === 'copied' ? 'Link copied' : 'Copy the invite link'}
      </Button>
      <span className="sr-only" aria-live="polite">
        {showLink && 'The invite link is available below to copy manually.'}
      </span>
      {showLink && (
        <label className="grid gap-1">
          Select and copy this link
          <input
            ref={manual}
            className="min-h-11 w-full min-w-0 rounded-lg border-2 border-line bg-deep px-3"
            value={url}
            readOnly
            onCopyCapture={(event) => checkInviteOwner(hostId, event)}
            onFocus={(e) => e.currentTarget.select()}
          />
        </label>
      )}
    </>
  );
}
