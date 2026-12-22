import { useEffect, useRef, useState } from 'react';
import { Button } from './ui/Button';

const MANUAL_LINK_DELAY_MS = 1500;

export function CopyInviteLinkButton({ inviteCode }: { inviteCode: string }) {
  const url = window.location.origin + '/join/' + encodeURIComponent(inviteCode);
  return <InviteCopy key={url} url={url} />;
}

function InviteCopy({ url }: { url: string }) {
  const latest = useRef(0);
  const [feedback, setFeedback] = useState<{ status: 'pending' | 'copied' } | null>(null);
  // Once shown, keep the input mounted even if permission is granted later.
  // The player may already be selecting the link.
  const [showLink, setShowLink] = useState(false);

  useEffect(() => {
    if (!feedback) return;
    const timer =
      feedback.status === 'copied'
        ? window.setTimeout(() => setFeedback(null), 2000)
        : window.setTimeout(() => setShowLink(true), MANUAL_LINK_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [feedback]);

  async function copy() {
    const attempt = ++latest.current;
    setFeedback({ status: 'pending' });
    try {
      await navigator.clipboard.writeText(url);
      if (attempt === latest.current) setFeedback({ status: 'copied' });
    } catch {
      if (attempt === latest.current) {
        setFeedback(null);
        setShowLink(true);
      }
    }
  }
  return (
    <>
      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={copy}
        title="Copy invite link to clipboard"
      >
        {feedback?.status === 'copied' ? 'Copied!' : 'Copy Invite Link'}
      </Button>
      {showLink && (
        <label className="block text-sm text-slate-200">
          Select and copy this link
          <input
            className="w-full min-w-0 rounded bg-slate-900 p-2"
            value={url}
            readOnly
            onFocus={(e) => e.currentTarget.select()}
          />
        </label>
      )}
    </>
  );
}
