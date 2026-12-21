import { useEffect, useRef, useState } from 'react';
import { Button } from './ui/Button';

export function CopyInviteLinkButton({ inviteCode }: { inviteCode: string }) {
  const url = window.location.origin + '/join/' + encodeURIComponent(inviteCode);
  return <InviteCopy key={url} url={url} />;
}

function InviteCopy({ url }: { url: string }) {
  const latest = useRef(0);
  const [feedback, setFeedback] = useState<{ copied: boolean } | null>(null);

  useEffect(() => {
    if (!feedback?.copied) return;
    const timer = window.setTimeout(() => setFeedback(null), 2000);
    return () => window.clearTimeout(timer);
  }, [feedback]);

  async function copy() {
    const attempt = ++latest.current;
    try {
      await navigator.clipboard.writeText(url);
      if (attempt === latest.current) setFeedback({ copied: true });
    } catch {
      if (attempt === latest.current) setFeedback({ copied: false });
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
        {feedback?.copied ? 'Copied!' : 'Copy Invite Link'}
      </Button>
      {feedback?.copied === false && (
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
