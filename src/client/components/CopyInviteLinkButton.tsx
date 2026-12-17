import { useEffect, useState } from 'react';
import { Button } from './ui/Button';

export function CopyInviteLinkButton({ inviteCode }: { inviteCode: string }) {
  const url = window.location.origin + '/join/' + encodeURIComponent(inviteCode);
  const [copied, setCopied] = useState('');
  const [manual, setManual] = useState('');
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(''), 2000);
    return () => window.clearTimeout(timer);
  }, [copied]);
  async function copy() {
    try {
      await navigator.clipboard.writeText(url);
      setManual('');
      setCopied(url);
    } catch {
      setCopied('');
      setManual(url);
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
        {copied === url ? 'Copied!' : 'Copy Invite Link'}
      </Button>
      {manual === url && (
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
