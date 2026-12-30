import { Button } from '../ui/Button';
import { ButtonLink } from '../ui/ButtonLink';
import { StatusBanner } from '../ui/StatusBanner';

interface SandboxWarningsProps {
  onlineWarning: string | null;
  onDismissOnline: () => void;
  stallWarning: string | null;
  onDismissStall: () => void;
  onCopyTrace: (() => Promise<void>) | undefined;
}

export function SandboxWarnings({
  onlineWarning,
  onDismissOnline,
  stallWarning,
  onDismissStall,
  onCopyTrace,
}: SandboxWarningsProps) {
  return (
    <>
      {onlineWarning && (
        <StatusBanner
          variant="warning"
          actions={
            <>
              <ButtonLink to="/lobby" target="_blank" rel="noopener noreferrer" size="sm">
                Check games in a new tab
              </ButtonLink>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                aria-label="Dismiss online game notice"
                onClick={onDismissOnline}
              >
                Dismiss
              </Button>
            </>
          }
        >
          {onlineWarning}
        </StatusBanner>
      )}

      {stallWarning && (
        <StatusBanner
          variant="warning"
          actions={
            <>
              {onCopyTrace && (
                <Button type="button" variant="outline" size="sm" onClick={onCopyTrace}>
                  Copy AI trace
                </Button>
              )}
              <Button type="button" variant="secondary" size="sm" onClick={onDismissStall}>
                Dismiss
              </Button>
            </>
          }
        >
          {stallWarning}
        </StatusBanner>
      )}
    </>
  );
}
