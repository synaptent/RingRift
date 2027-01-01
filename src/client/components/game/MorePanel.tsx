import type { ReactNode } from 'react';

export interface MorePanelProps {
  open: boolean;
  onToggle: (open: boolean) => void;
  children: ReactNode;
  testId: string;
}

/** Everything a player rarely needs during a game, folded away until asked for. */
export function MorePanel({ open, onToggle, children, testId }: MorePanelProps) {
  return (
    <details
      className="group"
      open={open}
      onToggle={(event) => {
        if (event.currentTarget.open !== open) onToggle(event.currentTarget.open);
      }}
      data-testid={testId}
    >
      <summary
        data-game-more=""
        className="flex min-h-11 cursor-pointer items-center gap-2 rounded-xl px-1 font-display font-bold select-none marker:content-none hover:underline [&::-webkit-details-marker]:hidden"
      >
        <svg
          viewBox="0 0 20 20"
          className="h-5 w-5 transition-transform group-open:rotate-90"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="m7 4 6 6-6 6" />
        </svg>
        More
      </summary>
      {open && <div className="grid gap-6 pt-3 [&>*]:min-w-0">{children}</div>}
    </details>
  );
}

/** One titled group inside the "More" panel. */
export function MoreSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid gap-2">
      <h3 className="text-lg">{title}</h3>
      {children}
    </section>
  );
}
