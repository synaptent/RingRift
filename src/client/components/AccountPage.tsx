import type { ReactNode } from 'react';
import { HeroBoardIllustration } from './landing/HeroBoardIllustration';
import { SiteNav } from './SiteNav';

export const accountLinkClasses = 'font-bold underline underline-offset-4 hover:decoration-accent';
export const accountLabelClasses = 'mb-1 block font-medium';

/** Frame for the short account forms: one narrow column, beside a board where there is room. */
export function AccountPage({
  title,
  intro,
  children,
}: {
  title: string;
  intro?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="min-h-screen bg-ground text-ink">
      <SiteNav />
      <div className="mx-auto grid max-w-md gap-x-20 px-4 lg:max-w-6xl lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
        <main id="main-content" className="pt-6 pb-16 sm:pt-14">
          <h1 className="text-4xl leading-none font-extrabold">{title}</h1>
          {intro && <div className="mt-3 text-soft">{intro}</div>}
          <div className="mt-7">{children}</div>
        </main>
        <HeroBoardIllustration className="hidden w-full max-w-xl pt-14 lg:block" />
      </div>
    </div>
  );
}
