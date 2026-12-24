import type { ReactNode } from 'react';
import { SiteNav } from './SiteNav';

export const accountLinkClasses = 'font-bold underline underline-offset-4 hover:decoration-accent';
export const accountLabelClasses = 'mb-1 block font-medium';

/** Frame for the short account forms: one narrow column under the site's navigation. */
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
      <main id="main-content" className="mx-auto max-w-md px-4 pt-6 pb-16 sm:pt-14">
        <h1 className="text-4xl leading-none font-extrabold">{title}</h1>
        {intro && <div className="mt-3 text-soft">{intro}</div>}
        <div className="mt-7">{children}</div>
      </main>
    </div>
  );
}
