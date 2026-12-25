import type { ReactNode } from 'react';
import { Outlet } from 'react-router-dom';
import { SiteNav } from './SiteNav';

/** Page frame: the site's navigation above one column of content. */
export default function Layout({ children }: { children?: ReactNode }) {
  return (
    <div className="min-h-screen bg-ground text-ink">
      <SiteNav />
      <main id="main-content" className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {children ?? <Outlet />}
      </main>
    </div>
  );
}
