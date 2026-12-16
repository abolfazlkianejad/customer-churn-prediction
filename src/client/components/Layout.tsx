import type { ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  FileSpreadsheet,
  Menu,
  UserSearch,
  X,
} from 'lucide-react';
import { useEffect, useState } from 'react';

export type PageId = 'overview' | 'status' | 'customer' | 'batch' | 'model';

interface LayoutProps {
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: typeof BarChart3 }> = [
  { id: 'overview', label: 'Overview', icon: BarChart3 },
  { id: 'status', label: 'API Status', icon: Activity },
  { id: 'customer', label: 'Customer Prediction', icon: UserSearch },
  { id: 'batch', label: 'Batch Prediction', icon: FileSpreadsheet },
  { id: 'model', label: 'Model Information', icon: Cpu },
];

export function Layout({ activePage, onSelectPage, children }: LayoutProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileOpen]);

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[#262730] px-4 py-6 text-[#FAFAFA]">
      <div className="mb-4">
        <h2 className="text-xl font-bold tracking-tight text-[#FAFAFA]">SmartPredict</h2>
        <p className="mt-0.5 text-xs text-[#A3A8B8]">Customer Churn Prediction</p>
      </div>

      <hr className="my-3 border-[#3B3D4A]" />

      <nav className="space-y-1" aria-label="Dashboard navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-current={active ? 'page' : undefined}
              onClick={() => {
                onSelectPage(item.id);
                setMobileOpen(false);
              }}
              className={`flex w-full items-center gap-3 whitespace-nowrap rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4C78A8] ${
                active
                  ? 'border border-[#4C78A8]/50 bg-[#4C78A8]/25 text-white'
                  : 'text-[#D0D4E0] hover:bg-[#31333F] hover:text-white'
              }`}
            >
              <Icon className="h-4 w-4 shrink-0 text-[#4C78A8]" aria-hidden="true" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <hr className="my-4 border-[#3B3D4A]" />

      <p className="text-xs leading-relaxed text-[#A3A8B8]">
        React Dashboard → Server Proxy → Production FastAPI → SmartPredict Core. API keys remain
        server-side; no model artifacts are loaded in the browser.
      </p>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#0E1117] text-[#FAFAFA]">
      <aside className="hidden w-64 shrink-0 border-r border-[#2E303D] lg:block">
        <div className="sticky top-0 h-screen overflow-y-auto">{sidebarContent}</div>
      </aside>

      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
        >
          <div
            className="fixed inset-0 bg-black/60"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-50 w-64 max-w-[80vw] border-r border-[#2E303D]">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded p-1.5 text-[#A3A8B8] hover:bg-[#31333F] hover:text-white focus-visible:outline-2 focus-visible:outline-[#4C78A8]"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
            {sidebarContent}
          </div>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-[#2E303D] bg-[#0E1117] px-4 py-3 lg:hidden">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-md border border-[#3B3D4A] bg-[#262730] p-2 text-[#FAFAFA] hover:bg-[#31333F] focus-visible:outline-2 focus-visible:outline-[#4C78A8]"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <span className="font-semibold">SmartPredict</span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-8">{children}</main>
      </div>
    </div>
  );
}
