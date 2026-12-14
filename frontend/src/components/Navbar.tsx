"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  GitBranch,
  UploadCloud,
} from "lucide-react";
import { checkBackendHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Analytics Dashboard", icon: BarChart3 },
  { href: "/upload", label: "Profile & Upload", icon: UploadCloud },
  { href: "/roadmap", label: "DAG Roadmap", icon: GitBranch },
];

export function Navbar() {
  const pathname = usePathname();
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    checkBackendHealth()
      .then((res) => {
        if (active) {
          setBackendOnline(res.status === "ok");
        }
      })
      .catch(() => {
        if (active) {
          setBackendOnline(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-slate-900">
              SkillGap AI
            </p>
            <p className="text-xs text-slate-500">
              Student AST &amp; Semantic Readiness Analyzer
            </p>
          </div>
        </Link>

        <nav className="flex items-center gap-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700">
          <span
            className={`h-2 w-2 rounded-full ${
              backendOnline === true
                ? "bg-emerald-500"
                : backendOnline === false
                  ? "bg-rose-500"
                  : "bg-amber-400"
            }`}
          />
          <span>
            {backendOnline === true
              ? "FastAPI Online (:8000)"
              : backendOnline === false
                ? "FastAPI Unreachable (:8000)"
                : "Checking API..."}
          </span>
        </div>
      </div>
    </header>
  );
}
