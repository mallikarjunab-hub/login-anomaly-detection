"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Cpu, Database, FileText, LayoutGrid, LogOut, ShieldAlert, ShieldCheck, User, Users } from "lucide-react";
import { useSyncExternalStore } from "react";
import { auth } from "@/lib/api";
import { useSummary } from "@/lib/hooks";
import { fmtScore } from "@/lib/format";

const GROUPS = [
  { label: "Analysis", items: [
    { href: "/", label: "Overview", icon: LayoutGrid },
    { href: "/detections/", label: "Detections", icon: ShieldAlert },
    { href: "/users/", label: "User baselines", icon: Users },
  ] },
  { label: "Machine learning", items: [
    { href: "/datasets/", label: "Datasets", icon: Database },
    { href: "/models/", label: "Models & evaluation", icon: Cpu },
    { href: "/reports/", label: "Reports", icon: FileText },
  ] },
  { label: "Administration", items: [
    { href: "/accounts/", label: "Accounts", icon: User },
  ] },
];

/** Up to two initials for the avatar, from the account name (or the email before the @). */
export function initials(name: string): string {
  const parts = name.replace(/@.*/, "").split(/[\s._-]+/).filter(Boolean);
  return ((parts[0]?.[0] ?? "") + (parts.length > 1 ? parts[parts.length - 1][0] : parts[0]?.[1] ?? "")).toUpperCase() || "?";
}

/** Figma: Sidebar (Logo, Group labels, Nav items, Active model card, Account). */
export function Sidebar({ onSignOut }: { onSignOut: () => void }) {
  const path = usePathname() || "/";
  const summary = useSummary();
  const active = summary?.active_model;
  const expiresAt = useSyncExternalStore(auth.subscribe, auth.expiresAt, () => null);
  const account = useSyncExternalStore(auth.subscribe, auth.account, () => null);
  const ends = expiresAt ? `Session ends ${new Date(expiresAt * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}` : "Signed in";
  const norm = (p: string) => (p.endsWith("/") ? p : `${p}/`);
  return (
    <aside className="sidebar" aria-label="Main navigation">
      <div className="sidebar-logo">
        <span className="logo-mark" aria-hidden><ShieldCheck size={20} /></span>
        <div className="hide-compact">
          <div className="t-section" style={{ color: "var(--text-inverse)" }}>LAD Console</div>
          <div className="t-caption" style={{ color: "var(--text-sidebar)" }}>Login anomaly detection</div>
        </div>
      </div>
      <nav style={{ display: "contents" }}>
        {GROUPS.map((g) => (
          <div key={g.label} style={{ display: "contents" }}>
            <div className="sidebar-group t-overline hide-compact">{g.label}</div>
            {g.items.map(({ href, label, icon: Icon }) => {
              const current = href === "/" ? norm(path) === "/" : norm(path).startsWith(href);
              return (
                <Link key={href} href={href} className="nav-item" aria-current={current ? "page" : undefined} title={label}>
                  <Icon size={18} aria-hidden />
                  <span className="nav-label hide-compact">{label}</span>
                  {current ? <span className="nav-indicator hide-compact" aria-hidden /> : null}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>
      <div className="sidebar-spacer" />
      <div className="active-model hide-compact">
        <div className="active-model-row">
          <span className={`live-dot${active ? "" : " off"}`} aria-hidden />
          <span className="t-overline">{active ? "Active model" : "No active model"}</span>
        </div>
        {active ? (
          <>
            <div className="t-mono" style={{ color: "var(--text-inverse)" }}>{active.version}</div>
            <div className="t-caption" style={{ color: "var(--text-sidebar)" }}>
              {active.models === "isolation_forest" ? "Isolation Forest only" : active.models === "autoencoder" ? "Autoencoder only"
                : `Hybrid IF + AE · α ${active.alpha?.toFixed(2) ?? "—"}`} · τ {fmtScore(active.threshold)}
            </div>
          </>
        ) : (
          <div className="t-caption" style={{ color: "var(--text-sidebar)" }}>Train a model under Models &amp; evaluation.</div>
        )}
      </div>
      <div className="account">
        <span className="avatar" aria-hidden>{account ? initials(account.name) : "AD"}</span>
        <div className="hide-compact grow" style={{ minWidth: 0 }} title={ends}>
          <div className="t-small-strong ellipsis" style={{ color: "var(--text-inverse)" }}>{account?.name ?? "Administrator"}</div>
          <div className="t-caption ellipsis" style={{ color: "var(--text-sidebar)" }}>{account?.email ?? ends}</div>
        </div>
        <button type="button" className="account-signout hide-compact" onClick={onSignOut} title="Sign out" aria-label="Sign out">
          <LogOut size={16} />
        </button>
      </div>
    </aside>
  );
}
