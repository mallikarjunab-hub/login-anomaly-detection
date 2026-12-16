"use client";

import { useCallback, useEffect, useState, useSyncExternalStore, type ReactNode } from "react";
import { auth, onUnauthorized } from "@/lib/api";
import { refreshSummary } from "@/lib/hooks";
import { ToastProvider } from "@/components/ui/Toast";
import { PageHeaderProvider } from "./PageHeader";
import { Sidebar } from "./Sidebar";
import { SignIn } from "./SignIn";
import { TopBar } from "./TopBar";

type AuthState = "checking" | "signed-out" | "expired" | "signed-in";

/** Auth gate + Figma shell (Sidebar 248 + Main: Top bar 76 + Content). */
export function AppShell({ children }: { children: ReactNode }) {
  // null while prerendering (no sessionStorage): render the neutral "checking" screen, then the real state.
  const hasToken = useSyncExternalStore(auth.subscribe, () => auth.get() !== null, () => null);
  const [expired, setExpired] = useState(false);
  const state: AuthState = hasToken === null ? "checking" : hasToken ? "signed-in" : expired ? "expired" : "signed-out";

  useEffect(() => onUnauthorized(() => { setExpired(true); auth.clear(); }), []);

  // Sign out when the access token expires, instead of waiting for the next request to fail.
  useEffect(() => {
    const exp = state === "signed-in" ? auth.expiresAt() : null;
    if (exp === null) return;
    const t = setTimeout(() => { setExpired(true); auth.clear(); }, Math.max(0, exp * 1000 - Date.now()));
    return () => clearTimeout(t);
  }, [state]);

  useEffect(() => {
    if (state !== "signed-in") return;
    refreshSummary();
    const t = setInterval(refreshSummary, 15000);
    return () => clearInterval(t);
  }, [state]);

  const signOut = useCallback(() => { setExpired(false); auth.clear(); }, []);

  if (state === "checking") return <div className="signin" aria-busy="true" />;
  if (state !== "signed-in") {
    return <SignIn expired={state === "expired"} onSuccess={(s) => { setExpired(false); auth.set(s.access_token, s.expires_at, s.account); }} />;
  }
  return (
    <ToastProvider>
      <PageHeaderProvider>
        <a className="skip-link" href="#main">Skip to content</a>
        <div className="shell">
          <Sidebar onSignOut={signOut} />
          <div className="main">
            <TopBar />
            <main className="content" id="main" tabIndex={-1}>{children}</main>
          </div>
        </div>
      </PageHeaderProvider>
    </ToastProvider>
  );
}
