"use client";

import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { api, ApiError } from "@/lib/api";
import type { LoginResponse } from "@/lib/types";
import { Button } from "@/components/ui/Button";
import { TextField } from "@/components/ui/Field";
import { Notice } from "@/components/ui/Notice";

const EMAIL = /^[^@\s]+@[^@\s.]+(\.[^@\s.]+)+$/;

/** Figma: 06 · Sign in. Email + password are exchanged for a short-lived access token; the password is not kept. */
export function SignIn({ onSuccess, expired }: { onSuccess: (session: LoginResponse) => void; expired?: boolean }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({});
  const [error, setError] = useState<string | null>(expired ? "Your session expired or was ended. Sign in again." : null);
  const [busy, setBusy] = useState(false);
  // version, session length and whether any account exists come from the server (GET /health is public)
  const [server, setServer] = useState<{ version: string; session_minutes: number; accounts_configured: boolean | null } | null>(null);
  useEffect(() => { api.health().then(setServer).catch(() => setServer(null)); }, []);
  const submit = async () => {
    const e = email.trim();
    const found = {
      email: !e ? "Enter your email." : !EMAIL.test(e) ? "Enter a valid email address, like name@example.com." : undefined,
      password: !password ? "Enter your password." : undefined,
    };
    setErrors(found);
    if (found.email || found.password) return;
    setBusy(true); setError(null);
    try {
      onSuccess(await api.signIn(e, password));
    } catch (err) {
      setPassword("");
      setError(err instanceof ApiError && err.status === 401 ? "Email or password is incorrect."
        : err instanceof ApiError && err.status === 429 ? "Too many failed attempts. Wait a few minutes and try again."
        : err instanceof Error ? err.message : "Sign in failed.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <main className="signin">
      <form className="card signin-card" onSubmit={(ev) => { ev.preventDefault(); submit(); }} noValidate>
        <div className="hstack">
          <span className="logo-mark" style={{ width: 40, height: 40 }} aria-hidden><ShieldCheck size={22} /></span>
          <div>
            <div className="t-card-title">LAD Console</div>
            <div className="t-caption c-secondary">Login anomaly detection</div>
          </div>
        </div>
        <div>
          <h1 className="t-page-title" style={{ margin: "0 0 6px" }}>Sign in</h1>
          <p className="t-small c-secondary" style={{ margin: 0 }}>Sign in with your email and password. Detection data is restricted to administrators.</p>
        </div>
        {server?.accounts_configured === false ? (
          <Notice tone="warning">
            No account exists yet. On the server, create the first one with{" "}
            <span className="t-mono">make create-admin</span>, then sign in with that email and password.
          </Notice>
        ) : null}
        <TextField label="Email" type="email" autoComplete="username" inputMode="email" value={email}
          onChange={(ev) => setEmail(ev.target.value)} error={errors.email ?? null} />
        <TextField label="Password" type="password" autoComplete="current-password" value={password}
          onChange={(ev) => setPassword(ev.target.value)} error={errors.password ?? error}
          hint="Forgot it? Another administrator can reset it in Accounts." />
        <Button variant="primary" type="submit" block loading={busy}>Sign in</Button>
        <Notice>
          Your session lasts {server ? `${server.session_minutes} minutes` : "a limited time"} in this browser tab. Your password is never stored in the browser. Scripts and the command line keep using the API key.
        </Notice>
      </form>
      <div className="t-caption c-muted">Hybrid Isolation Forest + Autoencoder{server ? ` · v${server.version}` : ""}</div>
    </main>
  );
}
