"use client";

import { useState, useSyncExternalStore } from "react";
import { KeyRound, UserPlus } from "lucide-react";
import { api, ApiError, auth } from "@/lib/api";
import { useAsync, useServerLimits } from "@/lib/hooks";
import { fmtDateTime } from "@/lib/format";
import type { Account } from "@/lib/types";
import { usePageHeader } from "@/components/layout/PageHeader";
import { initials } from "@/components/layout/Sidebar";
import { ConfirmModal } from "@/components/features/ConfirmModal";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardHeader } from "@/components/ui/Card";
import { TextField } from "@/components/ui/Field";
import { Modal } from "@/components/ui/Modal";
import { Notice } from "@/components/ui/Notice";
import { EmptyState, ErrorState, LoadingCard } from "@/components/ui/States";
import { useToast } from "@/components/ui/Toast";

const EMAIL = /^[^@\s]+@[^@\s.]+(\.[^@\s.]+)+$/;
/** Early check against the server's own minimum (GET /health); the server enforces it either way. */
function usePasswordRule() {
  const min = useServerLimits()?.min_password_length;
  const error = (p: string) => (min && p.length < min ? `At least ${min} characters.` : p && !p.trim() ? "Not only spaces." : !p ? "Enter a password." : null);
  const hint = min ? `At least ${min} characters.` : "Use a long password.";
  return { error, hint };
}

/** Figma: 08 · Accounts. Everyone with an account is an administrator. */
export default function AccountsPage() {
  usePageHeader("Administration", "Accounts");
  const toast = useToast();
  const list = useAsync(() => api.accounts(), []);
  const me = useSyncExternalStore(auth.subscribe, auth.account, () => null);
  const [adding, setAdding] = useState(false);
  const [resetting, setResetting] = useState<Account | null>(null);
  const [disabling, setDisabling] = useState<Account | null>(null);
  const [changing, setChanging] = useState(false);

  const setActive = async (a: Account, active: boolean) => {
    try {
      await api.updateAccount(a.id, { active });
      toast.success(active ? `${a.name} can sign in again.` : `${a.name} is disabled and has been signed out.`);
      list.reload();
    } catch (e) { toast.error(e); throw e; }
  };

  return (
    <div className="row row-2-1">
      <Card>
        <CardHeader title="Accounts" subtitle="People who can sign in · every account is an administrator"
          action={<Button variant="primary" icon={<UserPlus size={16} />} onClick={() => setAdding(true)}>Add account</Button>} />
        {list.error ? <ErrorState error={list.error} onRetry={list.reload} />
          : !list.data ? <LoadingCard lines={4} />
          : list.data.length === 0 ? <EmptyState title="No accounts yet" text="Add the first account, or create one on the server with make create-admin." />
          : (
          <ul className="list" aria-label="Accounts" style={{ margin: 0, padding: 0, listStyle: "none" }}>
            {list.data.map((a) => {
              const mine = me?.id === a.id;
              return (
                <li key={a.id} className="list-row">
                  <span className="avatar" aria-hidden>{initials(a.name)}</span>
                  <div className="grow" style={{ minWidth: 0 }}>
                    <div className="t-small-strong ellipsis">{a.name}{mine ? " (you)" : ""}</div>
                    <div className="t-caption c-secondary ellipsis">
                      {a.email} · {mine ? "signed in now" : a.last_login_at ? `last sign-in ${fmtDateTime(a.last_login_at)}` : "never signed in"}
                    </div>
                  </div>
                  <Badge tone={a.active ? "normal" : "neutral"}>{a.active ? "Active" : "Disabled"}</Badge>
                  {mine ? null : (
                    <span className="hstack-8">
                      <button type="button" className="btn-link" onClick={() => setResetting(a)} aria-label={`Reset password of ${a.name}`}>Reset password</button>
                      {a.active
                        ? <button type="button" className="btn-link" onClick={() => setDisabling(a)} aria-label={`Disable ${a.name}`}>Disable</button>
                        : <button type="button" className="btn-link" onClick={() => setActive(a, true).catch(() => {})} aria-label={`Enable ${a.name}`}>Enable</button>}
                    </span>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </Card>

      <Card>
        <CardHeader title="Your account" subtitle={me ? `Signed in as ${me.name}` : "Signed in with the API key"} />
        {me ? (
          <>
            <div>
              <div className="t-small-strong">{me.name}</div>
              <div className="t-caption c-secondary">{me.email} · administrator</div>
            </div>
            <div><Button icon={<KeyRound size={16} />} onClick={() => setChanging(true)}>Change password</Button></div>
          </>
        ) : <span className="t-caption c-secondary">This session was opened with the API key, which has no password. Sign in with an account to change a password.</span>}
        <Notice>Changing your password signs out your other sessions. Scripts and the command line do not use passwords: they use the API key (<span className="t-mono">python -m app.cli api-key</span>).</Notice>
      </Card>

      {adding ? <AddAccountModal onClose={() => setAdding(false)} onDone={(a) => { setAdding(false); toast.success(`${a.name} can now sign in with ${a.email}.`); list.reload(); }} /> : null}
      {resetting ? <ResetPasswordModal account={resetting} onClose={() => setResetting(null)}
        onDone={() => { toast.success(`Password reset for ${resetting.name}. Their sessions have ended; give them the new password.`); setResetting(null); list.reload(); }} /> : null}
      {disabling ? (
        <ConfirmModal title={`Disable ${disabling.name}?`} confirmLabel="Disable account" onClose={() => setDisabling(null)}
          text={`${disabling.email} will be signed out now and cannot sign in until an administrator enables the account again. Nothing they created is deleted.`}
          onConfirm={() => setActive(disabling, false)} />
      ) : null}
      {changing ? <ChangePasswordModal onClose={() => setChanging(false)} onDone={() => { setChanging(false); toast.success("Password changed. Your other sessions have ended."); }} /> : null}
    </div>
  );
}

function serverError(e: unknown): string {
  return e instanceof ApiError ? e.message : e instanceof Error ? e.message : "Something went wrong.";
}

function AddAccountModal({ onClose, onDone }: { onClose: () => void; onDone: (a: Account) => void }) {
  const rule = usePasswordRule();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [touched, setTouched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const errs = {
    name: !name.trim() ? "Enter a name." : null,
    email: !EMAIL.test(email.trim()) ? "Enter a valid email address." : null,
    password: rule.error(password),
  };
  const submit = async () => {
    setTouched(true);
    if (errs.name || errs.email || errs.password) return;
    setBusy(true); setError(null);
    try { onDone(await api.createAccount({ name: name.trim(), email: email.trim(), password })); }
    catch (e) { setError(serverError(e)); } finally { setBusy(false); }
  };
  return (
    <Modal title="Add account" subtitle="The new person signs in with this email and password" onClose={onClose}
      actions={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={submit}>Add account</Button></>}>
      <form className="stack" style={{ gap: 14 }} onSubmit={(e) => { e.preventDefault(); submit(); }} noValidate>
        <TextField label="Name" value={name} maxLength={80} autoComplete="off" onChange={(e) => setName(e.target.value)} error={touched ? errs.name : null} />
        <TextField label="Email" type="email" value={email} maxLength={254} autoComplete="off" onChange={(e) => setEmail(e.target.value)} error={touched ? errs.email : null} />
        <TextField label="Temporary password" type="password" value={password} autoComplete="new-password" onChange={(e) => setPassword(e.target.value)}
          error={touched ? errs.password : null} hint={`${rule.hint} Give it to the person privately; they can change it under Accounts.`} />
        {error ? <Notice tone="danger">{error}</Notice> : null}
      </form>
    </Modal>
  );
}

function ResetPasswordModal({ account, onClose, onDone }: { account: Account; onClose: () => void; onDone: () => void }) {
  const rule = usePasswordRule();
  const [password, setPassword] = useState("");
  const [touched, setTouched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const submit = async () => {
    setTouched(true);
    if (rule.error(password)) return;
    setBusy(true); setError(null);
    try { await api.updateAccount(account.id, { password }); onDone(); } catch (e) { setError(serverError(e)); } finally { setBusy(false); }
  };
  return (
    <Modal title="Reset password" subtitle={`${account.name} · ${account.email}`} onClose={onClose}
      actions={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={submit}>Reset password</Button></>}>
      <form className="stack" style={{ gap: 14 }} onSubmit={(e) => { e.preventDefault(); submit(); }} noValidate>
        <TextField label="New password" type="password" value={password} autoComplete="new-password" onChange={(e) => setPassword(e.target.value)}
          error={touched ? rule.error(password) : null} hint={`${rule.hint} This signs ${account.name} out everywhere.`} />
        {error ? <Notice tone="danger">{error}</Notice> : null}
      </form>
    </Modal>
  );
}

function ChangePasswordModal({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const rule = usePasswordRule();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeat, setRepeat] = useState("");
  const [touched, setTouched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const errs = { current: !current ? "Enter your current password." : null, next: rule.error(next), repeat: repeat !== next ? "The two passwords do not match." : null };
  const submit = async () => {
    setTouched(true);
    if (errs.current || errs.next || errs.repeat) return;
    setBusy(true); setError(null);
    try {
      const s = await api.changePassword(current, next);
      auth.set(s.access_token, s.expires_at, s.account);  // this session continues with the fresh token
      onDone();
    } catch (e) { setError(serverError(e)); } finally { setBusy(false); }
  };
  return (
    <Modal title="Change password" subtitle="Your other sessions will be signed out" onClose={onClose}
      actions={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={submit}>Change password</Button></>}>
      <form className="stack" style={{ gap: 14 }} onSubmit={(e) => { e.preventDefault(); submit(); }} noValidate>
        <TextField label="Current password" type="password" value={current} autoComplete="current-password" onChange={(e) => setCurrent(e.target.value)} error={touched ? errs.current : null} />
        <TextField label="New password" type="password" value={next} autoComplete="new-password" onChange={(e) => setNext(e.target.value)}
          error={touched ? errs.next : null} hint={rule.hint} />
        <TextField label="Repeat the new password" type="password" value={repeat} autoComplete="new-password" onChange={(e) => setRepeat(e.target.value)} error={touched ? errs.repeat : null} />
        {error ? <Notice tone="danger">{error}</Notice> : null}
      </form>
    </Modal>
  );
}
