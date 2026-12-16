import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, renderHook, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useAsync, useJob } from "@/lib/hooks";
import { api, ApiError, auth } from "@/lib/api";
import { SignIn } from "@/components/layout/SignIn";
import { ConfirmModal } from "@/components/features/ConfirmModal";
import type { Job } from "@/lib/types";

function deferred<T>() {
  let resolve!: (v: T) => void, reject!: (e: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

describe("useAsync", () => {
  it("loads, then exposes data", async () => {
    const d = deferred<number>();
    const { result } = renderHook(() => useAsync(() => d.promise, []));
    expect(result.current.loading).toBe(true);
    await act(async () => d.resolve(42));
    expect(result.current).toMatchObject({ loading: false, data: 42, error: undefined });
  });

  it("waits while disabled", () => {
    const fn = vi.fn(() => Promise.resolve(1));
    const { result } = renderHook(() => useAsync(fn, [], false));
    expect(fn).not.toHaveBeenCalled();
    expect(result.current.loading).toBe(false);
  });

  it("reports errors and clears them on reload, keeping the last data", async () => {
    let call = 0;
    const fn = vi.fn(() => (++call === 2 ? Promise.reject(new Error("boom")) : Promise.resolve(call)));
    const { result } = renderHook(() => useAsync(fn, []));
    await waitFor(() => expect(result.current.data).toBe(1));
    act(() => result.current.reload());
    await waitFor(() => expect(result.current.error?.message).toBe("boom"));
    expect(result.current.data).toBe(1);
    act(() => result.current.reload());
    expect(result.current.error).toBeUndefined(); // a stale error is not shown while retrying
    await waitFor(() => expect(result.current.data).toBe(3));
  });

  it("ignores answers to outdated requests", async () => {
    const slow = deferred<string>(), fast = deferred<string>();
    const { result, rerender } = renderHook(({ id }) => useAsync(() => (id === 1 ? slow.promise : fast.promise), [id]), { initialProps: { id: 1 } });
    rerender({ id: 2 });
    await act(async () => fast.resolve("two"));
    await act(async () => slow.resolve("one"));
    expect(result.current.data).toBe("two");
    expect(result.current.loading).toBe(false);
  });

  it("uses the latest callback", async () => {
    const { result, rerender } = renderHook(({ v }) => useAsync(() => Promise.resolve(v), []), { initialProps: { v: "a" } });
    await waitFor(() => expect(result.current.data).toBe("a"));
    rerender({ v: "b" });
    act(() => result.current.reload());
    await waitFor(() => expect(result.current.data).toBe("b"));
  });
});

describe("useJob", () => {
  beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }));
  afterEach(() => vi.useRealTimers());
  const job = (status: Job["status"]): Job => ({ id: "j1", kind: "training", status, created_at: "", started_at: null, finished_at: null, params: {}, progress: [], result: null, error: null } as unknown as Job);

  it("polls until the job finishes and calls onDone once", async () => {
    const spy = vi.spyOn(api, "job").mockResolvedValueOnce(job("running")).mockResolvedValueOnce(job("succeeded"));
    const onDone = vi.fn();
    const { result } = renderHook(() => useJob("j1", onDone));
    await waitFor(() => expect(result.current?.status).toBe("running"));
    await act(async () => { await vi.advanceTimersByTimeAsync(1100); });
    await waitFor(() => expect(result.current?.status).toBe("succeeded"));
    expect(onDone).toHaveBeenCalledOnce();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("returns null without a job and forgets the old job when the id changes", async () => {
    vi.spyOn(api, "job").mockResolvedValue(job("running"));
    const { result, rerender } = renderHook(({ id }) => useJob(id), { initialProps: { id: "j1" as string | null } });
    await waitFor(() => expect(result.current).not.toBeNull());
    rerender({ id: null });
    expect(result.current).toBeNull();
  });
});

describe("SignIn", () => {
  const session = { access_token: "jwt", token_type: "bearer" as const, expires_in: 3600, expires_at: 2_000_000_000,
    account: { id: 1, email: "priya@example.com", name: "Priya Sharma", active: true, created_at: "2026-12-16T00:00:00Z", last_login_at: null } };

  it("requires an email and a password, and checks the email's form", async () => {
    const onSuccess = vi.fn();
    render(<SignIn onSuccess={onSuccess} />);
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(screen.getByText("Enter your email.")).toBeInTheDocument();
    expect(screen.getByText("Enter your password.")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Email"), "not-an-email");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(screen.getByText(/valid email address/)).toBeInTheDocument();
    expect(onSuccess).not.toHaveBeenCalled();
  });

  it("rejects a wrong password with one generic message, then signs in (email trimmed)", async () => {
    const signIn = vi.spyOn(api, "signIn").mockRejectedValueOnce(new ApiError(401, "no", null, null)).mockResolvedValueOnce(session);
    const onSuccess = vi.fn();
    render(<SignIn onSuccess={onSuccess} />);
    await userEvent.type(screen.getByLabelText("Email"), "  priya@example.com ");
    await userEvent.type(screen.getByLabelText("Password"), "wrong-password{Enter}");
    expect(await screen.findByText("Email or password is incorrect.")).toBeInTheDocument();
    expect(screen.getByLabelText("Password")).toHaveValue("");               // the wrong password is cleared
    await userEvent.type(screen.getByLabelText("Password"), "correct-horse-battery{Enter}");
    await waitFor(() => expect(onSuccess).toHaveBeenCalledWith(session));
    expect(signIn).toHaveBeenLastCalledWith("priya@example.com", "correct-horse-battery");
  });

  it("shows the server's reason for a disabled account, and explains throttling", async () => {
    vi.spyOn(api, "signIn")
      .mockRejectedValueOnce(new ApiError(403, "This account is disabled. Ask another administrator to enable it.", null, null))
      .mockRejectedValueOnce(new ApiError(429, "slow down", null, null));
    render(<SignIn onSuccess={() => {}} />);
    await userEvent.type(screen.getByLabelText("Email"), "kiran@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "some-password{Enter}");
    expect(await screen.findByText(/account is disabled/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Password"), "some-password{Enter}");
    expect(await screen.findByText(/Too many failed attempts/)).toBeInTheDocument();
  });

  it("shows the server's version and session length, and how to create the first account", async () => {
    vi.spyOn(api, "health").mockResolvedValueOnce({ status: "ok", version: "9.9.9", database: "ok", active_model: null, session_minutes: 45, accounts_configured: false,
      limits: { max_upload_mb: 100, min_password_length: 10 } });
    render(<SignIn onSuccess={() => {}} />);
    expect(await screen.findByText(/lasts 45 minutes/)).toBeInTheDocument();
    expect(screen.getByText(/v9\.9\.9/)).toBeInTheDocument();
    expect(screen.getByText(/No account exists yet/)).toBeInTheDocument();
  });

  it("explains an expired session", () => {
    render(<SignIn onSuccess={() => {}} expired />);
    expect(screen.getByRole("alert")).toHaveTextContent("expired");
  });
});

describe("auth store", () => {
  it("notifies subscribers on set and clear", () => {
    const fn = vi.fn();
    const unsub = auth.subscribe(fn);
    const future = Math.floor(Date.now() / 1000) + 3600;
    auth.set("k", future);
    expect(auth.get()).toBe("k");
    expect(auth.expiresAt()).toBe(future);
    expect(auth.account()).toBeNull();
    auth.set("k", future, { id: 3, name: "Meena Rao", email: "meena@example.com" });
    const a = auth.account();
    expect(a).toEqual({ id: 3, name: "Meena Rao", email: "meena@example.com" });
    expect(auth.account()).toBe(a);                                        // stable object for useSyncExternalStore
    auth.clear();
    expect(auth.get()).toBeNull();
    expect(auth.account()).toBeNull();
    expect(fn).toHaveBeenCalledTimes(3);
    unsub();
    auth.set("x", future);
    expect(fn).toHaveBeenCalledTimes(3);                                   // no calls after unsubscribing
  });

  it("treats an expired token as signed out", () => {
    auth.set("old", Math.floor(Date.now() / 1000) - 1);
    expect(auth.get()).toBeNull();
    expect(auth.expiresAt()).toBeNull();
  });
});

describe("ConfirmModal", () => {
  it("closes after a successful confirm", async () => {
    const onClose = vi.fn(), onConfirm = vi.fn(() => Promise.resolve());
    render(<ConfirmModal title="Delete model" text="sure?" confirmLabel="Delete" onConfirm={onConfirm} onClose={onClose} />);
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
  });

  it("stays open when the action fails", async () => {
    const onClose = vi.fn(), onConfirm = vi.fn(() => Promise.reject(new Error("409")));
    render(<ConfirmModal title="Delete model" text="sure?" confirmLabel="Delete" onConfirm={onConfirm} onClose={onClose} />);
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(onConfirm).toHaveBeenCalled());
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Delete" })).toBeEnabled();
  });
});
