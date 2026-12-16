import type { ReactNode } from "react";
import { CircleX, Inbox } from "lucide-react";
import { Button } from "./Button";

export function EmptyState({ icon, title, text, action }: { icon?: ReactNode; title: string; text?: ReactNode; action?: ReactNode }) {
  return (
    <div className="state">
      <span className="icon-tile tone-brand" aria-hidden>{icon ?? <Inbox size={20} />}</span>
      <div className="state-title">{title}</div>
      {text ? <div className="state-text">{text}</div> : null}
      {action}
    </div>
  );
}

export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const msg = error instanceof Error ? error.message : "Something went wrong.";
  const rid = error && typeof error === "object" && "requestId" in error ? (error as { requestId: string | null }).requestId : null;
  return (
    <div className="state" role="alert">
      <span className="icon-tile tone-danger" aria-hidden><CircleX size={20} /></span>
      <div className="state-title">Could not load this data</div>
      <div className="state-text">{msg}{rid ? <> · <span className="t-mono">request {rid}</span></> : null}</div>
      {onRetry ? <Button onClick={onRetry}>Try again</Button> : null}
    </div>
  );
}

export function Skeleton({ height = 16, width = "100%" }: { height?: number; width?: number | string }) {
  return <div className="skeleton" style={{ height, width }} aria-hidden />;
}

export function LoadingCard({ lines = 4 }: { lines?: number }) {
  return (
    // a placeholder, not a landmark: several can be on screen at once, and identical landmarks confuse screen readers
    <div className="card" role="status" aria-busy="true">
      <span className="sr-only">Loading…</span>
      <Skeleton height={20} width="40%" />
      {Array.from({ length: lines }, (_, i) => <Skeleton key={i} height={14} width={`${90 - i * 12}%`} />)}
    </div>
  );
}
