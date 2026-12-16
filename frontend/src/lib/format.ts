// Display formatting. All timestamps from the API are UTC (ISO-8601 without offset).

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function parse(ts: string): Date {
  // Backend timestamps are naive UTC ("2026-04-26T22:37:20"); make that explicit.
  return new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(ts) ? ts : `${ts}Z`);
}

const pad = (n: number) => String(n).padStart(2, "0");

export function fmtDateTime(ts: string | null | undefined, withYear = false): string {
  if (!ts) return "—";
  const d = parse(ts);
  const date = `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]}${withYear ? ` ${d.getUTCFullYear()}` : ""}`;
  return `${date} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

export function fmtDateTimeLong(ts: string | null | undefined): string {
  if (!ts) return "—";
  const d = parse(ts);
  return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())} UTC`;
}

export function fmtDate(ts: string | null | undefined, withYear = true): string {
  if (!ts) return "—";
  const d = parse(ts);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}${withYear ? ` ${d.getUTCFullYear()}` : ""}`;
}

export function fmtRange(a: string | null | undefined, b: string | null | undefined): string {
  if (!a || !b) return "—";
  const da = parse(a), db = parse(b);
  const sameYear = da.getUTCFullYear() === db.getUTCFullYear();
  return `${fmtDate(a, !sameYear)} – ${fmtDate(b, true)}`;
}

export function fmtShortDate(ts: string): string {
  const d = parse(ts.length === 10 ? `${ts}T00:00:00` : ts);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`;
}

export function fmtInt(n: number | null | undefined): string {
  return n === null || n === undefined ? "—" : n.toLocaleString("en-US");
}

export function fmtPct(n: number | null | undefined, digits = 2): string {
  return n === null || n === undefined ? "—" : `${n.toFixed(digits)}%`;
}

/** Fraction (0..1) as a percentage. */
export function fmtRate(n: number | null | undefined, digits = 2): string {
  return n === null || n === undefined ? "—" : `${(n * 100).toFixed(digits)}%`;
}

export function fmtScore(n: number | null | undefined, digits = 3): string {
  return n === null || n === undefined || Number.isNaN(n) ? "—" : n.toFixed(digits);
}

export function fmtRelative(ts: string | null | undefined): string {
  if (!ts) return "—";
  const s = (Date.now() - parse(ts).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

export function fmtDuration(startIso: string | null, endIso: string | null): string {
  if (!startIso || !endIso) return "";
  return fmtSeconds((parse(endIso).getTime() - parse(startIso).getTime()) / 1000);
}

/** 7.2 -> "7.2 s", 482 -> "8 min 2 s". */
export function fmtSeconds(s: number | null | undefined): string {
  if (typeof s !== "number" || !Number.isFinite(s)) return "—";
  if (s < 10) return `${Math.max(0, s).toFixed(1)} s`;
  return s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export const ATTRIBUTE_LABELS: Record<string, string> = {
  user_id: "User ID",
  timestamp: "Login timestamp",
  ip_address: "IP address",
  location: "Geographic location",
  country: "Country",
  region: "Region",
  city: "City",
  device: "Device information",
  browser: "Browser information",
  login_status: "Login status",
  session_id: "Session ID",
  session_duration: "Session duration",
  label: "Ground-truth label",
};

/** "United Kingdom/Manchester" -> "United Kingdom / Manchester". */
export function fmtLocation(s: string | null | undefined): string {
  return s ? s.split("/").map((p) => p.trim()).filter(Boolean).join(" / ") : "—";
}

export function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

export function hourLabel(h: number): string {
  return `${pad(((h % 24) + 24) % 24)}h`;
}
