// Typed client for the FastAPI backend. Same-origin: /api is proxied by `next dev`
// and served by FastAPI itself in production, so no CORS and no API URL in the bundle.
import type {
  Account, Dashboard, Dataset, Job, LoginResponse, ModelEntry, Page, ResultRecord, Run, Summary, TrainingConfig, UserOverview,
  UserProfile, ValidationReport,
} from "./types";

const SESSION_STORAGE = "lad.session";

/** Who is signed in, shown in the sidebar. Name and email only: the password never reaches storage. */
export interface SessionAccount { id: number; name: string; email: string }
interface Session { token: string; expiresAt: number; account?: SessionAccount }  // expiresAt: Unix seconds

function readSession(): Session | null {
  if (typeof window === "undefined") return null;
  try {
    const s = JSON.parse(window.sessionStorage.getItem(SESSION_STORAGE) ?? "null") as Session | null;
    return s && typeof s.token === "string" && typeof s.expiresAt === "number" ? s : null;
  } catch {
    return null;
  }
}

// Sign-in exchanges an email + password for a short-lived JWT (POST /api/auth/login). Only the token (and the
// account's name and email) is kept, in sessionStorage: it survives reloads but not closing the tab, and is never
// written to a cookie or URL. The password itself is never stored.
const authListeners = new Set<() => void>();
let accountCache: { key: string; value: SessionAccount | null } = { key: "", value: null };
export const auth = {
  /** The access token, or null when signed out or expired. */
  get(): string | null {
    const s = readSession();
    return s && s.expiresAt * 1000 > Date.now() ? s.token : null;
  },
  /** Expiry of the current token in Unix seconds, or null. */
  expiresAt(): number | null {
    return auth.get() ? readSession()!.expiresAt : null;
  },
  /** The signed-in account, or null. The same object is returned until the session changes (useSyncExternalStore). */
  account(): SessionAccount | null {
    const a = auth.get() ? readSession()!.account ?? null : null;
    const key = a ? `${a.id}|${a.name}|${a.email}` : "";
    if (key !== accountCache.key) accountCache = { key, value: a };
    return accountCache.value;
  },
  set(token: string, expiresAt: number, account?: SessionAccount) {
    const a = account ? { id: account.id, name: account.name, email: account.email } : undefined;
    window.sessionStorage.setItem(SESSION_STORAGE, JSON.stringify({ token, expiresAt, account: a } satisfies Session));
    authListeners.forEach((fn) => fn());
  },
  clear() {
    window.sessionStorage.removeItem(SESSION_STORAGE);
    authListeners.forEach((fn) => fn());
  },
  /** For useSyncExternalStore: notified whenever the key is set or cleared. */
  subscribe(fn: () => void): () => void {
    authListeners.add(fn);
    return () => { authListeners.delete(fn); };
  },
};

/** Limits the server enforces, as it reports them (GET /health); the dashboard only mirrors them for early feedback. */
export interface ServerLimits { max_upload_mb: number; min_password_length: number }

export class ApiError extends Error {
  status: number;
  body: unknown;
  requestId: string | null;
  constructor(status: number, message: string, body: unknown, requestId: string | null) {
    super(message);
    this.status = status;
    this.body = body;
    this.requestId = requestId;
  }
}

type Listener = () => void;
const unauthorizedListeners = new Set<Listener>();
export function onUnauthorized(fn: Listener): () => void {
  unauthorizedListeners.add(fn);
  return () => unauthorizedListeners.delete(fn);
}

type Query = Record<string, string | number | boolean | null | undefined>;

function withQuery(path: string, query?: Query): string {
  if (!query) return path;
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  }
  const s = qs.toString();
  return s ? `${path}?${s}` : path;
}

function messageFrom(body: unknown, status: number): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
  }
  if (status === 0) return "Cannot reach the API server. Is the backend running?";
  return `Request failed (HTTP ${status})`;
}

async function request<T>(method: string, path: string, opts: { query?: Query; json?: unknown; form?: FormData; raw?: boolean; anonymous?: boolean } = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = opts.anonymous ? null : auth.get();
  if (token) headers.Authorization = `Bearer ${token}`;
  let body: BodyInit | undefined;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  } else if (opts.form) {
    body = opts.form;
  }
  let res: Response;
  try {
    res = await fetch(withQuery(path, opts.query), { method, headers, body, cache: "no-store" });
  } catch {
    throw new ApiError(0, messageFrom(null, 0), null, null);
  }
  const requestId = res.headers.get("X-Request-ID");
  if (opts.raw && res.ok) return res as unknown as T;
  const text = await res.text();
  let parsed: unknown = text;
  if (text && (res.headers.get("content-type") || "").includes("json")) {
    try { parsed = JSON.parse(text); } catch { /* keep text */ }
  }
  if (!res.ok) {
    if (res.status === 401 && !opts.anonymous) unauthorizedListeners.forEach((fn) => fn());
    throw new ApiError(res.status, messageFrom(parsed, res.status), parsed, requestId);
  }
  return (res.status === 204 ? undefined : parsed) as T;
}

const get = <T>(path: string, query?: Query) => request<T>("GET", path, { query });
const post = <T>(path: string, json?: unknown) => request<T>("POST", path, { json: json ?? {} });
const del = (path: string) => request<void>("DELETE", path);

/** Upload with progress (fetch has no upload progress events, XHR does). */
function upload<T>(path: string, form: FormData, onProgress?: (fraction: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    const token = auth.get();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.setRequestHeader("Accept", "application/json");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    xhr.onerror = () => reject(new ApiError(0, messageFrom(null, 0), null, null));
    xhr.onload = () => {
      let parsed: unknown = xhr.responseText;
      try { parsed = JSON.parse(xhr.responseText); } catch { /* not json */ }
      const rid = xhr.getResponseHeader("X-Request-ID");
      if (xhr.status >= 200 && xhr.status < 300) resolve(parsed as T);
      else {
        if (xhr.status === 401) unauthorizedListeners.forEach((fn) => fn());
        reject(new ApiError(xhr.status, messageFrom(parsed, xhr.status), parsed, rid));
      }
    };
    xhr.send(form);
  });
}

/** Download an authenticated file without putting a credential in a URL. */
export async function downloadFile(path: string, filename: string): Promise<void> {
  const res = await request<Response>("GET", path, { raw: true });
  const blob = await res.blob();
  saveBlob(blob, filename);
}

export function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function fetchBlobUrl(path: string): Promise<string> {
  const res = await request<Response>("GET", path, { raw: true });
  return URL.createObjectURL(await res.blob());
}

export interface ResultQuery {
  classification?: "suspicious" | "review" | "normal";
  history_status?: "established" | "insufficient";
  user_token?: string;
  search?: string;
  split?: string;
  min_score?: number;
  sort?: "score_desc" | "score_asc" | "time_desc" | "time_asc";
  limit?: number;
  offset?: number;
}

export interface SampleRequest {
  n_users: number;
  days: number;
  anomaly_rate: number;
  seed: number;
  event_seed?: number | null;
  start: string;
  name?: string;
}

export const api = {
  /** Exchange the administrator API key for an access token (the key itself is not stored). */
  signIn: (email: string, password: string) =>
    request<LoginResponse>("POST", "/api/auth/login", { json: { email, password }, anonymous: true }),
  health: () => get<{ status: string; version: string; database: string; active_model: string | null; session_minutes: number;
    accounts_configured: boolean | null; limits: ServerLimits }>("/health"),
  accounts: () => get<Account[]>("/api/accounts"),
  createAccount: (body: { email: string; name: string; password: string }) => request<Account>("POST", "/api/accounts", { json: body }),
  updateAccount: (id: number, body: { name?: string; active?: boolean; password?: string }) =>
    request<Account>("PATCH", `/api/accounts/${id}`, { json: body }),
  changePassword: (currentPassword: string, newPassword: string) =>
    request<LoginResponse>("POST", "/api/me/password", { json: { current_password: currentPassword, new_password: newPassword } }),
  summary: () => get<Summary>("/api/summary"),

  datasets: () => get<Dataset[]>("/api/datasets"),
  dataset: (id: number) => get<Dataset>(`/api/datasets/${id}`),
  uploadDataset: (file: File, name: string | undefined, onProgress?: (f: number) => void) => {
    const form = new FormData();
    form.append("file", file);
    if (name) form.append("name", name);
    return upload<{ dataset: Dataset; message: string }>("/api/datasets", form, onProgress);
  },
  createSample: (req: SampleRequest) => post<{ dataset: Dataset; message: string }>("/api/datasets/sample", req),
  deleteDataset: (id: number) => del(`/api/datasets/${id}`),

  models: () => get<ModelEntry[]>("/api/models"),
  model: (version: string) => get<ModelEntry>(`/api/models/${encodeURIComponent(version)}`),
  defaultConfig: () => get<TrainingConfig>("/api/models/default-config"),
  train: (dataset_id: number, config: TrainingConfig, activate = true) =>
    post<{ job: Job }>("/api/models/train", { dataset_id, config, activate, background: true }),
  activateModel: (version: string) => post<ModelEntry>(`/api/models/${encodeURIComponent(version)}/activate`),
  deleteModel: (version: string) => del(`/api/models/${encodeURIComponent(version)}`),
  /** Training log as plain text (stages, autoencoder epochs, final metrics). */
  modelLog: (version: string) => get<string>(`/api/models/${encodeURIComponent(version)}/log`),
  /** Zip with model files, report, training log, README and checksums, saved via the browser. */
  exportModel: (version: string) => downloadFile(`/api/models/${encodeURIComponent(version)}/export`, `${version}.zip`),
  importModel: (file: File, onProgress?: (f: number) => void) => {
    const form = new FormData();
    form.append("file", file);
    return upload<{ model: ModelEntry; warnings: string[] }>("/api/models/import", form, onProgress);
  },
  /** Chart files that exist for this model's report (they differ by model mode and labels). */
  modelCharts: (version: string) => get<{ charts: string[] }>(`/api/models/${encodeURIComponent(version)}/charts`),
  modelReport: async (version: string) => {
    const res = await request<Response>("GET", `/api/models/${encodeURIComponent(version)}/report`, { raw: true });
    return res.text();
  },
  users: (version: string, q?: { q?: string; history_status?: string; limit?: number; offset?: number }) =>
    get<Page<UserOverview>>(`/api/models/${encodeURIComponent(version)}/users`, q),
  userProfile: (version: string, token: string) =>
    get<UserProfile>(`/api/models/${encodeURIComponent(version)}/users/${encodeURIComponent(token)}`),
  lookupUser: (user_id: string) => post<{ user_token: string }>("/api/users/lookup", { user_id }),

  runs: () => get<Run[]>("/api/detections"),
  run: (id: number) => get<Run & { metrics: unknown }>(`/api/detections/${id}`),
  detect: (body: { dataset_id: number; model_version?: string | null; alpha?: number | null; threshold?: number | null; use_history?: boolean }) =>
    post<{ job: Job }>("/api/detections", { ...body, background: true }),
  deleteRun: (id: number) => del(`/api/detections/${id}`),
  dashboard: (id: number) => get<Dashboard>(`/api/detections/${id}/dashboard`),
  results: (id: number, q: ResultQuery) => get<Page<ResultRecord>>(`/api/detections/${id}/results`, q as Query),
  result: (id: number, recordId: number) => get<ResultRecord>(`/api/detections/${id}/results/${recordId}`),
  /** classification: export only that level; undefined exports every scored login. */
  exportCsv: (id: number, classification?: "suspicious" | "review" | "normal") =>
    downloadFile(`/api/detections/${id}/export.csv?${classification ? `classification=${classification}` : "only_suspicious=false"}`,
      `detection_run_${id}${classification ? `_${classification}` : ""}.csv`),

  jobs: (kind?: "training" | "detection", limit = 20) => get<Job[]>("/api/jobs", { kind, limit }),
  job: (id: string) => get<Job>(`/api/jobs/${id}`),
};

export function validationReportFrom(err: unknown): ValidationReport | null {
  if (err instanceof ApiError && err.status === 422 && err.body && typeof err.body === "object" && "report" in err.body) {
    return (err.body as { report: ValidationReport }).report;
  }
  return null;
}
