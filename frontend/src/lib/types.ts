// Types mirroring the FastAPI responses (backend/app/api/routes.py, services/analytics.py).

export type Classification = "suspicious" | "review" | "normal";
export type HistoryStatus = "established" | "insufficient";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";

export interface JobStage {
  stage: string;
  detail: string | null;
  status: "running" | "done" | "failed";
  started_at: string;
  finished_at: string | null;
}

export interface Job {
  id: string;
  kind: "training" | "detection";
  status: JobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  params: Record<string, unknown> | null;
  progress: JobStage[] | null;
  result: Record<string, unknown> | null;
  error: string | null;
}

export interface Summary {
  counts: { datasets: number; models: number; detection_runs: number; login_records: number };
  active_model: {
    version: string;
    created_at: string;
    dataset_id: number | null;
    models?: "hybrid" | "isolation_forest" | "autoencoder";
    alpha: number | null;
    threshold: number | null;
    test_f1: number | null;
  } | null;
  latest_run_id: number | null;
  jobs_running: Job[];
}

export interface IssueBlock {
  count: number;
  message: string;
  sample_rows: number[];
}

export interface ValidationReport {
  status: "valid" | "invalid";
  errors: string[];
  warnings: string[];
  column_mapping: Record<string, string>;
  available_attributes: string[];
  missing_optional_attributes: string[];
  unused_columns: string[];
  rows_raw: number;
  rows_valid: number;
  duplicates_removed: number;
  invalid_rows: Record<string, IssueBlock>;
  value_issues: Record<string, IssueBlock>;
  missing_values: Record<string, number>;
  has_labels: boolean;
  label_counts: Record<string, number>;
  time_start: string | null;
  time_end: string | null;
  n_users: number;
}

export interface Dataset {
  id: number;
  name: string;
  original_filename: string | null;
  uploaded_at: string;
  status: string;
  n_rows_raw: number;
  n_rows: number;
  has_labels: boolean;
  available_attributes: string[];
  time_start: string | null;
  time_end: string | null;
  n_users?: number;
  validation_report?: ValidationReport;
}

export interface ConfusionMatrix { tp: number; fp: number; tn: number; fn: number }

export interface ComparisonRow {
  model: string;
  key: "isolation_forest" | "autoencoder" | "hybrid" | "isolation_forest_native";
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  roc_auc: number | null;
  pr_auc: number | null;
  tp: number; fp: number; tn: number; fn: number;
}

export interface FusionImprovement {
  hybrid_f1: number;
  best_single_model_f1: number;
  f1_gain_over_best_single: number;
  hybrid_beats_both_on_f1: boolean;
}

export type ModelKind = "hybrid" | "isolation_forest" | "autoencoder";

export interface ModelSummary {
  models?: ModelKind;  // absent for versions trained before single-model modes (= hybrid)
  imported?: { at: string; app_version: string; exported_at: string; same_pseudonym_key: boolean };
  alpha: number;
  threshold: number;
  comparison_test: ComparisonRow[];
  fusion_improvement: FusionImprovement | null;
  split: {
    strategy: string;
    counts: Record<"train" | "validation" | "test", number>;
    ranges: Record<"train" | "validation" | "test", { start: string; end: string }>;
    autoencoder_training_rows: number;
  };
  n_records: number;
  has_labels: boolean;
  timings_sec: Record<string, number>;
}

export interface ModelEntry {
  version: string;
  created_at: string;
  dataset_id: number | null;
  is_active: boolean;
  summary: ModelSummary;
  config?: TrainingConfig;
  artifact_dir?: string;
  metadata?: ModelMetadata;
}

export interface ModelMetadata {
  version: string;
  created_at: string;
  dataset_id: number | null;
  n_records: number;
  n_users: number;
  has_labels: boolean;
  attributes_used: string[];
  features: { numeric: string[]; categorical: string[]; model_inputs: string[] };
  split: ModelSummary["split"];
  models?: ModelKind;  // absent in versions trained before single-model modes
  isolation_forest: Record<string, unknown> | null;  // null in an Autoencoder-only version
  autoencoder: {
    architecture: string;
    layer_units: number[];
    parameters: number | null;
    epochs_run: number;
    max_epochs: number;
    final_train_loss: number | null;
    final_val_loss: number | null;
    error_weighting?: string;
    loss_history?: Record<string, number[]>;
    [k: string]: unknown;
  } | null;  // null in an Isolation-Forest-only version
  fusion: {
    alpha: number;
    beta: number;
    threshold: number;
    if_threshold: number;
    ae_threshold: number;
    selection: { strategy: string; validation_objective?: Record<string, number> };
    alpha_grid: Array<{ alpha: number; threshold: number; [metric: string]: number }>;
    normalization: Record<string, { method: string }>;
  };
  evaluation: Record<string, Record<string, MetricBlock> | null>;
  comparison_test: ComparisonRow[];
  fusion_improvement: FusionImprovement | null;
  timings_sec: Record<string, number>;
  prediction_summary: { n_records: number; n_suspicious: number; suspicious_pct: number; n_review?: number; review_pct?: number };
  tuning?: TuningReport;
}

export interface TuningReport {
  enabled: boolean;
  skipped?: boolean;
  note?: string;
  metric?: "pr_auc" | "roc_auc";
  isolation_forest_trials?: Array<Record<string, number | string>>;
  autoencoder_trials?: Array<Record<string, number | string | number[]>>;
  chosen?: { isolation_forest: { n_estimators: number; max_samples: number | string; max_features: number };
             autoencoder: { architecture: number[]; noise_std: number } };
  seconds?: number;
}

export interface MetricBlock {
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  roc_auc?: number | null;
  pr_auc?: number | null;
  confusion_matrix: ConfusionMatrix;
}

export interface TrainingConfig {
  models: ModelKind;
  random_state: number;
  features: {
    min_history: number;
    short_window_hours: number;
    long_window_hours: number;
    hour_tolerance: number;
    max_categories: number;
    include_categorical: boolean;
    extended_features: boolean;
    population_features: boolean;
    device_fanout: boolean;
    exclude: string[];
    hour_density_bandwidth: number;
  };
  tuning: {
    enabled: boolean;
    metric: "pr_auc" | "roc_auc";
    if_n_estimators: number[];
    if_max_samples: Array<number | string>;
    if_max_features: number[];
    ae_architectures: number[][];
    ae_noise_std: number[];
    trial_epochs: number;
  };
  split: { train: number; validation: number; chronological: boolean };
  isolation_forest: { n_estimators: number; max_samples: number | string; contamination: number | string; max_features: number };
  autoencoder: {
    hidden_layers: number[];
    latent_dim: number;
    activation: string;
    dropout: number;
    l2: number;
    learning_rate: number;
    epochs: number;
    batch_size: number;
    patience: number;
    train_on_normal_only: boolean;
    error_weighting: "uniform" | "standardized";
    noise_std: number;
    device: "auto" | "cpu" | "gpu";
  };
  fusion: {
    normalization: "minmax" | "robust_sigmoid" | "log_sigmoid";
    sigmoid_temperature: number;
    alpha: number | null;
    alpha_grid_step: number;
    threshold: number | null;
    threshold_metric: "f1" | "f2" | "youden";
    alert_rate?: number | null;
    fallback_suspicious_rate: number;
  };
}

export interface Run {
  id: number;
  created_at: string;
  dataset_id: number;
  dataset_name: string | null;
  model_version: string;
  kind: "training" | "detection";
  alpha: number;
  threshold: number;
  n_records: number;
  n_suspicious: number;
  suspicious_pct: number;
  n_review?: number;
  review_pct?: number;
  has_metrics?: boolean;
  dataset_has_labels?: number | boolean;
}

export interface AeFeature { feature: string; squared_error: number }

export interface ResultRecord {
  record_id: number;
  source_row: number;
  user_token: string;
  timestamp: string;
  ip_address: string | null;
  location: string | null;
  device: string | null;
  browser: string | null;
  login_status: "success" | "failed" | null;
  history_status: HistoryStatus;
  split: string | null;
  // null when the model version was trained without that detector (Isolation-Forest-only / Autoencoder-only)
  isolation_forest_score: number | null;
  isolation_forest_raw: number | null;
  autoencoder_reconstruction_error: number | null;
  autoencoder_score: number | null;
  final_anomaly_score: number;
  classification: Classification;
  hour_surprise?: number | null;
  if_flag: boolean | null;
  ae_flag: boolean | null;
  ground_truth: "abnormal" | "normal" | null;
  reasons: string[];
  ae_top_features: AeFeature[];
  note: string | null;
  user_logins_before_in_run?: number;
  run?: { id: number; alpha: number; threshold: number; model_version: string };
}

export interface Page<T> { total: number; limit?: number; offset?: number; items: T[] }

export interface Bucket { bucket: string | number; normal: number; suspicious: number; total: number }
export interface ValueCount { value: string; count: number }

export interface EvaluationView {
  split: string;
  table: Array<{
    model: string;
    key: string;
    precision: number;
    recall: number;
    f1: number;
    false_positive_rate: number;
    roc_auc: number | null;
    pr_auc: number | null;
    confusion_matrix: ConfusionMatrix;
  }>;
}

export interface Dashboard {
  overview: {
    run_id: number;
    model_version: string;
    dataset_id: number;
    kind: string;
    total_records: number;
    normal: number;
    suspicious: number;
    suspicious_pct: number;
    review: number;
    review_pct: number;
    users_with_review_activity: number;
    users: number;
    users_with_suspicious_activity: number;
    insufficient_history_records: number;
    failed_logins: number;
    time_start: string | null;
    time_end: string | null;
    alpha: number;
    threshold: number;
    disclaimer: string;
  };
  activity: {
    by_hour: Bucket[];
    by_weekday: Bucket[];
    by_date: Bucket[];
    frequency: {
      logins_per_user_histogram: Array<{ range: string; users: number }>;
      mean_logins_per_user: number;
      median_logins_per_user: number;
      mean_logins_per_user_per_day: number;
      most_active_users: Array<{ user_token: string; logins: number; suspicious: number }>;
      users_with_most_suspicious: Array<{ user_token: string; logins: number; suspicious: number }>;
    };
  };
  distribution: {
    classification: ValueCount[];
    login_status: Bucket[];
    history_status: Bucket[];
    top_locations: ValueCount[];
    top_devices: ValueCount[];
    top_browsers: ValueCount[];
    suspicious_by_location: ValueCount[];
    suspicious_by_device: ValueCount[];
  };
  scores: {
    bins: number[];
    if_score: { normal: number[]; suspicious: number[] } | null;
    ae_score: { normal: number[]; suspicious: number[] } | null;
    hybrid_score: { normal: number[]; suspicious: number[] };
    threshold: number;
    agreement: { if_and_ae_flag: number; only_if_flags: number; only_ae_flags: number; hybrid_flags: number } | null;
  };
  top_suspicious: ResultRecord[];
  evaluation: EvaluationView | null;
}

export interface UserOverview {
  user_token: string;
  total_logins: number;
  failed_logins: number;
  history_status: HistoryStatus;
  distinct_devices: number;
  distinct_locations: number;
  distinct_ips: number;
  last_seen: string | null;
}

export interface UserProfile {
  user_token: string;
  history_status: HistoryStatus;
  total_logins: number;
  failed_logins: number;
  failure_rate: number;
  first_seen: string | null;
  last_seen: string | null;
  avg_logins_per_day: number;
  typical_hours: number[];
  hour_distribution: number[];
  common_days: string[];
  day_distribution: Record<string, number>;
  median_hours_between_logins: number | null;
  known_devices: Record<string, number>;
  known_browsers: Record<string, number>;
  known_locations: Record<string, number>;
  distinct_ips: number;
  distinct_networks?: number;
  usual_hour?: number | null;
  hour_spread?: number | null;
  usual_hour_window?: [number, number] | null;
  median_session_minutes?: number | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  expires_at: number;  // Unix seconds
}

/** A person who can sign in (every account is an administrator). Never carries a password or its hash. */
export interface Account {
  id: number;
  email: string;
  name: string;
  active: boolean;
  created_at: string;
  last_login_at: string | null;
}

export interface LoginResponse extends TokenResponse { account: Account }
