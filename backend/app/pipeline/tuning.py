"""Hyperparameter search for both detectors on the validation split (PRD 6.1 "tune model parameters").

Every candidate is fitted on the training split exactly as the final model would be, and scored on the labelled
validation rows. The test split is never touched, so the reported test metrics stay an honest estimate. Each detector
is tuned on its own score (the fusion weight α is then tuned on validation as usual).
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import subprocess  # nosec B404 - fixed sysctl call below, no user input
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from app.config import AutoencoderConfig, IsolationForestConfig, TrainingConfig
from app.ml.autoencoder import AutoencoderDetector
from app.ml.isolation_forest import IsolationForestDetector

Progress = Callable[[str, Optional[str]], None]


def _objective(metric: str, y: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y, scores) if metric == "pr_auc" else roc_auc_score(y, scores))


def tune(X: np.ndarray, m_tr: np.ndarray, ae_tr: np.ndarray, ae_va: np.ndarray, val_rows: np.ndarray,
         y_val: np.ndarray, cfg: TrainingConfig, progress: Progress, verbose: int = 0) -> Dict[str, Any]:
    """Search both grids; return the chosen configs and every trial's validation score.

    ``val_rows`` selects the labelled validation rows and ``y_val`` holds their labels (both classes present).
    """
    t = cfg.tuning
    started = time.time()

    use_if, use_ae = cfg.models in ("hybrid", "isolation_forest"), cfg.models in ("hybrid", "autoencoder")
    if_trials: List[Dict[str, Any]] = []
    grid = list(itertools.product(t.if_n_estimators, t.if_max_samples, t.if_max_features)) if use_if else []
    for i, (n, ms, mf) in enumerate(grid, 1):
        progress("Tuning Isolation Forest", f"candidate {i} of {len(grid)} · {n} trees, max_samples {ms}, max_features {mf}")
        if_cfg = cfg.isolation_forest.model_copy(update={"n_estimators": int(n), "max_samples": ms, "max_features": float(mf)})
        forest = IsolationForestDetector(IsolationForestConfig.model_validate(if_cfg.model_dump()), cfg.random_state).fit(X[m_tr])
        score = _objective(t.metric, y_val, forest.anomaly_score(X[val_rows]))
        if_trials.append({"n_estimators": int(n), "max_samples": ms, "max_features": float(mf), t.metric: round(score, 5)})

    grid_ae = list(itertools.product(t.ae_architectures, t.ae_noise_std)) if use_ae else []
    jobs = [(cfg.autoencoder.model_copy(update={"hidden_layers": [int(w) for w in arch[:-1]], "latent_dim": int(arch[-1]),
                                                "noise_std": float(noise),
                                                "epochs": min(t.trial_epochs, cfg.autoencoder.epochs)}).model_dump(),
             [int(w) for w in arch], float(noise)) for arch, noise in grid_ae]
    workers = ae_workers(t.parallel_workers, len(jobs))
    ae_trials = _run_ae_trials(jobs, X[ae_tr], X[ae_va], X[val_rows], y_val, t.metric, cfg.random_state, workers, progress)

    # on equal scores, prefer the cheaper candidate: fewer trees, smaller network
    chosen: Dict[str, Any] = {}
    chosen_if, chosen_ae = cfg.isolation_forest, cfg.autoencoder
    if if_trials:
        best_if = max(if_trials, key=lambda r: (r[t.metric], -r["n_estimators"]))
        chosen_if = cfg.isolation_forest.model_copy(update={k: best_if[k] for k in ("n_estimators", "max_samples", "max_features")})
        chosen["isolation_forest"] = {k: best_if[k] for k in ("n_estimators", "max_samples", "max_features")}
    if ae_trials:
        best_ae = max(ae_trials, key=lambda r: (r[t.metric], -sum(r["architecture"])))
        chosen_ae = cfg.autoencoder.model_copy(update={"hidden_layers": best_ae["architecture"][:-1],
                                                       "latent_dim": best_ae["architecture"][-1],
                                                       "noise_std": best_ae["noise_std"]})
        chosen["autoencoder"] = {"architecture": best_ae["architecture"], "noise_std": best_ae["noise_std"]}
    return {
        "isolation_forest": IsolationForestConfig.model_validate(chosen_if.model_dump()),
        "autoencoder": AutoencoderConfig.model_validate(chosen_ae.model_dump()),
        "report": {
            "enabled": True, "metric": t.metric, "validation_rows": int(val_rows.sum()), "validation_positives": int(y_val.sum()),
            "isolation_forest_trials": if_trials, "autoencoder_trials": ae_trials,
            "chosen": chosen,
            "seconds": round(time.time() - started, 1),
            "autoencoder_workers": workers,
            "note": "Candidates fitted on the training split and scored on labelled validation rows; the test split "
                    "was not used. The autoencoder winner is retrained with the full epoch budget.",
        },
    }


def performance_cores() -> int:
    """Performance cores on Apple silicon (efficiency cores are much slower for training), else all logical CPUs."""
    try:
        out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"],  # noqa: S603  # nosec B603
                             check=False, capture_output=True, text=True, timeout=5)
        n = int(out.stdout.strip())
        if n > 0:
            return n
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return os.cpu_count() or 1


def ae_workers(requested: int, n_jobs: int) -> int:
    if n_jobs <= 1:
        return 1
    return max(1, min(n_jobs, requested or performance_cores()))


# ---- autoencoder candidates, optionally in parallel worker processes

_DATA: Dict[str, Any] = {}


def _init_worker(x_tr: np.ndarray, x_va: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, metric: str, seed: int) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)  # several workers share the cores; avoid oversubscription
    tf.config.threading.set_inter_op_parallelism_threads(1)
    _DATA.update(x_tr=x_tr, x_va=x_va, x_val=x_val, y_val=y_val, metric=metric, seed=seed)


def _ae_trial(job: Tuple[Dict[str, Any], List[int], float]) -> Dict[str, Any]:
    cfg_dict, arch, noise = job
    d = _DATA
    net = AutoencoderDetector(AutoencoderConfig.model_validate(cfg_dict), d["seed"])
    net.fit(d["x_tr"], d["x_va"])
    score = _objective(d["metric"], d["y_val"], net.reconstruction_error(d["x_val"]))
    return {"architecture": arch, "noise_std": noise, d["metric"]: round(score, 5), "epochs_run": len(net.history.get("loss", []))}


def _run_ae_trials(jobs: List[Tuple[Dict[str, Any], List[int], float]], x_tr: np.ndarray, x_va: np.ndarray,
                   x_val: np.ndarray, y_val: np.ndarray, metric: str, seed: int, workers: int,
                   progress: Progress) -> List[Dict[str, Any]]:
    """Each candidate is seeded the same way in-process or in a worker, so the results do not depend on ``workers``."""
    if not jobs:
        return []
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    if workers == 1:
        _init_worker_in_process(x_tr, x_va, x_val, y_val, metric, seed)
        for i, job in enumerate(jobs):
            progress("Tuning Autoencoder", f"candidate {i + 1} of {len(jobs)} · layers {job[1]}, input noise {job[2]}")
            results[i] = _ae_trial(job)
    else:
        progress("Tuning Autoencoder", f"{len(jobs)} candidates in {workers} parallel worker processes")
        ctx = mp.get_context("spawn")  # fork is unsafe with TensorFlow's threads
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(x_tr, x_va, x_val, y_val, metric, seed)) as pool:
            futures = {pool.submit(_ae_trial, job): i for i, job in enumerate(jobs)}
            for done, fut in enumerate(as_completed(futures), 1):
                i = futures[fut]
                results[i] = fut.result()
                progress("Tuning Autoencoder", f"{done} of {len(jobs)} candidates finished · layers {jobs[i][1]}, "
                                               f"input noise {jobs[i][2]}")
    _DATA.clear()
    return [r for r in results if r is not None]


def _init_worker_in_process(x_tr: np.ndarray, x_va: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, metric: str, seed: int) -> None:
    _DATA.update(x_tr=x_tr, x_va=x_va, x_val=x_val, y_val=y_val, metric=metric, seed=seed)
