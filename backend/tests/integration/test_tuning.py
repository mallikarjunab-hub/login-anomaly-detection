"""Hyperparameter search on the validation split (PRD 6.1, app/pipeline/tuning.py)."""
import numpy as np
import pytest

from app.config import TrainingConfig, TuningConfig
from app.pipeline.training import assign_splits, train
from tests.conftest import FAST_CONFIG, to_records

SMALL_GRID = {"enabled": True, "if_n_estimators": [20, 40], "if_max_samples": ["auto"], "if_max_features": [1.0, 0.5],
              "ae_architectures": [[8, 3], [16, 4]], "ae_noise_std": [0.0], "trial_epochs": 3}


@pytest.fixture(scope="module")
def data(small_dataset):
    return to_records(small_dataset)


def _cfg(**tuning):
    return TrainingConfig.model_validate({**FAST_CONFIG, "tuning": {**SMALL_GRID, **tuning}})


def test_every_candidate_is_tried_and_the_winner_is_saved(data):
    rec, attrs = data
    res = train(rec, attrs, _cfg())
    t = res.bundle.metadata["tuning"]
    assert t["enabled"] and len(t["isolation_forest_trials"]) == 4 and len(t["autoencoder_trials"]) == 2
    best_if = max(t["isolation_forest_trials"], key=lambda r: (r["pr_auc"], -r["n_estimators"]))
    assert t["chosen"]["isolation_forest"]["n_estimators"] == best_if["n_estimators"]
    # the saved model really uses the chosen parameters (not the ones in the request)
    cfg = res.bundle.config
    assert cfg.isolation_forest.n_estimators == best_if["n_estimators"]
    assert cfg.isolation_forest.max_features == best_if["max_features"]
    arch = t["chosen"]["autoencoder"]["architecture"]
    assert cfg.autoencoder.hidden_layers + [cfg.autoencoder.latent_dim] == arch
    assert cfg.autoencoder.epochs == FAST_CONFIG["autoencoder"]["epochs"]  # winner retrained with the full budget


def test_test_split_labels_do_not_influence_the_search(data):
    rec, attrs = data
    cfg = _cfg()
    flipped = rec.copy()
    test_rows = assign_splits(flipped, cfg) == "test"
    flipped.loc[test_rows, "label"] = 1 - flipped.loc[test_rows, "label"]  # nonsense test labels
    a = train(rec, attrs, cfg).bundle.metadata["tuning"]
    b = train(flipped, attrs, cfg).bundle.metadata["tuning"]
    assert a["isolation_forest_trials"] == b["isolation_forest_trials"] and a["chosen"] == b["chosen"]


def test_without_validation_labels_tuning_is_skipped_and_said_so(data):
    rec, attrs = data
    unlabelled = rec.copy()
    unlabelled["label"] = np.nan
    t = train(unlabelled, attrs, _cfg()).bundle.metadata["tuning"]
    assert t["enabled"] and t["skipped"] and "nothing to tune against" in t["note"]


def test_off_by_default():
    assert not TrainingConfig().tuning.enabled


@pytest.mark.parametrize("bad", [{"ae_architectures": [[]]}, {"if_max_features": [0]}, {"ae_noise_std": [2]},
                                 {"if_n_estimators": [5]}, {"if_n_estimators": []}])
def test_invalid_grids_are_rejected(bad):
    with pytest.raises(ValueError):
        TuningConfig(**bad)


def test_parallel_candidates_give_the_same_results_as_sequential(data):
    """Each autoencoder candidate is seeded identically in-process and in a worker process."""
    rec, attrs = data
    seq = train(rec, attrs, _cfg(parallel_workers=1, if_n_estimators=[20])).bundle.metadata["tuning"]
    par = train(rec, attrs, _cfg(parallel_workers=2, if_n_estimators=[20])).bundle.metadata["tuning"]
    assert seq["autoencoder_workers"] == 1 and par["autoencoder_workers"] == 2
    assert seq["autoencoder_trials"] == par["autoencoder_trials"] and seq["chosen"] == par["chosen"]


@pytest.mark.parametrize("requested, jobs, expected", [(0, 1, 1), (1, 6, 1), (3, 6, 3), (16, 4, 4)])
def test_worker_count(requested, jobs, expected):
    from app.pipeline.tuning import ae_workers
    assert ae_workers(requested, jobs) == expected
