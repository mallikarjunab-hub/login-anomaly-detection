import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

API_KEY = "test-admin-key"

# Test level by location: tests/unit, tests/integration, tests/e2e (`pytest -m unit|integration|e2e`).
def pytest_collection_modifyitems(config, items):
    for item in items:
        level = Path(str(item.fspath)).parent.name
        assert level in ("unit", "integration", "e2e"), f"{item.nodeid}: put tests in tests/unit, integration or e2e"
        item.add_marker(getattr(pytest.mark, level))

# Small, fast configuration for tests (documented defaults are much larger).
FAST_CONFIG = {
    "isolation_forest": {"n_estimators": 60},
    "autoencoder": {"epochs": 8, "hidden_layers": [16, 8], "latent_dim": 4, "patience": 3},
    "fusion": {"alpha_grid_step": 0.25},
}


@pytest.fixture(scope="session", autouse=True)
def isolated_env(tmp_path_factory):
    base = tmp_path_factory.mktemp("lad")
    os.environ["LAD_DATA_DIR"] = str(base / "data")
    os.environ["LAD_ARTIFACTS_DIR"] = str(base / "artifacts")
    os.environ["LAD_ADMIN_API_KEY"] = API_KEY
    os.environ["LAD_MIN_VALID_ROWS"] = "20"
    os.environ.pop("LAD_DB_PATH", None)
    from app.config import reset_settings
    from app.core import db
    from app.core.security import reset_caches
    reset_settings()
    reset_caches()
    db.init_db()
    yield base


@pytest.fixture(scope="session")
def small_dataset() -> pd.DataFrame:
    from app.data.synthetic import generate_login_dataset
    return generate_login_dataset(n_users=40, days=40, anomaly_rate=0.04, seed=3)


def to_records(df: pd.DataFrame):
    """Raw synthetic frame -> (records frame as stored, available attributes)."""
    from app.data.ingestion import pseudonymize_frame
    from app.data.validation import validate_and_clean
    clean, rep = validate_and_clean(df.astype(str).replace({"nan": ""}), min_valid_rows=10)
    rec = pseudonymize_frame(clean)
    rec["ts"] = pd.to_datetime(rec["ts"])
    for c in ("login_success", "session_duration", "label"):
        rec[c] = pd.to_numeric(rec[c])
    rec.insert(0, "id", range(1, len(rec) + 1))
    return rec, rep.available_attributes
