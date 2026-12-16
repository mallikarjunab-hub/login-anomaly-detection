"""Model-side additions: extended context features, log-sigmoid fusion, standardised AE errors."""
import math

import numpy as np
import pandas as pd

from app.config import AutoencoderConfig, FeatureConfig, FusionConfig
from app.features.extractor import EXTENDED_FEATURES, ContextFeatureExtractor, feature_names_for
from app.ml.autoencoder import AutoencoderDetector
from app.ml.fusion import HybridFusion, ScoreNormalizer

ATTRS = ["ip_address", "location", "device", "browser", "login_status", "session_duration"]


def _frame(rows):
    df = pd.DataFrame(rows, columns=["user_token", "ts", "ip_token", "ip_masked", "location", "device", "browser", "login_success", "session_duration"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def _habit(user="u1", n=10, hour=9, ip="ip_a", net="10.0.0.x"):
    return [(user, f"2026-01-{d + 1:02d} {hour:02d}:00", ip, net, "IN/Hyd", "Laptop", "Chrome", 1, 600.0) for d in range(n)]


def test_extended_features_can_be_switched_off():
    ext = feature_names_for(ATTRS, extended=True)
    base = feature_names_for(ATTRS, extended=False)
    assert set(EXTENDED_FEATURES) <= set(ext)
    assert not set(EXTENDED_FEATURES) & set(base)


def test_new_network_and_shared_ip_velocity():
    rows = _habit() + [
        ("u2", "2026-01-11 09:00", "ip_evil", "66.6.6.x", "RU/Moscow", "Server", "curl", 0, 1.0),
        ("u3", "2026-01-11 09:01", "ip_evil", "66.6.6.x", "RU/Moscow", "Server", "curl", 0, 1.0),
        ("u1", "2026-01-11 09:02", "ip_evil", "66.6.6.x", "RU/Moscow", "Server", "curl", 1, 5.0),
    ]
    f = ContextFeatureExtractor(FeatureConfig(min_history=5), ATTRS).transform(_frame(rows))
    last = f.iloc[-1]
    assert last["ip_subnet_new"] == 1.0
    assert round(math.expm1(last["ip_users_long_window"])) == 2          # u2 and u3 used this IP before u1
    assert round(math.expm1(last["ip_logins_short_window"])) == 2
    assert last["session_duration_zscore"] < -2                           # 5 s vs a 10-minute habit
    usual = f.iloc[9]
    assert usual["ip_subnet_new"] == 0 and usual["ip_users_long_window"] == 0


def test_circular_hour_deviation_wraps_midnight():
    rows = _habit(hour=23) + [("u1", "2026-01-11 00:30", "ip_a", "10.0.0.x", "IN/Hyd", "Laptop", "Chrome", 1, 600.0),
                              ("u1", "2026-01-12 11:00", "ip_a", "10.0.0.x", "IN/Hyd", "Laptop", "Chrome", 1, 600.0)]
    f = ContextFeatureExtractor(FeatureConfig(min_history=5), ATTRS).transform(_frame(rows))
    near, far = f.iloc[-2]["hour_circular_deviation"], f.iloc[-1]["hour_circular_deviation"]
    assert near < 2 and far > 5, (near, far)                             # 00:30 is close to 23:00, 11:00 is not


def test_log_sigmoid_is_bounded_monotonic_and_unsaturated():
    raw = np.random.default_rng(4).lognormal(0, 2, 5000)                 # heavy tail like AE errors
    n = ScoreNormalizer("log_sigmoid", temperature=2.0).fit(raw)
    out = n.transform(np.sort(raw))
    assert out.min() >= 0 and out.max() <= 1 and np.all(np.diff(out) >= 0)
    assert (out >= 0.999).mean() < 0.01, "too many scores saturate at 1"


def test_fusion_uses_configured_normalisation():
    f = HybridFusion(FusionConfig(normalization="log_sigmoid"))
    raw = np.random.default_rng(5).exponential(size=500)
    f.fit_normalizers(raw, raw * 10)
    a, b = f.normalize(raw, raw * 10)
    assert a.shape == b.shape == raw.shape and a.min() >= 0 and b.max() <= 1
    assert f.to_dict()["normalization"]["autoencoder"]["method"] == "log_sigmoid"


def test_standardised_autoencoder_errors():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(600, 6))
    X[:, 0] *= 20                                                        # one very noisy feature
    cfg = {"epochs": 3, "hidden_layers": [8], "latent_dim": 3, "patience": 2, "batch_size": 64}
    std = AutoencoderDetector(AutoencoderConfig(error_weighting="standardized", **cfg), 1).fit(X[:500], X[500:])
    uni = AutoencoderDetector(AutoencoderConfig(error_weighting="uniform", **cfg), 1).fit(X[:500], X[500:])
    fe = std.feature_errors(X[:50])
    np.testing.assert_allclose(std.reconstruction_error(X[:50]), fe.mean(axis=1), rtol=1e-5)
    assert std.feature_scale.shape == (6,) and np.all(std.feature_scale > 0)
    # standardisation stops the noisy feature from dominating the per-feature error profile
    share_std = fe[:, 0].mean() / fe.mean(axis=1).mean() / 6
    fe_u = uni.feature_errors(X[:50])
    share_uni = fe_u[:, 0].mean() / fe_u.mean(axis=1).mean() / 6
    assert share_std < share_uni
    assert std.describe()["error_weighting"] == "standardized"
