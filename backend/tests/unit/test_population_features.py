"""Population-level context features and configurable feature exclusions (feature schema v3)."""
import math
import pickle

import pandas as pd
import pytest
from pydantic import ValidationError

from app.config import FeatureConfig, TrainingConfig
from app.features.extractor import (
    FEATURE_GROUPS,
    ContextFeatureExtractor,
    expand_exclusions,
    feature_names_for,
    global_surprise,
)
from app.pipeline.explain import contextual_reasons

ATTRS = ["ip_address", "location", "device", "browser", "login_status"]


def _records(rows):
    df = pd.DataFrame(rows, columns=["user_token", "ts", "location", "device"])
    df["ts"] = pd.to_datetime(df["ts"])
    for col in ("ip_token", "ip_masked", "browser", "session_duration"):
        df[col] = None
    df["login_success"] = 1.0
    return df


def _norwegian_service(n=200):
    """Many users logging in from Norway on mobile, then a brand-new user from Romania on a desktop."""
    rows = [(f"u{i % 40}", pd.Timestamp("2020-03-01") + pd.Timedelta(minutes=10 * i), "NO/Oslo/Oslo", "mobile") for i in range(n)]
    rows.append(("new-user", pd.Timestamp("2020-03-01") + pd.Timedelta(minutes=10 * n), "RO/?/?", "desktop"))
    return _records(rows)


def test_global_surprise():
    assert global_surprise(0, 0) == 0.0
    assert global_surprise(99, 99) == pytest.approx(0.0)
    assert global_surprise(0, 999) == pytest.approx(math.log(1000))
    assert global_surprise(1, 1000) > global_surprise(500, 1000)


def test_new_user_from_a_rare_country_is_not_scored_as_usual():
    # regression (found on the RBA data): every baseline feature is 0 for users without history, so a takeover
    # of a new account looked *more* normal than an ordinary login; the population features still carry signal
    ex = ContextFeatureExtractor(FeatureConfig(population_features=True), ATTRS)
    f = ex.transform(_norwegian_service())
    new, usual = f.iloc[-1], f.iloc[-2]
    assert new["history_status"] == "insufficient"
    assert new["country_new"] == 0.0  # personal novelty is still neutralised without history ...
    assert new["country_global_rarity"] > 5 > usual["country_global_rarity"]  # ... but the population view is not
    assert new["device_global_rarity"] > 5 > usual["device_global_rarity"]


def test_population_counts_are_causal_and_saved_with_the_model():
    ex = ContextFeatureExtractor(FeatureConfig(population_features=True), ATTRS)
    recs = _norwegian_service(50)
    f = ex.transform(recs)
    assert f["country_global_rarity"].iloc[0] == 0.0  # nothing seen yet: no information, not "rare"
    assert ex.country_counts["NO"] == 50 and ex.country_counts["RO"] == 1
    clone = pickle.loads(pickle.dumps(ex))
    assert clone.country_counts == ex.country_counts


def test_scoring_without_update_leaves_the_counts_alone():
    ex = ContextFeatureExtractor(FeatureConfig(population_features=True), ATTRS)
    ex.transform(_norwegian_service(30))
    before = dict(ex.country_counts)
    ex.transform(_norwegian_service(30).assign(ts=lambda d: d["ts"] + pd.Timedelta(days=30)), update_state=False)
    assert dict(ex.country_counts) == before


def test_models_saved_before_schema_v3_still_load():
    ex = ContextFeatureExtractor(FeatureConfig(population_features=False), ATTRS)
    state = ex.__dict__.copy()
    del state["country_counts"], state["device_counts"]
    old = ContextFeatureExtractor.__new__(ContextFeatureExtractor)
    old.__setstate__(state)
    f = old.transform(_norwegian_service(20))
    assert "country_global_rarity" not in f.columns


class TestExclusions:
    def test_groups_and_names(self):
        assert expand_exclusions(["group:failure"]) == FEATURE_GROUPS["failure"]
        assert expand_exclusions(["hour_sin", "group:population"]) == {"hour_sin"} | FEATURE_GROUPS["population"]

    @pytest.mark.parametrize("bad", ["group:nope", "not_a_feature"])
    def test_unknown_items_are_rejected(self, bad):
        with pytest.raises(ValueError):
            expand_exclusions([bad])
        with pytest.raises(ValidationError):
            TrainingConfig.model_validate({"features": {"exclude": [bad]}})

    def test_population_features_are_opt_in(self):
        assert not FeatureConfig().population_features
        assert "country_global_rarity" not in ContextFeatureExtractor(FeatureConfig(), ATTRS).feature_names

    def test_excluded_features_are_not_model_inputs(self):
        names = feature_names_for(ATTRS, exclude=["group:time", "group:failure"])
        assert not set(names) & (FEATURE_GROUPS["time"] | FEATURE_GROUPS["failure"])
        assert "country_global_rarity" in names
        assert "country_global_rarity" not in feature_names_for(ATTRS, population=False)

    def test_excluding_everything_is_refused(self):
        everything = list(feature_names_for(ATTRS))
        with pytest.raises(ValueError):
            ContextFeatureExtractor(FeatureConfig(exclude=everything), ATTRS)

    def test_rba_preset_is_valid(self):
        from pathlib import Path
        preset = Path(__file__).resolve().parents[3] / "configs" / "rba.json"
        cfg = TrainingConfig.model_validate_json(preset.read_text())
        assert cfg.features.min_history == 1 and cfg.features.population_features and "group:time" in cfg.features.exclude


def test_reasons_mention_rare_country_and_device():
    r = contextual_reasons(pd.DataFrame([{"country_global_rarity": math.log(2000), "device_global_rarity": math.log(25)},
                                         {"country_global_rarity": 0.2, "device_global_rarity": 0.5}]))
    assert any("country seen in only less than 0.1%" in x for x in r[0])
    assert any("device type seen in only 4.0%" in x for x in r[0])
    assert r[1] == []
