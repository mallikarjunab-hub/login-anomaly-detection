"""Contextual feature extraction and user behavioural baselines (FR-03, FR-04).

The extractor walks login events in chronological order and keeps one
``UserState`` per user. Each event's features are computed from the user's
state *before* the event is added, so a feature can only depend on the past:
no future records leak into the evaluation of earlier events.

Because the state is the user's behavioural baseline, it is saved with the
trained model. Detection on a later dataset continues from that state, so
"new IP for this user" means new relative to all history seen so far.

Users with fewer than ``min_history`` prior logins have no trustworthy
baseline. Their baseline-dependent features (novelty, habit deviation) are
set to neutral values and the event is tagged ``history_status =
'insufficient'``, so being new is never by itself a reason to be flagged.
Signals that need no baseline (failed-login bursts, login frequency) still
apply.

Besides per-user state the extractor keeps a short rolling window per IP
address across *all* users. It exposes behaviour no single account shows:
one address hammering logins (bots, credential stuffing) or trying many
different accounts (password spraying).
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from app.config import FeatureConfig

TWO_PI = 2 * math.pi
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass
class UserState:
    n: int = 0
    n_failed: int = 0
    first_ts: Optional[pd.Timestamp] = None
    last_ts: Optional[pd.Timestamp] = None
    last_ip: Optional[str] = None
    last_location: Optional[str] = None
    last_country: Optional[str] = None
    last_device: Optional[str] = None
    last_browser: Optional[str] = None
    ips: Counter = field(default_factory=Counter)
    locations: Counter = field(default_factory=Counter)
    countries: Counter = field(default_factory=Counter)
    devices: Counter = field(default_factory=Counter)
    browsers: Counter = field(default_factory=Counter)
    hour_hist: np.ndarray = field(default_factory=lambda: np.zeros(24))
    dow_hist: np.ndarray = field(default_factory=lambda: np.zeros(7))
    recent: Deque[pd.Timestamp] = field(default_factory=deque)
    recent_failed: Deque[pd.Timestamp] = field(default_factory=deque)
    consecutive_failed: int = 0
    # Welford running stats of log(hours between logins)
    gap_n: int = 0
    gap_mean: float = 0.0
    gap_m2: float = 0.0
    # --- extended baseline (feature schema v2)
    subnets: Counter = field(default_factory=Counter)       # masked /24 (IPv4) or /48 (IPv6) networks
    hour_sin_sum: float = 0.0                                # running circular statistics of login hour
    hour_cos_sum: float = 0.0
    dur_n: int = 0                                           # Welford stats of log(session duration)
    dur_mean: float = 0.0
    dur_m2: float = 0.0

    @property
    def gap_std(self) -> float:
        return math.sqrt(self.gap_m2 / (self.gap_n - 1)) if self.gap_n > 1 else 0.0

    @property
    def dur_std(self) -> float:
        return math.sqrt(self.dur_m2 / (self.dur_n - 1)) if self.dur_n > 1 else 0.0

    def hour_circular(self) -> tuple[float, float]:
        """(mean hour, circular std in hours) of the user's past logins."""
        if self.n == 0:
            return 0.0, 12.0
        c, s_ = self.hour_cos_sum / self.n, self.hour_sin_sum / self.n
        r = min(max(math.hypot(c, s_), 1e-9), 1.0)
        mean = (math.atan2(s_, c) % TWO_PI) * 24 / TWO_PI
        std = math.sqrt(-2.0 * math.log(r)) * 24 / TWO_PI
        return mean, min(std, 12.0)

    def __setstate__(self, state):  # models pickled before schema v2 lack the new fields
        defaults = UserState().__dict__
        self.__dict__.update({**defaults, **state})


# Feature groups: which source attribute each feature needs (None = always available).
FEATURE_SPECS: Dict[str, Optional[str]] = {
    "hour_sin": None, "hour_cos": None, "dow_sin": None, "dow_cos": None, "is_weekend": None,
    "hour_rarity": None, "dow_rarity": None,
    "logins_short_window": None, "logins_long_window": None,
    "log_hours_since_last": None, "gap_zscore": None,
    "is_failed": "login_status", "failed_long_window": "login_status",
    "consecutive_failed": "login_status", "user_fail_rate": "login_status",
    "ip_change": "ip_address", "ip_new": "ip_address", "ip_rarity": "ip_address", "ip_shared_users": "ip_address",
    "location_change": "location", "location_new": "location", "country_new": "location",
    "location_change_speed": "location",
    "device_change": "device", "device_new": "device", "device_rarity": "device",
    "browser_change": "browser", "browser_new": "browser",
    "log_session_duration": "session_duration",
    # extended (schema v2)
    "hour_circular_deviation": None,
    "ip_subnet_new": "ip_address", "ip_logins_short_window": "ip_address", "ip_users_long_window": "ip_address",
    "session_duration_zscore": "session_duration",
    # population context (schema v3): how unusual the value is across *all* earlier logins to the service.
    # Needs no personal baseline, so it still informs logins of new users (see docs/DATASET_RBA.md).
    "country_global_rarity": "location", "device_global_rarity": "device",
    # device fan-out (schema v4): how many *other* accounts logged in from this same device within the long window.
    # One machine signing in as many accounts is credential stuffing or lateral movement (docs/DATASET_LANL.md).
    "device_users_long_window": "device",
}
POPULATION_FEATURES = {"country_global_rarity", "device_global_rarity"}
# Only meaningful when the device field identifies one machine (a hostname or device id), not a device type such as
# "mobile", which thousands of accounts share by definition. Opt-in: FeatureConfig.device_fanout.
DEVICE_FANOUT_FEATURES = {"device_users_long_window"}
# Named groups for FeatureConfig.exclude ("group:<name>"), e.g. to drop signals a data set cannot support.
FEATURE_GROUPS: Dict[str, Set[str]] = {
    "time": {"hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "hour_rarity", "dow_rarity",
             "hour_circular_deviation", "gap_zscore", "log_hours_since_last", "logins_short_window", "logins_long_window"},
    "failure": {"is_failed", "failed_long_window", "consecutive_failed", "user_fail_rate"},
    "session": {"log_session_duration", "session_duration_zscore"},
    "population": set(POPULATION_FEATURES),
    # per-attribute groups of the personal (per-user) signals, for data whose IPs, browsers or devices are unreliable
    "ip": {"ip_change", "ip_new", "ip_rarity", "ip_shared_users", "ip_subnet_new", "ip_logins_short_window",
           "ip_users_long_window"},
    "browser": {"browser_change", "browser_new"},
    "device": {"device_change", "device_new", "device_rarity"},
    "fanout": set(DEVICE_FANOUT_FEATURES),
}


def expand_exclusions(items: Iterable[str]) -> Set[str]:
    """Feature names from FeatureConfig.exclude; raises ValueError for unknown names or groups."""
    out: Set[str] = set()
    for item in items:
        if item.startswith("group:"):
            group = FEATURE_GROUPS.get(item[len("group:"):])
            if group is None:
                raise ValueError(f"unknown feature group '{item}' (known: {', '.join('group:' + g for g in FEATURE_GROUPS)})")
            out |= group
        elif item in FEATURE_SPECS:
            out.add(item)
        else:
            raise ValueError(f"unknown feature '{item}'")
    return out
EXTENDED_FEATURES = {
    "hour_circular_deviation", "ip_subnet_new", "ip_logins_short_window", "ip_users_long_window",
    "session_duration_zscore",
}
FEATURE_SCHEMA_VERSION = 4
# Features that need an established baseline; neutralised for users with insufficient history.
BASELINE_FEATURES = {
    "hour_rarity", "dow_rarity", "gap_zscore", "user_fail_rate",
    "ip_change", "ip_new", "ip_rarity", "location_change", "location_new", "country_new",
    "location_change_speed", "device_change", "device_new", "device_rarity", "browser_change", "browser_new",
    "hour_circular_deviation", "ip_subnet_new", "session_duration_zscore",
}
CATEGORICAL_SOURCES = ("device", "browser")


def feature_names_for(attributes: Iterable[str], extended: bool = True, population: bool = True,
                      exclude: Iterable[str] = (), device_fanout: bool = True) -> List[str]:
    attrs, dropped = set(attributes), expand_exclusions(exclude)
    return [f for f, src in FEATURE_SPECS.items()
            if (src is None or src in attrs) and (extended or f not in EXTENDED_FEATURES)
            and (population or f not in POPULATION_FEATURES)
            and (device_fanout or f not in DEVICE_FANOUT_FEATURES) and f not in dropped]


def global_surprise(count: int, total: int) -> float:
    """-log of the (add-one smoothed) share of earlier logins with this value: 0 for a value every login has,
    large for one never seen before. Values seen once in a million logins score ~13.8."""
    return math.log((total + 1.0) / (count + 1.0))


def _country(location: Optional[str]) -> Optional[str]:
    if not isinstance(location, str):
        return None
    return location.split("/")[0].strip() or None


def _present(v: Any) -> bool:
    return isinstance(v, str) and v != ""


class ContextFeatureExtractor:
    """Stateful, causal feature extractor. Pickle-able (saved with the model)."""

    def __init__(self, config: FeatureConfig, attributes: Iterable[str]):
        self.config = config
        self.attributes = [a for a in attributes if a != "label"]
        self.feature_names = feature_names_for(self.attributes, getattr(config, "extended_features", True),
                                               getattr(config, "population_features", False), getattr(config, "exclude", ()),
                                               getattr(config, "device_fanout", False))
        if not self.feature_names:
            raise ValueError("every feature is excluded; keep at least one")
        self.schema_version = FEATURE_SCHEMA_VERSION
        self.users: Dict[str, UserState] = {}
        self.ip_users: Dict[str, Set[str]] = {}
        # rolling (timestamp, user) events per IP over the long window, across all users
        self.ip_recent: Dict[str, Deque] = {}
        # rolling (timestamp, user) events per device over the long window, and the users in each window with
        # their event counts (so "distinct other users" is O(1)); filled only when the fan-out feature is on
        self.device_recent: Dict[str, Deque] = {}
        self.device_recent_users: Dict[str, Counter] = {}
        # population counts behind the *_global_rarity features
        self.country_counts: Counter = Counter()
        self.device_counts: Counter = Counter()
        self.events_seen = 0
        self.last_event_ts: Optional[pd.Timestamp] = None

    def __setstate__(self, state):
        state.setdefault("ip_recent", {})
        state.setdefault("device_recent", {})
        state.setdefault("device_recent_users", {})
        state.setdefault("country_counts", Counter())
        state.setdefault("device_counts", Counter())
        state.setdefault("schema_version", 1)
        self.__dict__.update(state)

    # ------------------------------------------------------------------ core
    def transform(self, records: pd.DataFrame, update_state: bool = True) -> pd.DataFrame:
        """Compute features for ``records`` (must be sorted by ``ts``).

        Returns a frame aligned with ``records`` containing the model features
        plus ``history_status`` and ``prior_logins``.
        """
        cfg = self.config
        short_w = pd.Timedelta(hours=cfg.short_window_hours)
        long_w = pd.Timedelta(hours=cfg.long_window_hours)
        has = set(self.attributes)
        users = self.users if update_state else {k: _copy_state(v) for k, v in self.users.items()}
        ip_users = self.ip_users if update_state else {k: set(v) for k, v in self.ip_users.items()}
        ip_recent = self.ip_recent if update_state else {k: deque(v) for k, v in self.ip_recent.items()}
        fanout = "device_users_long_window" in self.feature_names
        device_recent = self.device_recent if update_state else {k: deque(v) for k, v in self.device_recent.items()}
        device_recent_users = (self.device_recent_users if update_state
                               else {k: Counter(v) for k, v in self.device_recent_users.items()})
        country_counts = self.country_counts if update_state else Counter(self.country_counts)
        device_counts = self.device_counts if update_state else Counter(self.device_counts)
        country_total, device_total = sum(country_counts.values()), sum(device_counts.values())
        sweep_every, since_sweep = 5000, 0

        cols = {name: np.zeros(len(records)) for name in self.feature_names}
        history_status = np.empty(len(records), dtype=object)
        prior_logins = np.zeros(len(records), dtype=int)
        hour_density = np.zeros(len(records))  # Review signal, not a model input
        bandwidth = float(getattr(cfg, "hour_density_bandwidth", 1.5))

        it = zip(
            records["user_token"].to_numpy(), records["ts"].to_numpy(),
            _col(records, "ip_token"), _col(records, "location"), _col(records, "device"),
            _col(records, "browser"), _col(records, "login_success"), _col(records, "session_duration"),
            _col(records, "ip_masked"),
        )
        for i, (user, ts_raw, ip, loc, dev, brw, success, duration, subnet_raw) in enumerate(it):
            ts = pd.Timestamp(ts_raw)
            subnet = subnet_raw if _present(subnet_raw) and subnet_raw != "invalid" else None
            since_sweep += 1
            if since_sweep >= sweep_every:  # drop IP windows that went quiet, keeps state small
                since_sweep = 0
                for key in [k for k, dq in ip_recent.items() if not dq or ts - dq[-1][0] > long_w]:
                    del ip_recent[key]
                for key in [k for k, dq in device_recent.items() if not dq or ts - dq[-1][0] > long_w]:
                    del device_recent[key]
                    device_recent_users.pop(key, None)
            st = users.get(user)
            if st is None:
                st = users[user] = UserState(first_ts=ts)
            n = st.n
            established = n >= cfg.min_history
            history_status[i] = "established" if established else "insufficient"
            prior_logins[i] = n
            failed = (success == 0) if (success is not None and not _isnan(success)) else False

            # --- windows (prune before reading)
            while st.recent and ts - st.recent[0] > long_w:
                st.recent.popleft()
            while st.recent_failed and ts - st.recent_failed[0] > long_w:
                st.recent_failed.popleft()

            hour = ts.hour + ts.minute / 60.0
            dow = ts.dayofweek
            f = {}
            f["hour_sin"], f["hour_cos"] = math.sin(TWO_PI * hour / 24), math.cos(TWO_PI * hour / 24)
            f["dow_sin"], f["dow_cos"] = math.sin(TWO_PI * dow / 7), math.cos(TWO_PI * dow / 7)
            f["is_weekend"] = float(dow >= 5)
            f["logins_long_window"] = math.log1p(len(st.recent))
            f["logins_short_window"] = math.log1p(_count_within(reversed(st.recent), ts, short_w))
            hours_since = (ts - st.last_ts).total_seconds() / 3600.0 if st.last_ts is not None else None
            log_gap = math.log1p(max(hours_since, 0.0)) if hours_since is not None else math.log1p(cfg.long_window_hours)
            f["log_hours_since_last"] = log_gap

            if n > 0:
                window = [(int(ts.hour) + d) % 24 for d in range(-cfg.hour_tolerance, cfg.hour_tolerance + 1)]
                f["hour_rarity"] = 1.0 - st.hour_hist[window].sum() / n
                f["dow_rarity"] = 1.0 - st.dow_hist[dow] / n
            f["gap_zscore"] = (log_gap - st.gap_mean) / (st.gap_std + 0.25) if (hours_since is not None and st.gap_n > 1) else 0.0
            if n > 0:
                mean_h, std_h = st.hour_circular()
                dist = abs(hour - mean_h) % 24
                dist = min(dist, 24 - dist)
                f["hour_circular_deviation"] = dist / (std_h + 1.0)

            if "login_status" in has:
                f["is_failed"] = float(failed)
                f["failed_long_window"] = math.log1p(len(st.recent_failed))
                f["consecutive_failed"] = math.log1p(st.consecutive_failed)
                f["user_fail_rate"] = st.n_failed / n if n else 0.0

            if "ip_address" in has and _present(ip):
                f["ip_change"] = float(st.last_ip is not None and ip != st.last_ip)
                f["ip_new"] = float(st.ips[ip] == 0 and n > 0)
                f["ip_rarity"] = 1.0 - st.ips[ip] / n if n else 0.0
                others = ip_users.get(ip, set()) - {user}
                f["ip_shared_users"] = math.log1p(len(others))
                f["ip_subnet_new"] = float(subnet is not None and st.subnets[subnet] == 0 and n > 0)
                dq = ip_recent.get(ip)
                if dq:
                    while dq and ts - dq[0][0] > long_w:
                        dq.popleft()
                    f["ip_logins_short_window"] = math.log1p(_count_within((t for t, _ in reversed(dq)), ts, short_w))
                    f["ip_users_long_window"] = math.log1p(len({u for _, u in dq} - {user}))
            if "location" in has and _present(loc):
                country = _country(loc)
                changed = st.last_location is not None and loc != st.last_location
                f["location_change"] = float(changed)
                f["location_new"] = float(st.locations[loc] == 0 and n > 0)
                f["country_new"] = float(country is not None and st.countries[country] == 0 and n > 0)
                country_changed = st.last_country is not None and country != st.last_country
                f["location_change_speed"] = (1.0 / (1.0 + hours_since)) if (country_changed and hours_since is not None) else 0.0
                if country is not None:
                    f["country_global_rarity"] = global_surprise(country_counts[country], country_total)
            if "device" in has and _present(dev):
                f["device_change"] = float(st.last_device is not None and dev != st.last_device)
                f["device_new"] = float(st.devices[dev] == 0 and n > 0)
                f["device_rarity"] = 1.0 - st.devices[dev] / n if n else 0.0
                f["device_global_rarity"] = global_surprise(device_counts[dev], device_total)
                if fanout:
                    dq = device_recent.get(dev)
                    if dq:
                        seen = device_recent_users[dev]
                        while dq and ts - dq[0][0] > long_w:
                            _, old = dq.popleft()
                            seen[old] -= 1
                            if seen[old] <= 0:
                                del seen[old]
                        f["device_users_long_window"] = math.log1p(len(seen) - (1 if user in seen else 0))
            if "browser" in has and _present(brw):
                f["browser_change"] = float(st.last_browser is not None and brw != st.last_browser)
                f["browser_new"] = float(st.browsers[brw] == 0 and n > 0)
            if "session_duration" in has:
                has_dur = duration is not None and not _isnan(duration)
                f["log_session_duration"] = math.log1p(duration) if has_dur else 0.0
                if has_dur and st.dur_n > 1:
                    f["session_duration_zscore"] = (math.log1p(duration) - st.dur_mean) / (st.dur_std + 0.25)

            if established:
                hour_density[i] = hour_density_surprise(st.hour_hist, n, hour, bandwidth)
            else:
                for name in BASELINE_FEATURES:
                    if name in f:
                        f[name] = 0.0
            for name, value in f.items():
                if name in cols:
                    cols[name][i] = value

            # --- update baseline with this event
            if hours_since is not None:
                st.gap_n += 1
                delta = log_gap - st.gap_mean
                st.gap_mean += delta / st.gap_n
                st.gap_m2 += delta * (log_gap - st.gap_mean)
            st.n += 1
            st.last_ts = ts
            st.recent.append(ts)
            st.hour_hist[int(ts.hour)] += 1
            st.dow_hist[dow] += 1
            st.hour_sin_sum += f["hour_sin"]
            st.hour_cos_sum += f["hour_cos"]
            if "session_duration" in has and duration is not None and not _isnan(duration):
                x = math.log1p(duration)
                st.dur_n += 1
                d0 = x - st.dur_mean
                st.dur_mean += d0 / st.dur_n
                st.dur_m2 += d0 * (x - st.dur_mean)
            if failed:
                st.n_failed += 1
                st.recent_failed.append(ts)
                st.consecutive_failed += 1
            elif success is not None and not _isnan(success):
                st.consecutive_failed = 0
            if _present(ip):
                st.ips[ip] += 1
                st.last_ip = ip
                ip_users.setdefault(ip, set()).add(user)
                ip_recent.setdefault(ip, deque()).append((ts, user))
                if subnet is not None:
                    st.subnets[subnet] += 1
            if _present(loc):
                st.locations[loc] += 1
                st.last_location = loc
                c = _country(loc)
                if c:
                    st.countries[c] += 1
                    st.last_country = c
                    country_counts[c] += 1
                    country_total += 1
            if _present(dev):
                device_counts[dev] += 1
                device_total += 1
                st.devices[dev] += 1
                st.last_device = dev
                if fanout:
                    device_recent.setdefault(dev, deque()).append((ts, user))
                    device_recent_users.setdefault(dev, Counter())[user] += 1
            if _present(brw):
                st.browsers[brw] += 1
                st.last_browser = brw

        if update_state and len(records):
            self.events_seen += len(records)
            self.last_event_ts = pd.Timestamp(records["ts"].iloc[-1])

        out = pd.DataFrame(cols, index=records.index)
        out["history_status"] = history_status
        out["prior_logins"] = prior_logins
        out["hour_density_surprise"] = hour_density
        for src in CATEGORICAL_SOURCES:
            if src in has:
                out[f"cat_{src}"] = records[src].fillna("unknown").astype(str).to_numpy()
        return out

    @property
    def categorical_columns(self) -> List[str]:
        return [f"cat_{c}" for c in CATEGORICAL_SOURCES if c in self.attributes]

    # ------------------------------------------------------------------ baselines
    def user_profile(self, user: str) -> Optional[Dict[str, Any]]:
        st = self.users.get(user)
        if st is None:
            return None
        n = st.n
        span_days = (max((st.last_ts - st.first_ts).total_seconds() / 86400.0, 1.0)
                     if st.first_ts is not None and st.last_ts is not None else 1.0)
        top_hours = np.argsort(-st.hour_hist)[:4]
        return {
            "user_token": user,
            "history_status": "established" if n >= self.config.min_history else "insufficient",
            "total_logins": n,
            "failed_logins": st.n_failed,
            "failure_rate": round(st.n_failed / n, 4) if n else 0.0,
            "first_seen": st.first_ts.isoformat() if st.first_ts is not None else None,
            "last_seen": st.last_ts.isoformat() if st.last_ts is not None else None,
            "avg_logins_per_day": round(n / span_days, 3),
            "typical_hours": [int(h) for h in top_hours if st.hour_hist[h] > 0],
            "hour_distribution": [int(x) for x in st.hour_hist],
            "common_days": [DAY_NAMES[d] for d in np.argsort(-st.dow_hist)[:3] if st.dow_hist[d] > 0],
            "day_distribution": {DAY_NAMES[d]: int(st.dow_hist[d]) for d in range(7)},
            "median_hours_between_logins": round(math.expm1(st.gap_mean), 3) if st.gap_n else None,
            "known_devices": dict(st.devices.most_common()),
            "known_browsers": dict(st.browsers.most_common()),
            "known_locations": dict(st.locations.most_common()),
            "distinct_ips": len(st.ips),
            "distinct_networks": len(st.subnets),
            "usual_hour": round(st.hour_circular()[0], 2) if n else None,
            "hour_spread": round(st.hour_circular()[1], 2) if n else None,
            "usual_hour_window": _usual_window(st, self.config.hour_tolerance) if n else None,
            "median_session_minutes": round(math.expm1(st.dur_mean) / 60.0, 1) if st.dur_n else None,
        }

    def users_overview(self) -> List[Dict[str, Any]]:
        out = []
        for user, st in self.users.items():
            out.append({
                "user_token": user,
                "total_logins": st.n,
                "failed_logins": st.n_failed,
                "history_status": "established" if st.n >= self.config.min_history else "insufficient",
                "distinct_devices": len(st.devices),
                "distinct_locations": len(st.locations),
                "distinct_ips": len(st.ips),
                "last_seen": st.last_ts.isoformat() if st.last_ts is not None else None,
            })
        return sorted(out, key=lambda d: -d["total_logins"])


_BIN_CENTRES = np.arange(24) + 0.5


def hour_density_surprise(hour_hist: np.ndarray, n: int, hour: float, bandwidth: float = 1.5) -> float:
    """-log density of ``hour`` under a smoothed circular model of the user's past login hours.

    A Gaussian kernel (``bandwidth`` hours) over the 24-bin hour histogram, wrapped at midnight,
    with a small floor so "never at this hour" stays finite. High values mean the user has
    (almost) never logged in near this time of day. Used by the Review level, not by the models:
    on its own it separates off-hours logins far better than the averaged autoencoder error
    (see docs/EXPERIMENTS.md, "Review level").
    """
    d = np.abs((hour - _BIN_CENTRES + 12.0) % 24.0 - 12.0)
    density = (float(hour_hist @ np.exp(-0.5 * (d / bandwidth) ** 2)) + 0.05) / (n + 1.0)
    return -math.log(density)


def _count_within(newest_first: Iterable[pd.Timestamp], ts: pd.Timestamp, window: pd.Timedelta) -> int:
    """How many of the timestamps, given newest first, are at most ``window`` before ``ts``.

    The rolling windows are kept in time order, so the count can stop at the first timestamp outside the window.
    Scanning the whole long window instead is quadratic for accounts with thousands of logins a day (measured on the
    LANL data: 8.6 of every 10.6 seconds of feature extraction).
    """
    n = 0
    for t in newest_first:
        if ts - t > window:
            break
        n += 1
    return n


def _usual_window(st: UserState, tolerance: int) -> List[int]:
    """Start / end hour (inclusive, may wrap midnight) of the user's busiest 1+2*tolerance hour window."""
    width = 2 * tolerance + 1
    sums = [sum(st.hour_hist[(h + d) % 24] for d in range(width)) for h in range(24)]
    start = int(np.argmax(sums))
    return [start, (start + width - 1) % 24]


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name in df.columns:
        return df[name].astype(object).where(df[name].notna(), None).to_numpy()
    return np.full(len(df), None, dtype=object)


def _isnan(v: Any) -> bool:
    try:
        return bool(np.isnan(v))
    except TypeError:
        return False


def _copy_state(st: UserState) -> UserState:
    import copy
    return copy.deepcopy(st)
