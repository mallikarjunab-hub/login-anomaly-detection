"""Synthetic, labelled login-activity generator.

The spec requires a labelled test set to compute precision / recall / F1 / FPR
(FR-10). Real labelled login data is scarce, so this module simulates an
organisation's users with stable habits, realistic noise (travel, new
laptops, typos) and six injected attack scenarios:

* ``odd_hour``         - valid login at an hour the user never uses
* ``foreign_location`` - login from an unseen country / IP on the usual device
* ``account_takeover`` - new country + new device + new browser + new IP
* ``brute_force``      - burst of failed logins (optionally followed by a success)
* ``high_frequency``   - many logins in a short window from one new IP (bot / stuffing)
* ``impossible_travel``- distant-country login minutes after a normal one

Rows carry ``is_anomaly`` (0/1) and ``anomaly_type`` so models can be evaluated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

COUNTRIES = {
    "India": ["Hyderabad", "Bengaluru", "Mumbai", "Chennai", "Pune", "Delhi"],
    "United States": ["New York", "Austin", "Seattle", "Chicago"],
    "United Kingdom": ["London", "Manchester"],
    "Germany": ["Berlin", "Munich"],
    "Singapore": ["Singapore"],
}
FOREIGN = {
    "Russia": ["Moscow"], "Brazil": ["Sao Paulo"], "Nigeria": ["Lagos"], "China": ["Shenzhen"],
    "Romania": ["Bucharest"], "Vietnam": ["Hanoi"], "Netherlands": ["Amsterdam"], "Ukraine": ["Kyiv"],
}
DEVICES = ["Windows 11 Desktop", "Windows 10 Laptop", "macOS Laptop", "iPhone", "Android Phone", "Ubuntu Desktop", "iPad"]
BROWSERS = ["Chrome", "Edge", "Firefox", "Safari", "Chrome Mobile", "Samsung Internet"]
ATTACK_DEVICES = ["Linux Server", "Windows 7 Desktop", "Unknown Device", "Android Emulator"]
ATTACK_BROWSERS = ["Python-requests", "Headless Chrome", "Opera", "curl", "Firefox ESR"]


@dataclass
class UserProfile:
    user_id: str
    country: str
    cities: List[str]
    devices: List[str]
    browsers: List[str]
    ips: List[str]
    start_hour: float
    hour_spread: float
    weekend_activity: float
    daily_rate: float
    fail_prob: float
    join_day: int


def _rand_ip(rng: np.random.Generator, prefix: Optional[str] = None) -> str:
    if prefix:
        return f"{prefix}.{rng.integers(2, 254)}"
    return f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(2, 254)}"


def _make_users(rng: np.random.Generator, n_users: int, days: int) -> List[UserProfile]:
    users = []
    countries = list(COUNTRIES)
    weights = np.array([0.6, 0.15, 0.1, 0.1, 0.05])
    for i in range(n_users):
        country = countries[rng.choice(len(countries), p=weights)]
        cities = list(rng.choice(COUNTRIES[country], size=min(len(COUNTRIES[country]), rng.integers(1, 3)), replace=False))
        n_dev = rng.choice([1, 2, 3], p=[0.45, 0.45, 0.10])
        devices = list(rng.choice(DEVICES, size=n_dev, replace=False))
        browsers = list(rng.choice(BROWSERS, size=rng.choice([1, 2], p=[0.7, 0.3]), replace=False))
        prefix = f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}"
        ips = [_rand_ip(rng, prefix) for _ in range(rng.integers(1, 4))]
        shift = rng.random()
        if shift < 0.08:  # night-shift workers: unusual hours are *normal* for them
            start_hour = rng.uniform(19, 23)
        elif shift < 0.2:
            start_hour = rng.uniform(5, 7)
        else:
            start_hour = rng.uniform(8, 11)
        late = rng.random() <= 0.1 and days >= 7  # ~10% join late (needs room for a baseline afterwards)
        join_day = int(rng.integers(days // 2, days - 3)) if late else 0
        users.append(UserProfile(
            user_id=f"emp{i + 1:04d}", country=country, cities=cities, devices=devices, browsers=browsers, ips=ips,
            start_hour=start_hour, hour_spread=rng.uniform(0.7, 2.0), weekend_activity=rng.uniform(0.0, 0.35),
            daily_rate=rng.uniform(0.8, 3.0), fail_prob=rng.uniform(0.01, 0.06), join_day=join_day,
        ))
    return users


def _event(u: UserProfile, ts, ip, country, city, device, browser, success, duration, label, kind, sid):
    return {
        "user_id": u.user_id, "login_timestamp": ts, "ip_address": ip, "country": country, "city": city,
        "device": device, "browser": browser, "login_status": "success" if success else "failed",
        "session_id": sid if success else "", "session_duration": round(duration, 1) if success else "",
        "is_anomaly": int(label), "anomaly_type": kind,
    }


def generate_login_dataset(
    n_users: int = 150,
    days: int = 90,
    anomaly_rate: float = 0.03,
    start: str = "2026-01-05",
    seed: int = 7,
    event_seed: Optional[int] = None,
) -> pd.DataFrame:
    """``seed`` fixes the user population; ``event_seed`` (default: same) fixes the events.

    Re-using ``seed`` with another ``event_seed`` and a later ``start`` simulates a
    *future* period for the same organisation (for detection on new data).
    """
    if n_users < 1 or days < 1:
        raise ValueError("n_users and days must be at least 1")
    users = _make_users(np.random.default_rng(seed), n_users, days)
    rng = np.random.default_rng(seed + 1_000_003 if event_seed is None else event_seed)
    t0 = pd.Timestamp(start)
    rows = []
    sid = 0

    def next_sid():
        nonlocal sid
        sid += 1
        return f"S{sid:07d}"

    # ---------------- normal behaviour
    for u in users:
        for day in range(u.join_day, days):
            date = t0 + pd.Timedelta(days=day)
            weekend = date.dayofweek >= 5
            rate = u.daily_rate * (u.weekend_activity if weekend else 1.0)
            for _ in range(rng.poisson(rate)):
                hour = (u.start_hour + abs(rng.normal(0, u.hour_spread)) * rng.choice([1, 1, 1, 3])) % 24
                ts = date + pd.Timedelta(hours=float(hour)) + pd.Timedelta(seconds=int(rng.integers(0, 3600)))
                device = rng.choice(u.devices)
                browser = rng.choice(u.browsers)
                ip = rng.choice(u.ips)
                country, city = u.country, rng.choice(u.cities)
                r = rng.random()
                if r < 0.01:  # business travel inside home country: new city + new IP, still normal
                    city = rng.choice(COUNTRIES[country])
                    ip = _rand_ip(rng)
                elif r < 0.015:  # bought a new device: legit, becomes part of the profile
                    new_dev = rng.choice(DEVICES)
                    if new_dev not in u.devices:
                        u.devices.append(new_dev)
                    device = new_dev
                elif r < 0.03:  # mobile / hotspot IP
                    ip = _rand_ip(rng)
                duration = float(rng.lognormal(7.3, 0.8))
                if rng.random() < u.fail_prob:  # typo then successful retry
                    rows.append(_event(u, ts, ip, country, city, device, browser, False, 0, 0, "normal", None))
                    ts = ts + pd.Timedelta(seconds=int(rng.integers(5, 90)))
                rows.append(_event(u, ts, ip, country, city, device, browser, True, duration, 0, "normal", next_sid()))

    n_normal = len(rows)
    n_attack_events_target = int(n_normal * anomaly_rate / (1 - anomaly_rate))

    # ---------------- injected anomalies
    established = [u for u in users if u.join_day < days * 0.3] or users
    warmup = min(14, days // 3)  # let baselines form before the first attack
    kinds = ["odd_hour", "foreign_location", "account_takeover", "brute_force", "high_frequency", "impossible_travel"]
    kind_weights = np.array([0.2, 0.2, 0.2, 0.15, 0.1, 0.15])
    produced = 0
    while produced < n_attack_events_target:
        u = established[rng.integers(len(established))]
        kind = kinds[rng.choice(len(kinds), p=kind_weights)]
        day = int(rng.integers(min(max(u.join_day, warmup), days - 1), days))
        date = t0 + pd.Timedelta(days=day)
        f_country = rng.choice(list(FOREIGN))
        f_city = FOREIGN[f_country][0]
        if kind == "odd_hour":
            usual = u.start_hour
            hour = (usual + rng.uniform(8, 14)) % 24
            ts = date + pd.Timedelta(hours=float(hour))
            rows.append(_event(u, ts, rng.choice(u.ips), u.country, rng.choice(u.cities), rng.choice(u.devices),
                               rng.choice(u.browsers), True, float(rng.lognormal(8.3, 0.5)), 1, kind, next_sid()))
            produced += 1
        elif kind == "foreign_location":
            ts = date + pd.Timedelta(hours=float(rng.uniform(0, 24)))
            rows.append(_event(u, ts, _rand_ip(rng), f_country, f_city, rng.choice(u.devices), rng.choice(u.browsers),
                               True, float(rng.lognormal(7.0, 1.0)), 1, kind, next_sid()))
            produced += 1
        elif kind == "account_takeover":
            ts = date + pd.Timedelta(hours=float(rng.uniform(0, 24)))
            rows.append(_event(u, ts, _rand_ip(rng), f_country, f_city, rng.choice(ATTACK_DEVICES),
                               rng.choice(ATTACK_BROWSERS), True, float(rng.lognormal(6.0, 1.2)), 1, kind, next_sid()))
            produced += 1
        elif kind == "brute_force":
            ts = date + pd.Timedelta(hours=float(rng.uniform(0, 24)))
            ip = _rand_ip(rng)
            device, browser = rng.choice(ATTACK_DEVICES), rng.choice(ATTACK_BROWSERS)
            n = int(rng.integers(4, 12))
            for k in range(n):
                ts = ts + pd.Timedelta(seconds=int(rng.integers(3, 40)))
                rows.append(_event(u, ts, ip, f_country, f_city, device, browser, False, 0, 1, kind, None))
            produced += n
            if rng.random() < 0.4:
                ts = ts + pd.Timedelta(seconds=int(rng.integers(3, 40)))
                rows.append(_event(u, ts, ip, f_country, f_city, device, browser, True, float(rng.lognormal(5.5, 1)), 1, kind, next_sid()))
                produced += 1
        elif kind == "high_frequency":
            ts = date + pd.Timedelta(hours=float(rng.uniform(0, 24)))
            ip = _rand_ip(rng)
            n = int(rng.integers(5, 12))
            for _ in range(n):
                ts = ts + pd.Timedelta(seconds=int(rng.integers(20, 240)))
                rows.append(_event(u, ts, ip, u.country, rng.choice(u.cities), rng.choice(u.devices), rng.choice(ATTACK_BROWSERS),
                                   True, float(rng.uniform(5, 60)), 1, kind, next_sid()))
            produced += n
        elif kind == "impossible_travel":
            hour = (u.start_hour + rng.normal(0, 0.5)) % 24
            ts = date + pd.Timedelta(hours=float(hour))
            rows.append(_event(u, ts, rng.choice(u.ips), u.country, rng.choice(u.cities), rng.choice(u.devices),
                               rng.choice(u.browsers), True, float(rng.lognormal(7.3, 0.8)), 0, "normal", next_sid()))
            ts = ts + pd.Timedelta(minutes=int(rng.integers(5, 60)))
            rows.append(_event(u, ts, _rand_ip(rng), f_country, f_city, rng.choice(u.devices), rng.choice(u.browsers),
                               True, float(rng.lognormal(7.0, 1.0)), 1, kind, next_sid()))
            produced += 1

    df = pd.DataFrame(rows).sort_values("login_timestamp", kind="mergesort").reset_index(drop=True)
    df["login_timestamp"] = df["login_timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df
