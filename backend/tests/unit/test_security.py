"""Pseudonymisation, IP masking and API-key checks (app/core/security.py)."""
import os
import stat

import pytest

from app.core import security
from app.core.security import (
    _read_or_create_secret,
    is_valid_ip,
    mask_ip,
    pseudonymize_ip,
    pseudonymize_user,
    verify_admin_key,
)


class TestPseudonymizeUser:
    def test_stable_and_prefixed(self):
        assert pseudonymize_user("alice") == pseudonymize_user("alice")
        assert pseudonymize_user("alice").startswith("u_")
        assert len(pseudonymize_user("alice")) == 2 + 16

    def test_surrounding_whitespace_is_ignored(self):
        assert pseudonymize_user(" alice ") == pseudonymize_user("alice")

    def test_case_is_significant(self):
        # user IDs are case-sensitive in most identity systems; do not merge "Alice" and "alice"
        assert pseudonymize_user("Alice") != pseudonymize_user("alice")

    def test_raw_value_never_appears(self):
        assert "alice" not in pseudonymize_user("alice")

    def test_user_and_ip_namespaces_differ(self):
        assert pseudonymize_user("10.0.0.1")[2:] != pseudonymize_ip("10.0.0.1")[3:]


class TestPseudonymizeIp:
    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_blank_is_none(self, blank):
        assert pseudonymize_ip(blank) is None

    @pytest.mark.parametrize("a, b", [
        ("2001:db8::1", "2001:0DB8:0:0::1"),          # IPv6 spellings
        ("2001:db8::1", " 2001:DB8::1 "),
        ("10.1.2.3", "::ffff:10.1.2.3"),               # IPv4-mapped IPv6
    ])
    def test_equivalent_spellings_share_a_token(self, a, b):
        # regression: tokens used to be computed from the raw string, so these were "different IPs"
        assert pseudonymize_ip(a) == pseudonymize_ip(b)

    def test_different_addresses_differ(self):
        assert pseudonymize_ip("10.1.2.3") != pseudonymize_ip("10.1.2.4")

    def test_invalid_values_still_get_a_token(self):
        # invalid addresses are reported by validation; the token keeps equality for whatever was sent
        assert pseudonymize_ip("not-an-ip") == pseudonymize_ip("NOT-AN-IP")


class TestMaskIp:
    @pytest.mark.parametrize("raw, masked", [
        ("203.0.113.57", "203.0.113.x"),
        (" 203.0.113.57 ", "203.0.113.x"),
        ("2001:db8:abcd:12::1", "2001:db8:abcd::/48"),
        ("::ffff:203.0.113.57", "203.0.113.x"),  # regression: was "::/48"
        ("300.1.1.1", "invalid"),
        ("10.0.0.0/24", "invalid"),
        ("abc", "invalid"),
        ("", None),
        (None, None),
    ])
    def test_mask(self, raw, masked):
        assert mask_ip(raw) == masked

    def test_mask_never_contains_host_part(self):
        assert "57" not in mask_ip("203.0.113.57").split(".")[-1]


@pytest.mark.parametrize("ip, ok", [("1.2.3.4", True), ("::1", True), (" 1.2.3.4 ", True), ("1.2.3", False), ("x", False), (None, False)])
def test_is_valid_ip(ip, ok):
    assert is_valid_ip(ip) is ok


class TestAdminKey:
    def test_verify(self):
        key = security.admin_api_key()
        assert verify_admin_key(key)
        assert not verify_admin_key(key + "x")
        assert not verify_admin_key("")
        assert not verify_admin_key(None)

    def test_secret_file_created_private_and_reused(self, tmp_path):
        path = tmp_path / "s" / "k.txt"
        first = _read_or_create_secret(path, 8)
        assert len(first) == 16
        assert _read_or_create_secret(path, 8) == first
        if os.name == "posix":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
