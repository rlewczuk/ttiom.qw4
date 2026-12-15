# SPDX-License-Identifier: Apache-2.0
"""Tests for standalone ttiom-convert usage-profile (no manifest.json)."""

import pytest

from ttiom.convert import cli, usage_profile
from ttiom.ref import usage_profile as ref_up


def test_usage_profile_install_validates_and_writes_without_manifest(mini_profile, tmp_path):
    dst = tmp_path / "out" / "usage-profile.shipped"
    prof = usage_profile.install(mini_profile, dst, layers=4, experts=4)

    assert dst.is_file()
    assert dst.read_bytes() == mini_profile.read_bytes()
    assert not (dst.parent / "manifest.json").exists()
    assert prof.counts.shape == (4, 4)
    assert ref_up.read(dst).counts.tolist() == prof.counts.tolist()


def test_usage_profile_install_rejects_wrong_shape(mini_profile, tmp_path):
    dst = tmp_path / "bad.shipped"
    with pytest.raises(ValueError):
        usage_profile.install(mini_profile, dst, layers=8, experts=4)
    assert not dst.exists()


def test_cli_usage_profile(mini_profile, tmp_path):
    dst = tmp_path / "cli.shipped"
    rc = cli.main(
        ["usage-profile", "--profile", str(mini_profile), "--output", str(dst), "--layers", "4", "--experts", "4"]
    )
    assert rc == 0
    assert dst.read_bytes() == mini_profile.read_bytes()
    assert not (tmp_path / "manifest.json").exists()
