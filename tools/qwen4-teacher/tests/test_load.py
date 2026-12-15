# SPDX-License-Identifier: Apache-2.0
"""The load checks on the tiny checkpoint and its broken variants."""

import importlib
import json

import pytest
import torch

from ttiom_qwen4_teacher import load, mtp
from ttiom_qwen4_teacher import tiny as tiny_builder


def _mtp_keys(checkpoint) -> set[str]:
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    return {k for k in index["weight_map"] if k.startswith("mtp.")}


def test_text_only_load_ignores_the_visual_keys_and_loads_mtp(tiny):
    model = load.load_model(tiny)
    names = {n for n, _ in model.named_parameters()}
    assert not any(n.startswith("model.visual.") for n in names)
    assert "lm_head.weight" in names
    head = model.lm_head.weight
    assert torch.equal(head, load.checkpoint_tensor(tiny, "lm_head.weight"))
    mtp_names = {n for n in names if n.startswith("mtp.")}
    assert mtp_names == _mtp_keys(tiny) and len(mtp_names) == 31
    for name in sorted(mtp_names):
        p = dict(model.named_parameters())[name]
        assert p.dtype == torch.bfloat16 and torch.equal(p, load.checkpoint_tensor(tiny, name)), name


def _variant(tmp_path, extra):
    return tiny_builder.build(tmp_path / "ck", extra=extra)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"mtp.fc_hidden.bias": torch.zeros(64, dtype=torch.bfloat16)}, r"unused \[.*mtp\.fc_hidden\.bias"),
        ({"mtp.fc_hidden.weight": None}, r"missing \[.*mtp\.fc_hidden\.weight"),
        ({"mtp.layers.0.mlp.gate.weight": None, "mtp.fc_embedding.weight": None}, r"mtp\.fc_embedding\.weight.*gate"),
        (
            {"mtp.fc_hidden.weight": torch.zeros(3, 3, dtype=torch.bfloat16)},
            r"mtp\.fc_hidden\.weight: shape \(3, 3\), need \(64, 64\)",
        ),
    ],
    ids=["extra", "missing", "two-missing", "wrong-shape"],
)
def test_a_wrong_mtp_key_set_is_refused_naming_the_key(tmp_path, extra, match):
    with pytest.raises(load.LoadError, match=match):
        load.load_model(_variant(tmp_path, extra))


def test_a_checkpoint_without_mtp_keys_is_refused(tmp_path):
    full = {k: None for k in _mtp_keys(tiny_builder.build(tmp_path / "full"))}
    with pytest.raises(load.LoadError, match="no mtp.* keys"):
        load.load_model(_variant(tmp_path, full))


def test_the_mtp_ignore_list_gives_a_reason_per_key(tmp_path, monkeypatch):
    assert mtp.IGNORE == {}  # every key of the real checkpoint is used
    monkeypatch.setitem(mtp.IGNORE, "mtp.spare.weight", "kept for the test")
    extra = {"mtp.spare.weight": torch.zeros(2, dtype=torch.bfloat16)}
    assert "mtp.spare.weight" not in dict(load.load_model(_variant(tmp_path, extra)).named_parameters())
    assert all(isinstance(reason, str) and reason for reason in mtp.IGNORE.values())


def test_a_missing_text_key_is_refused_naming_it(tiny_missing_key):
    checkpoint, key = tiny_missing_key
    with pytest.raises(load.LoadError, match=r"missing \[.*layers\.3\.self_attn\.o_proj\.weight"):
        load.load_model(checkpoint)


def test_a_tied_lm_head_is_refused(tiny_tied):
    with pytest.raises(load.LoadError, match="lm_head"):
        load.load_model(tiny_tied)


def test_an_lm_head_unlike_the_checkpoints_is_refused(tiny):
    model = load.load_model(tiny)
    with torch.no_grad():
        model.lm_head.weight[0, 0] += 1
    with pytest.raises(load.LoadError, match="differs from the checkpoint"):
        load.check_lm_head(model, tiny)


def test_gdn_resolves_to_the_torch_fallbacks_and_fla_is_not_importable(tiny):
    assert load.resolved_gdn_kernels() == dict.fromkeys(load.GDN_KERNELS, True)
    for package in load.GDN_PACKAGES:
        with pytest.raises(ImportError):
            importlib.import_module(package)
    load.check_gdn(load.load_model(tiny))


@pytest.mark.parametrize("package", load.GDN_PACKAGES)
def test_an_installed_gdn_package_is_refused_although_the_import_is_hidden(tiny, tmp_path, monkeypatch, package):
    model = load.load_model(tiny)
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(load.LoadError, match=f"{package} is installed"):
        load.check_gdn(model)
