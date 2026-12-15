# SPDX-License-Identifier: Apache-2.0
"""The Teacher's torch MTP layer on the tiny checkpoint: its keys, load, rows, cache and chains."""

import copy
import json

import pytest
import torch
from safetensors import safe_open

from ttiom_qwen4_teacher import load, mtp

_LAYER = "mtp.layers.0."
_HC = ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
# the real checkpoint's 31 mtp.* keys (safetensors headers of /v/data2/models/Qwen4-35B-A3B, 2026-12-15)
REAL_MTP_KEYS = sorted(
    [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        *(f"mtp.hyper_connection_mixer.{n}.weight" for n in _HC),
        *(
            f"{_LAYER}{hc}.{n}.weight"
            for hc in ("attn_hyper_connection", "mlp_hyper_connection")
            for n in (*_HC, "block_inject_weight")
        ),
        *(f"{_LAYER}self_attn.{n}.weight" for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")),
        *(f"{_LAYER}self_attn.indexer.{n}.weight" for n in ("index_qk_proj", "q_layernorm", "k_layernorm")),
        f"{_LAYER}mlp.gate.weight",
        f"{_LAYER}mlp.experts.gate_up_proj",
        f"{_LAYER}mlp.experts.down_proj",
        *(f"{_LAYER}mlp.shared_expert.{n}.weight" for n in ("gate_proj", "up_proj", "down_proj")),
        f"{_LAYER}mlp.shared_expert_gate.weight",
    ]
)


def _tiny_mtp_keys(checkpoint) -> dict[str, tuple[int, ...]]:
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    out = {}
    for key, file in index["weight_map"].items():
        if key.startswith("mtp."):
            with safe_open(checkpoint / file, "pt") as f:
                out[key] = tuple(f.get_slice(key).get_shape())
    return out


def test_the_real_checkpoint_has_31_mtp_keys():
    assert len(REAL_MTP_KEYS) == 31 and len(set(REAL_MTP_KEYS)) == 31


def test_the_tiny_checkpoint_has_the_real_checkpoints_mtp_keys(tiny):
    assert sorted(_tiny_mtp_keys(tiny)) == REAL_MTP_KEYS


def test_the_mtp_module_registers_each_checkpoint_key_once(tiny, text):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(tiny).get_text_config()
    module = mtp.Mtp(config)
    assert sorted(f"mtp.{n}" for n in module.state_dict()) == REAL_MTP_KEYS
    assert module.layer is module.layers[0] and module.layer.self_attn.layer_idx == text["num_hidden_layers"]
    assert module.config.num_hidden_layers == text["num_hidden_layers"] + 1
    assert module.config.layer_types == [*config.layer_types, "indexed_attention"]
    shapes = {f"mtp.{n}": tuple(p.shape) for n, p in module.state_dict().items()}
    assert shapes == _tiny_mtp_keys(tiny)


def test_more_than_one_mtp_layer_is_refused(tiny):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(tiny).get_text_config()
    config.num_mtp_layers = 2
    with pytest.raises(ValueError, match="num_mtp_layers"):
        mtp.Mtp(config)


def test_the_tiny_mtp_weights_are_random_bf16(tiny):
    w = load.checkpoint_tensor(tiny, "mtp.fc_hidden.weight")
    assert w.dtype == torch.bfloat16 and w.float().std() > 0.01
    assert load.checkpoint_tensor(tiny, "mtp.pre_fc_norm_hidden.weight").float().std() > 0.01  # per_stream's slices


def test_the_mtp_has_a_part_and_a_quant_class_and_the_backbone_lists_exclude_it(teacher, text):
    from ttiom_qwen4_teacher import expert_stats, trace

    parts, classes = teacher._parts, teacher._classes
    assert parts["mtp.fc_hidden.weight"] == parts["mtp.pre_fc_norm_hidden.weight"] == "hc"
    assert parts["mtp.fc_embedding.weight"] == parts["mtp.hyper_connection_mixer.hc_norm.weight"] == "hc"
    assert parts[f"{_LAYER}self_attn.q_proj.weight"] == "qsa"
    assert parts[f"{_LAYER}self_attn.indexer.index_qk_proj.weight"] == "indexer"
    assert parts[f"{_LAYER}mlp.gate.weight"] == "router"
    assert parts[f"{_LAYER}mlp.experts.down_proj"] == parts[f"{_LAYER}mlp.shared_expert.up_proj.weight"] == "moe"
    assert classes["mtp.fc_hidden.weight"] == classes["mtp.fc_embedding.weight"] == "mtp_fc"
    assert classes["mtp.pre_fc_norm_hidden.weight"] == "norm"
    assert classes[f"{_LAYER}mlp.experts.gate_up_proj"] == ("expert_gate", "expert_up")
    assert len(trace.routers(teacher.model)) == text["num_hidden_layers"]
    assert [i for i, _ in expert_stats._experts(teacher.model)] == list(range(text["num_hidden_layers"]))


# rows

H, HC, T = 64, 4, 24  # tiny hidden size, hc_count, rows (sparse selection: budget 16, ratio 4)


@pytest.fixture
def t(teacher):
    """The session Teacher, back to the default configuration after the test."""
    teacher.configure()
    yield teacher
    teacher.configure()


def _hidden(n: int, seed: int = 5) -> torch.Tensor:
    return torch.randn(n, HC * H, generator=torch.Generator().manual_seed(seed))


def _raw(checkpoint, key) -> torch.Tensor:
    return load.checkpoint_tensor(checkpoint, key).double()


def _reference(checkpoint, h: torch.Tensor, ids: list[int], variant: str, eps: float) -> dict[str, torch.Tensor]:
    """The spec's drafter row input, in float64 from the raw checkpoint tensors: hnorm, enorm, emb, in."""

    def rms(x, groups):
        x = x.reshape(x.shape[0], groups, -1)
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)

    h = h.double()
    hnorm = rms(h, 1 if variant == "flat" else HC) * (1 + _raw(checkpoint, "mtp.pre_fc_norm_hidden.weight"))
    embed = _raw(checkpoint, "model.language_model.embed_tokens.weight")[ids]
    enorm = rms(embed, 1) * (1 + _raw(checkpoint, "mtp.pre_fc_norm_embedding.weight"))
    emb = enorm @ _raw(checkpoint, "mtp.fc_embedding.weight").T
    fused = hnorm.view(-1, HC, H) @ _raw(checkpoint, "mtp.fc_hidden.weight").T + emb[:, None]
    return {"hnorm": hnorm, "enorm": enorm, "emb": emb, "in": fused.flatten(-2)}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm()).item()


def _capture(teacher, run):
    """run() with hooks on the sites the goldens hook; {site: tensor (rows)}."""
    m, seen = teacher.mtp, {}

    def post(name):
        return lambda mod, args, out: seen.setdefault(name, out.detach().clone())

    handles = [
        m.pre_fc_norm_hidden.register_forward_hook(post("hnorm")),
        m.pre_fc_norm_embedding.register_forward_hook(post("enorm")),
        m.fc_embedding.register_forward_hook(post("emb")),
        m.layer.register_forward_pre_hook(lambda mod, args: seen.setdefault("in", args[0].detach().clone())),
    ]
    try:
        result = run()
    finally:
        for hd in handles:
            hd.remove()
    return result, seen


@pytest.mark.parametrize("variant", ["flat", "per_stream"])
def test_the_row_input_matches_a_float64_evaluation_of_the_spec(t, tiny, make_ids, variant):
    ids = make_ids(T)
    h = _hidden(T)
    t.configure(mtp_hnorm=variant)
    rows, seen = _capture(t, lambda: t.mtp_rows(h, torch.tensor(ids), t.mtp_cache()))
    want = _reference(tiny, h, ids, variant, t.mtp.config.rms_norm_eps)
    for site, value in want.items():
        got = seen[site].reshape(T, -1)
        assert _rel(got, value) <= 1e-6, (variant, site)
    assert rows.start == 0 and rows.out.shape == (T, HC * H) and rows.final.shape == (T, H)
    assert torch.equal(rows.h, h) and rows.ids.tolist() == ids


def test_per_stream_differs_from_flat_on_the_same_rows(t, make_ids):
    ids, h = torch.tensor(make_ids(T)), _hidden(T)
    t.configure(mtp_hnorm="flat")
    flat = t.mtp_rows(h, ids, t.mtp_cache())
    t.configure(mtp_hnorm="per_stream")
    stream = t.mtp_rows(h, ids, t.mtp_cache())
    assert _rel(stream.out, flat.out) > 1e-3 and _rel(stream.final, flat.final) > 1e-3


def test_two_calls_equal_one_call_within_fp32_noise(t, make_ids):
    ids, h = torch.tensor(make_ids(T)), _hidden(T)
    whole = t.mtp_rows(h, ids, t.mtp_cache())
    cache = t.mtp_cache()
    a = t.mtp_rows(h[:16], ids[:16], cache)
    b = t.mtp_rows(h[16:], ids[16:], cache)
    assert (a.start, b.start) == (0, 16)
    assert _rel(torch.cat([a.out, b.out]), whole.out) <= 1e-5
    assert _rel(torch.cat([a.final, b.final]), whole.final) <= 1e-5


def test_a_bad_mtp_hnorm_raises_and_leaves_the_configuration(t):
    t.configure(mtp_hnorm="per_stream")
    with pytest.raises(ValueError, match="mtp_hnorm 'rows'"):
        t.configure(mtp_hnorm="rows")
    assert t.mtp_hnorm == "per_stream" and t.mtp.pre_fc_norm_hidden.group_size == H
    t.configure()
    assert t.mtp_hnorm == "flat" and t.mtp.pre_fc_norm_hidden.group_size is None


def test_qsa_mode_reaches_the_mtp_attention(t):
    assert t.mtp.layer.self_attn.config._attn_implementation == t.model.config._attn_implementation != "sdpa"
    t.configure(qsa="hf")
    assert t.mtp.layer.self_attn.config._attn_implementation == "sdpa"


# streams, fill and chain


def test_calls_streams_adds_the_last_layers_out_and_changes_nothing_else(t, make_ids):
    ids, ends = make_ids(24), [16, 24]
    seen = []
    hooks = len(t.model.model.layers[-1]._forward_hooks)
    handle = t.model.model.layers[-1].register_forward_hook(lambda m, a, out: seen.append(out[0].detach().clone()))
    try:
        plain = [(s, e, h.clone()) for s, e, h, _ in t.calls(ids, ends)]
        seen.clear()
        streamed = list(t.calls(ids, ends, streams=True))
    finally:
        handle.remove()
    assert len(streamed) == len(plain) == len(seen) == 2
    for (s, e, h), (s2, e2, h2, _cache, out), want in zip(plain, streamed, seen, strict=True):
        assert (s, e) == (s2, e2) and torch.equal(h, h2)
        assert out.shape == (e - s, HC * H) and torch.equal(out, want)
    assert len(t.model.model.layers[-1]._forward_hooks) == hooks  # the capture hook is gone again
    assert all(len(item) == 4 for item in t.calls(ids, ends))


def test_draft_is_the_lowest_id_among_the_maxima():
    logits = torch.tensor([[1.0, 3.0, 3.0, 0.0], [5.0, 5.0, 5.0, 5.0], [0.0, 0.0, 1.0, 1.0]])
    assert mtp.draft(logits).tolist() == [1, 0, 2]
    assert mtp.draft(logits[0]).item() == 1


def _layer_state(cache, index) -> dict[str, torch.Tensor]:
    layer = cache.layers[index]
    state = {"keys": layer.keys, "values": layer.values}
    state |= {f"compressed.{k}": v for k, v in layer.compressed_states.items()}
    state |= {f"tail.{k}": v for k, v in layer.compression_tails.items()}
    return {k: v.clone() for k, v in state.items()}


def _fill(t, ids):
    """The MTP fill by hand over the calls [0, 16), [16, 24): MTP row p = (layer-39 out at p, token p + 1), the last
    row taking the greedy id. Returns the cache and the last call's rows."""
    cache, n = t.mtp_cache(), len(ids)
    for s, e, hidden, _, streams in t.calls(ids, [16, n], streams=True):
        fed = list(ids[s + 1 : e + 1])
        if e == n:
            fed.append(mtp.draft(t.logits(hidden[-1:])).item())
        rows = t.mtp_rows(streams, torch.tensor(fed), cache)
    return cache, rows


def test_a_chain_leaves_the_cache_untouched_and_step_2_is_a_hand_fed_row(t, make_ids):
    ids = make_ids(24)  # 24 fill rows (the last takes the greedy id), so A = 23
    cache, rows = _fill(t, ids)
    a = rows.start + rows.out.size(0) - 1
    assert a == 23 and cache.get_seq_length(t.mtp.index) == 24
    last = rows.at(a)
    draft1 = mtp.draft(t.logits(last.final)).item()
    before = _layer_state(cache, t.mtp.index)
    chain = t.mtp_chain(cache, last, draft1, steps=2)
    after = _layer_state(cache, t.mtp.index)
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    assert cache.get_seq_length(t.mtp.index) == 24
    assert [r.start for r in chain] == [24, 25] and all(r.out.shape == (1, HC * H) for r in chain)

    hand = copy.deepcopy(cache)
    step2 = t.mtp_rows(last.out, torch.tensor([draft1]), hand)
    assert torch.equal(chain[0].out, step2.out) and torch.equal(chain[0].final, step2.final)
    draft2 = mtp.draft(t.logits(step2.final)).item()
    step3 = t.mtp_rows(step2.out, torch.tensor([draft2]), hand)
    assert torch.equal(chain[1].out, step3.out) and torch.equal(chain[1].ids, torch.tensor([draft2]))
    assert len(t.mtp_chain(cache, last, draft1, steps=1)) == 1


def test_a_chain_needs_the_cache_to_end_at_its_anchor(t, make_ids):
    cache, rows = _fill(t, make_ids(24))
    with pytest.raises(ValueError, match="holds 24 rows"):
        t.mtp_chain(cache, rows.at(20), 0)
    with pytest.raises(ValueError, match="one row"):
        t.mtp_chain(cache, rows, 0)
