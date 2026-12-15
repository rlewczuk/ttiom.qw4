# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for portable qwen4exp GGUF builder (all quant modes, sharding, determinism, resume, CLI)."""

import gguf
import numpy as np
import pytest
import torch

from ttiom.convert import build, cli, journal, testing

QT = gguf.GGMLQuantizationType


@pytest.mark.parametrize("quant_mode", ["mxfp4", "q8_0", "bf16"])
def test_build_single_file_all_quant_modes(mini_checkpoint, tmp_path, quant_mode):
    out = tmp_path / f"qwen4-{quant_mode}.gguf"
    with testing.pinned(mini_checkpoint):
        shards = build.build(mini_checkpoint, out, quant_mode=quant_mode, jobs=1)

    assert shards == [out]
    assert out.is_file()
    assert not build.journal_path(out).exists()

    reader = gguf.GGUFReader(out)
    assert int(reader.get_field("GGUF.version").contents()) == 3
    assert reader.get_field("general.architecture").contents() == "qwen4exp"
    assert int(reader.get_field("general.alignment").contents()) == 4096
    assert reader.get_field("split.count") is None
    assert not any(k.startswith(("ttiom-", "ttiom.")) or "header_pad" in k for k in reader.fields)

    by_name = {t.name: t for t in reader.tensors}
    want_exp = QT.MXFP4 if quant_mode == "mxfp4" else QT.Q8_0 if quant_mode == "q8_0" else QT.BF16
    want_ple = QT.BF16 if quant_mode == "bf16" else QT.Q8_0
    assert by_name["blk.0.ffn_gate_exps.weight"].tensor_type == want_exp
    assert by_name["blk.0.ffn_up_exps.weight"].tensor_type == want_exp
    assert by_name["blk.0.ffn_down_exps.weight"].tensor_type == want_exp
    assert by_name["per_layer_token_embd.weight"].tensor_type == want_ple
    assert by_name["token_embd.weight"].tensor_type == QT.BF16
    assert by_name["output_hc_norm.weight"].tensor_type == QT.F32
    assert all(int(t.data_offset) % 4096 == 0 for t in reader.tensors)


def test_build_mxfp4_m2_bit_reproducible_across_jobs(mini_checkpoint, mini_expert_stats, tmp_path):
    out1 = tmp_path / "j1.gguf"
    out2 = tmp_path / "j2.gguf"
    with testing.pinned(mini_checkpoint):
        build.build(mini_checkpoint, out1, quant_mode="mxfp4", hessians_dir=mini_expert_stats, jobs=1)
        build.build(mini_checkpoint, out2, quant_mode="mxfp4", hessians_dir=mini_expert_stats, jobs=2)
    assert out1.read_bytes() == out2.read_bytes()


def test_build_sharded_resume_torn_journal_and_restart_are_byte_identical(mini_checkpoint, tmp_path):
    clean_out = tmp_path / "clean" / "qwen4.gguf"
    resumed_out = tmp_path / "resumed" / "qwen4.gguf"
    split_cap = 256 * 1024

    with testing.pinned(mini_checkpoint):
        clean_shards = build.build(mini_checkpoint, clean_out, quant_mode="mxfp4", split_max_size=split_cap, jobs=1)
        resumed_shards = build.build(mini_checkpoint, resumed_out, quant_mode="mxfp4", split_max_size=split_cap, jobs=1)

    assert len(clean_shards) > 1
    assert [s.name for s in clean_shards] == [s.name for s in resumed_shards]

    # Simulate an interrupted build with half the tensors done and a torn trailing journal line.
    from ttiom.convert import gguf as tg
    from ttiom.convert import plan

    with testing.pinned(mini_checkpoint):
        p = plan.make_plan(mini_checkpoint, resumed_out, quant_mode="mxfp4", split_max_size=split_cap)
    jpath = build.journal_path(resumed_out)
    lines = [journal.Header(s.path.name) for s in p.shards]
    # Keep first half of tensors in journal, zero out second half in the shard files.
    all_tensors = [(s, t) for s in p.shards for t in s.tensors]
    half = len(all_tensors) // 2
    for s, t in all_tensors[:half]:
        lines.append(journal.Tensor(s.path.name, t.index, t.spec.name, tg.cs_file(s.path, t.offset, t.spec.nbytes)))
    for s, t in all_tensors[half:]:
        with open(s.path, "r+b") as f:
            f.seek(t.offset)
            f.write(bytes(t.spec.nbytes))
    journal.rewrite(jpath, p.plan_hash, lines)
    # Append a torn line without trailing newline
    with open(jpath, "ab") as f:
        f.write(b"tensor truncated_line_without_newline")

    with testing.pinned(mini_checkpoint):
        after_resume = build.build(mini_checkpoint, resumed_out, quant_mode="mxfp4", split_max_size=split_cap, jobs=2)
    assert [s.read_bytes() for s in after_resume] == [s.read_bytes() for s in clean_shards]

    # --restart wipes stale shards and journal and produces byte-identical output
    with testing.pinned(mini_checkpoint):
        after_restart = build.build(
            mini_checkpoint, resumed_out, quant_mode="mxfp4", split_max_size=split_cap, jobs=1, restart=True
        )
    assert [s.read_bytes() for s in after_restart] == [s.read_bytes() for s in clean_shards]


def test_build_bf16_lossless_round_trip(mini_checkpoint, tmp_path):
    out = tmp_path / "bf16.gguf"
    with testing.pinned(mini_checkpoint):
        build.build(mini_checkpoint, out, quant_mode="bf16", jobs=1)

    reader = gguf.GGUFReader(out)
    t_emb = next(t for t in reader.tensors if t.name == "token_embd.weight")
    got = np.frombuffer(t_emb.data.tobytes(), dtype="<u2")
    from safetensors.torch import load_file

    src = load_file(mini_checkpoint / "model-00001-of-00002.safetensors")[f"{testing.PREFIX}embed_tokens.weight"]
    ref = src.view(torch.uint16).numpy().reshape(-1).copy()
    ref[ref == 0x8000] = 0
    np.testing.assert_array_equal(got, ref)


def test_cli_build_default_subcommand_and_no_coded_pack_bfp8(mini_checkpoint, tmp_path):
    out = tmp_path / "cli.gguf"
    with testing.pinned(mini_checkpoint):
        rc = cli.main(
            ["--checkpoint-dir", str(mini_checkpoint), "--output", str(out), "--quant", "bf16", "--jobs", "1"]
        )
    assert rc == 0
    assert out.is_file()
    # Retired subcommand fails with usage error (2)
    assert cli.main(["coded-pack-bfp8"]) != 0
