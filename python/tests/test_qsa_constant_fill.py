# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from ttiom.perf.qsa_constant_fill import compare_gathers, main


def campaign(root, a=10, b=10, stream=False, merged_prep=False, segment="U"):
    o_proj = ("DenseStream",) if stream else ("InterleavedToSharded", "Matmul", "ShardedToInterleaved")
    prep = ("QsaPrep",) if merged_prep else ("QsaPrep", "QsaIndexPrep")
    names = (
        "QsaProj",
        *prep,
        "QsaScan",
        "QsaTopk",
        "QsaAttentionGroups",
        "QsaOutGate",
        *o_proj,
    )
    runs = []
    for label in ("A1", "B1", "B2", "A2", "A3", "B3"):
        path = root / label
        path.mkdir(parents=True)
        runs.append(str(path))
        cfg = {
            "sessions": 1,
            "verify_rows": 0,
            "model": "qwen4",
            "router_fused": True,
            "profiler": True,
            "tracy": True,
            "engram": "real",
            "gdn_fuse": "proj,gates,norm",
            "gr_deferred_norm": False,
            "slot": 0,
            "mode": "step",
            "steps": 8,
            "warmup": 3,
            "position_fill": "prefill",
            "position": 8192,
            "fill": {"chunks": 4, "loads": 1, "process": "child"},
            "qsa_fused": True,
            "qsa_score_fp32": False,
            "context_length": 16384 if label.startswith("A") else 524288,
            "model_path": "model.gguf",
            "tt_metal_version": "1",
            "build_type": "RelWithDebInfo",
        }
        (path / "config.json").write_text(json.dumps(cfg))
        phases = [{"mode": "step", "position": p} for p in range(8195, 8203)]
        (path / "segments.json").write_text(json.dumps({"phases": phases}))
        us = a if label.startswith("A") else b
        with (path / "ops.csv").open("w") as f:
            print("mode,segment,idx,stage,op,device_us,gap_us", file=f)
            for layer in range(3, 40, 4):
                for i, name in enumerate(names):
                    print(f"step,{segment},{100 * layer + i},qsa,{name}DeviceOperation,{us - 1},1", file=f)
    return runs


def test_both_bounds_include_gaps_before_rounding(tmp_path):
    original = campaign(tmp_path / "orig", b=10.29999)
    assert main(original) == 0
    assert main(campaign(tmp_path / "new", a=11, b=10.30001) + ["--original", *original]) == 1
    assert main(campaign(tmp_path / "fast", a=9, b=10) + ["--original", *original]) == 1


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("config.json", "prefill", "jump"),
        ("config.json", "524288", "16384"),
        ("config.json", "model.gguf", "other.gguf"),
        ("segments.json", "8195", "8194"),
        ("ops.csv", "QsaScan", "Unknown"),
        ("ops.csv", ",9,1", ",,1"),
        ("ops.csv", ",9,1", ",nan,1"),
    ],
)
def test_rejects_unmatched_profiles(tmp_path, name, old, new):
    runs = campaign(tmp_path)
    file = tmp_path / "B1" / name
    file.write_text(file.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        main(runs)


def test_rejects_repeated_run(tmp_path):
    runs = campaign(tmp_path)
    runs[1] = runs[2]
    with pytest.raises(ValueError):
        main(runs)


def test_detects_permutation_even_when_membership_is_identical(tmp_path):
    def write(path, swap):
        with path.open("w") as f:
            for pos in range(8195, 8203):
                for layer in range(3, 40, 4):
                    ids = list(range(512))
                    if swap and pos == 8202 and layer == 39:
                        ids[0], ids[1] = ids[1], ids[0]
                    print(pos, layer, *divmod(pos + 1, 4), *ids, file=f)

    a, b = tmp_path / "a", tmp_path / "b"
    write(a, False)
    write(b, True)
    with pytest.raises(ValueError, match="8202.*39.*lane 0"):
        compare_gathers(a, b)
    write(b, False)
    assert compare_gathers(a, b) == 80


def test_rejects_mixed_handover(tmp_path):
    runs = campaign(tmp_path)
    file = tmp_path / "A1" / "config.json"
    file.write_text(json.dumps(json.loads(file.read_text()) | {"shared_state": "/tmp/prefix.bin"}))
    with pytest.raises(ValueError):
        main(runs)


def test_accepts_stream_mixer_o_proj_and_rejects_mixed_sequences(tmp_path):
    stream_runs = campaign(tmp_path / "stream", a=10, b=10.2, stream=True)
    assert main(stream_runs) == 0
    legacy_u_rest = campaign(tmp_path / "legacy_u_rest", a=10, b=10.2, stream=True, segment="U_rest")
    assert main(legacy_u_rest) == 0
    merged_runs = campaign(tmp_path / "merged", a=10, b=10.2, stream=True, merged_prep=True)
    assert main(merged_runs) == 0
    legacy_runs = campaign(tmp_path / "legacy", a=10, b=10.2, stream=False)
    mixed = [stream_runs[0], *legacy_runs[1:]]
    with pytest.raises(ValueError, match="mixed"):
        main(mixed)
    mixed_merged = [merged_runs[0], *stream_runs[1:]]
    with pytest.raises(ValueError, match="mixed"):
        main(mixed_merged)
