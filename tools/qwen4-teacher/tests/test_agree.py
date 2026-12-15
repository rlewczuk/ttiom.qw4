# SPDX-License-Identifier: Apache-2.0
"""CPU tests for `ttiom_qwen4_teacher.agree` and the `mtp-agree` CLI on the tiny checkpoint."""

import json

import pytest
import torch

from ttiom_qwen4_teacher import agree, cli, mtp


class _StubTeacher:
    """Minimal Teacher stub returning pre-built Backbone and MTP logits keyed by (segment, variant, position)."""

    device = torch.device("cpu")

    def __init__(
        self, bb_logits: dict[tuple[int, ...], torch.Tensor], mtp_logits: dict[str, dict[tuple[int, ...], torch.Tensor]]
    ):
        self._bb = bb_logits
        self._mtp = mtp_logits
        self.hnorm: str | None = None
        self.configured: list[str] = []

    def configure(self, *, mtp_hnorm: str = "flat") -> None:
        self.hnorm = mtp_hnorm
        self.configured.append(mtp_hnorm)

    def mtp_cache(self) -> list[int]:
        return []

    def calls(self, ids, ends, *, streams: bool = False):
        assert streams is True
        key = tuple(ids)
        bb = self._bb[key]
        s = 0
        for e in ends:
            # Encode (segment key, position) in h via a 1-column position tensor; store key on self._cur_key.
            self._cur_key = key
            h = torch.arange(s, e, dtype=torch.long).unsqueeze(-1)
            yield s, e, bb[s:e], None, h
            s = e

    def mtp_rows(self, h: torch.Tensor, ids, cache: list[int]) -> mtp.MtpRows:
        key = self._cur_key
        pos = h.squeeze(-1).tolist()
        start = len(cache)
        # Verify MTP receives layer-39 out[p] at contiguous positions paired with true token ids[p + 1].
        assert pos == list(range(start, start + len(pos)))
        assert list(ids) == [key[p + 1] for p in pos]
        cache.extend(pos)
        assert self.hnorm is not None
        final = self._mtp[self.hnorm][key][pos]
        return mtp.MtpRows(start=start, h=h, ids=torch.as_tensor(ids), out=h, final=final)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden


def test_evaluate_synthetic_pairing_margins_ties_chunks_and_variants():
    # Segment "main" (N = 8, chunk = 3 -> chunks [0..3), [3..6), [6..8)):
    #   Backbone row 0 (argmax 3, margin 10.0) must be dropped; rows 1..7 pair with MTP rows 0..6.
    #   p=0 vs bb[1]: bb=[3,1,0,0] -> argmax 0, margin 2.0 (>1, conf);      flat=0 (T,T), ps=0 (T,T)
    #   p=1 vs bb[2]: bb=[0,2,1,0] -> argmax 1, margin 1.0 (==1, unconf);   flat=1 (T,F), ps=1 (T,F)
    #   p=2 vs bb[3]: bb=[0,0,2.01,1] -> argmax 2, margin 1.01 (>1, conf);  flat=tie(1,2)->1 (F,T), ps=2 (T,T)
    #   p=3 vs bb[4]: bb=[0,3,3,0] -> tie(1,2)->1, margin 0.0 (unconf);     flat=tie(1,2)->1 (T,F), ps=tie(1,2)->1 (T,F)
    #   p=4 vs bb[5]: bb=[4,0,0,0] -> argmax 0, margin 4.0 (>1, conf);      flat=2 (F,T), ps=2 (F,T)
    #   p=5 vs bb[6]: bb=[0,0,0,1.5] -> argmax 3, margin 1.5 (>1, conf);    flat=3 (T,T), ps=3 (T,T)
    #   p=6 vs bb[7]: bb=[0,0.5,0,0] -> argmax 1, margin 0.5 (unconf);      flat=0 (F,F), ps=1 (T,F)
    main_ids = [10, 11, 12, 13, 14, 15, 16, 17]
    unconf_ids = [20, 21, 22]
    single_ids = [30]

    bb_main = torch.tensor(
        [
            [0.0, 0.0, 0.0, 10.0],  # row 0: dropped
            [3.0, 1.0, 0.0, 0.0],  # p=0: argmax 0, margin 2.0 (conf)
            [0.0, 2.0, 1.0, 0.0],  # p=1: argmax 1, margin 1.0 (exact boundary -> unconf)
            [0.0, 0.0, 2.01, 1.0],  # p=2: argmax 2, margin 1.01 (conf, across chunk boundary)
            [0.0, 3.0, 3.0, 0.0],  # p=3: tie 1 vs 2 -> argmax 1, margin 0.0 (unconf)
            [4.0, 0.0, 0.0, 0.0],  # p=4: argmax 0, margin 4.0 (conf)
            [0.0, 0.0, 0.0, 1.5],  # p=5: argmax 3, margin 1.5 (conf, across chunk boundary)
            [0.0, 0.5, 0.0, 0.0],  # p=6: argmax 1, margin 0.5 (unconf)
        ],
        dtype=torch.float32,
    )
    mtp_main_flat = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0],  # p=0: 0 == 0 (agreed, confident)
            [0.0, 5.0, 0.0, 0.0],  # p=1: 1 == 1 (agreed, not confident)
            [0.0, 5.0, 5.0, 0.0],  # p=2: tie -> 1 != 2 (disagreed, confident)
            [0.0, 5.0, 5.0, 0.0],  # p=3: tie -> 1 == 1 (agreed, not confident)
            [0.0, 0.0, 5.0, 0.0],  # p=4: 2 != 0 (disagreed, confident)
            [0.0, 0.0, 0.0, 5.0],  # p=5: 3 == 3 (agreed, confident)
            [5.0, 0.0, 0.0, 0.0],  # p=6: 0 != 1 (disagreed, not confident)
        ],
        dtype=torch.float32,
    )
    mtp_main_ps = mtp_main_flat.clone()
    mtp_main_ps[2] = torch.tensor([0.0, 0.0, 5.0, 0.0])  # p=2: 2 == 2 (agreed, confident)
    mtp_main_ps[6] = torch.tensor([0.0, 5.0, 0.0, 0.0])  # p=6: 1 == 1 (agreed, not confident)

    bb_unconf = torch.tensor(
        [
            [0.0, 0.0, 0.0, 10.0],  # row 0: dropped
            [1.0, 0.0, 0.0, 0.0],  # p=0: argmax 0, margin 1.0 (unconf)
            [0.0, 0.5, 0.0, 0.0],  # p=1: argmax 1, margin 0.5 (unconf)
        ],
        dtype=torch.float32,
    )
    mtp_unconf_flat = torch.tensor([[5.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    mtp_unconf_ps = torch.tensor([[0.0, 5.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    stub = _StubTeacher(
        bb_logits={tuple(main_ids): bb_main, tuple(unconf_ids): bb_unconf},
        mtp_logits={
            "flat": {tuple(main_ids): mtp_main_flat, tuple(unconf_ids): mtp_unconf_flat},
            "per_stream": {tuple(main_ids): mtp_main_ps, tuple(unconf_ids): mtp_unconf_ps},
        },
    )
    segments = {"main": main_ids, "unconf": unconf_ids, "single": single_ids}
    res = agree.evaluate(stub, segments, variants=("flat", "per_stream"), chunk=3)

    assert res["chunk"] == 3
    assert res["confident_margin"] == 1.0
    assert stub.configured == ["flat", "per_stream", "flat"]  # reset to default in finally
    assert res["variants"] == {
        "flat": {
            "segments": {
                "main": {
                    "all": {"positions": 7, "agreed": 4, "rate": 4 / 7},
                    "confident": {"positions": 4, "agreed": 2, "rate": 2 / 4},
                },
                "unconf": {
                    "all": {"positions": 2, "agreed": 1, "rate": 1 / 2},
                    "confident": {"positions": 0, "agreed": 0, "rate": None},
                },
                "single": {
                    "all": {"positions": 0, "agreed": 0, "rate": None},
                    "confident": {"positions": 0, "agreed": 0, "rate": None},
                },
            },
            "all": {
                "all": {"positions": 9, "agreed": 5, "rate": 5 / 9},
                "confident": {"positions": 4, "agreed": 2, "rate": 2 / 4},
            },
        },
        "per_stream": {
            "segments": {
                "main": {
                    "all": {"positions": 7, "agreed": 6, "rate": 6 / 7},
                    "confident": {"positions": 4, "agreed": 3, "rate": 3 / 4},
                },
                "unconf": {
                    "all": {"positions": 2, "agreed": 0, "rate": 0.0},
                    "confident": {"positions": 0, "agreed": 0, "rate": None},
                },
                "single": {
                    "all": {"positions": 0, "agreed": 0, "rate": None},
                    "confident": {"positions": 0, "agreed": 0, "rate": None},
                },
            },
            "all": {
                "all": {"positions": 9, "agreed": 6, "rate": 6 / 9},
                "confident": {"positions": 4, "agreed": 3, "rate": 3 / 4},
            },
        },
    }


def test_evaluate_tiny_checkpoint_is_chunk_invariant(teacher, make_ids):
    segments = {
        "short": make_ids(12, seed=1),
        "chunked": make_ids(25, seed=2),
        "single": make_ids(1, seed=3),
    }
    chunked = agree.evaluate(teacher, segments, variants=("flat", "per_stream"), chunk=10)
    single_call = agree.evaluate(teacher, segments, variants=("flat", "per_stream"), chunk=100)
    assert chunked["variants"] == single_call["variants"]
    for variant in ("flat", "per_stream"):
        v = chunked["variants"][variant]
        assert v["segments"]["short"]["all"]["positions"] == 11
        assert v["segments"]["chunked"]["all"]["positions"] == 24
        assert v["segments"]["single"]["all"] == {"positions": 0, "agreed": 0, "rate": None}
        assert v["all"]["all"]["positions"] == 35


def _no_load(*a, **k):
    raise AssertionError("the model was loaded")


def test_cli_help_and_usage_errors_exit_2_before_load(tmp_path, monkeypatch, capsys):
    assert cli.main(["mtp-agree", "--help"]) == 0
    out = capsys.readouterr().out
    for opt in ("--ids", "--out", "--hnorm", "--checkpoint", "--source-commit"):
        assert opt in out

    monkeypatch.setattr(cli, "_load", _no_load)
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps({"segments": [{"name": "a", "ids": [1, 2, 3]}]}))
    for bad in (
        [],
        ["--ids", str(ids_file)],
        ["--out", str(tmp_path / "o")],
        ["--ids", str(ids_file), "--out", str(tmp_path / "o"), "--hnorm", "bogus"],
        ["--ids", str(ids_file), "--out", str(tmp_path / "o"), "--source-commit", "not-a-sha"],
    ):
        assert cli.main(["mtp-agree", *bad]) == 2, bad


@pytest.mark.parametrize(
    "hnorm_flag, expected_variants",
    [
        ([], ["flat", "per_stream"]),
        (["--hnorm", "both"], ["flat", "per_stream"]),
        (["--hnorm", "flat"], ["flat"]),
        (["--hnorm", "per_stream"], ["per_stream"]),
    ],
)
def test_cli_mtp_agree_writes_agree_json_atomically_with_provenance(
    teacher, make_ids, tmp_path, monkeypatch, hnorm_flag, expected_variants
):
    ids_file = tmp_path / "ids.json"
    segs = {"a": make_ids(10, seed=4), "b": make_ids(8, seed=5)}
    ids_file.write_text(json.dumps({"segments": [{"name": k, "ids": v} for k, v in segs.items()]}))
    out_dir = tmp_path / "out"
    loads = []
    monkeypatch.setattr(cli, "_load", lambda ck: loads.append(ck) or teacher)
    sha = "a" * 40
    from ttiom_qwen4_teacher import golden

    monkeypatch.setattr(golden, "source_commit", lambda s, require=False: s or "unknown")
    rc = cli.main(["mtp-agree", "--ids", str(ids_file), "--out", str(out_dir), "--source-commit", sha, *hnorm_flag])
    assert rc == 0
    assert len(loads) == 1
    assert sorted(p.name for p in out_dir.iterdir()) == ["agree.json"]
    data = json.loads((out_dir / "agree.json").read_text())
    assert data.keys() >= {
        "tool",
        "ids_sha256",
        "checkpoint",
        "precision",
        "qsa",
        "chunk",
        "confident_margin",
        "versions",
        "load",
        "argv",
        "wall_seconds",
        "peak_gpu_bytes",
        "peak_host_bytes",
        "variants",
    }
    assert data["tool"] == "ttiom-qwen4-teacher"
    assert data["precision"] == "fp32" and data["qsa"] == "sparse"
    assert data["versions"]["ttiom_commit"] == sha
    assert list(data["variants"]) == expected_variants
    for v in expected_variants:
        assert data["variants"][v]["all"]["all"]["positions"] == 9 + 7
