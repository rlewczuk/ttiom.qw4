# SPDX-License-Identifier: Apache-2.0
"""A set's capture: its calls (`run_calls`), the recorder that keeps each call's selected rows, and `capture_set`,
which hands every complete file to a ttiom.refdata.SetWriter and returns the manifest (docs/REFDATA.md § Qwen golden
data).

The recorder learns each call from a pre-hook on the text model (its input ids, so `ids` holds what the model was
fed); the hooks of `sites.attach` fill its buffers; after the call, `capture_set` adds the points no hook gives: `kv`
from the cache, `logits` and `argmax` from the head, run on ≤ HEAD_ROWS slices from each call's start (as
`Teacher.segment_rows`), so a row's logits do not depend on which rows the plan keeps. After each call that ends at a
position of `state_at`, it writes the state files (`state_tensors`), read from the cache the call leaves.
"""

import copy
import sys
from collections.abc import Iterator, Sequence

import torch

from ttiom_qwen4_teacher.golden import sites
from ttiom_qwen4_teacher.golden.plans import File, Resolved, StateFile
from ttiom_qwen4_teacher.teacher import HEAD_ROWS, TOOL, usage, versions

from ttiom.ref import dump  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.ref.golden import phase_key  # isort: skip


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """The lowest id among each row's maxima (I64), whatever torch.argmax's tie order."""
    ids = torch.arange(logits.size(-1), device=logits.device)
    hit = logits == logits.max(dim=-1, keepdim=True).values
    return torch.where(hit, ids, logits.size(-1)).min(dim=-1).values


def _last_id(teacher, start: int, hidden: torch.Tensor) -> int:
    """The greedy id after a call: the argmax of its last row, from the head slice that holds it."""
    lo = (hidden.size(0) - 1) // HEAD_ROWS * HEAD_ROWS
    return int(argmax(teacher.logits(hidden[lo:]).float())[-1])


def run_calls(
    teacher, resolved: Resolved, decode: Sequence[int] | None = None, cache=None, *, streams: bool = False
) -> Iterator[tuple]:
    """The set's calls, (phase, step, start, end, hidden, cache[, streams]) each: the prefill calls, then n_decode
    1-position calls, each fed the greedy id (decode None) or decode[k]. A given `cache` (one restored at a state R,
    a call end or a decode position) is continued: the calls ending at or before R are skipped."""
    n = resolved.n
    at = 0 if cache is None else int(cache.get_seq_length())
    if at and at not in resolved.state_at[:-1] and not n <= at < n + resolved.plan.n_decode:
        raise ValueError(f"a cache at {at}: need a call end of {resolved.plan.ends} or a decode position")
    hidden = start = None
    ends = [e - at for e in resolved.plan.ends if e > at]
    if ends:
        for item in teacher.calls(resolved.ids[at:], ends, cache=cache, streams=streams):
            start, end, hidden, cache = item[:4]
            yield ("prefill", None, *item)
    for k in range(max(0, at - n), resolved.plan.n_decode):
        if decode is None and hidden is None:
            raise ValueError("decode ids are needed to continue a cache past the prefill")
        fed = _last_id(teacher, start, hidden) if decode is None else int(decode[k])
        (item,) = teacher.calls([fed], [1], cache=cache, streams=streams)
        start, end, hidden, cache = item[:4]
        yield ("decode", k, *item)


class Recorder:
    """Hooks every (layer, point) some file of `resolved` holds and keeps, per call, the rows the file holds
    (B dropped, one row per position, on the host as copies). `take()` hands out the buffered tensors of a file."""

    def __init__(self, teacher, resolved: Resolved, start: int = 0):
        self.resolved, self.config = resolved, resolved.config
        self.first = start  # the first call's start (a restored cache's R)
        self.active = not resolved.is_mtp
        self.call: tuple[str, int | None, int, int] | None = None
        self.fed: torch.Tensor | None = None
        self.buffers: dict[int | str, dict[str, list[torch.Tensor]]] = {}
        self.chain_buffers: dict[tuple[int, int | str], dict[str, list[torch.Tensor]]] = {}
        self.handles = (
            [] if resolved.is_mtp else [teacher.model.model.register_forward_pre_hook(self._start, with_kwargs=True)]
        )
        try:
            wanted = {(f.layer, p) for f in resolved.files() for p in f.select}
            for key, name in sorted(wanted, key=str):
                if sites.POINTS[name].site[0] in ("out", "in", "fn"):
                    layer = None if key == "top" else key
                    self.handles.append(sites.attach(teacher, layer, name, self._hook(key, name), mtp=resolved.is_mtp))
        except BaseException:
            self.remove()
            raise

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def begin(self, phase: str, step: int | None, start: int, end: int, fed: torch.Tensor):
        self.call = (phase, step, start, end)
        self.fed = fed.detach().to("cpu", copy=True)
        self.active = True

    def end(self):
        self.active = False

    def _start(self, module, args, kwargs):
        ids = kwargs["input_ids"]
        start = self.call[3] if self.call else self.first
        end = start + ids.size(1)
        n = self.resolved.n
        self.call = ("prefill", None, start, end) if end <= n else ("decode", start - n, start, end)
        self.fed = ids[0].to("cpu", copy=True)

    def selected(self, key: int | str) -> dict[str, int]:
        phase, step, _, _ = self.call
        sel = self.resolved.select(phase, key)
        if phase == "prefill":
            return sel
        if phase == "chain":
            return {p: f + step - 1 for p, f in sel.items()}
        return {p: f + step for p, f in sel.items()}

    def _target(self, key: int | str) -> dict[str, list[torch.Tensor]]:
        phase, step, _, _ = self.call
        if phase == "chain":
            return self.chain_buffers.setdefault((step, key), {})
        return self.buffers.setdefault(key, {})

    def put(self, key: int | str, name: str, value: torch.Tensor):
        """value [≥ end - start rows' worth] reshaped to [end - start, *shape]; the rows from first_pos kept. A
        point whose row width grows with the position (`indexer.scores`) is right-padded with 0 to its file's."""
        if not self.active:
            return
        first = self.selected(key).get(name)
        phase, step, start, end = self.call
        if first is None or first >= end:
            return
        point = sites.POINTS[name]
        file_end = (
            self.resolved.n if phase == "prefill" else (self.resolved.anchors[-1] + step if phase == "chain" else end)
        )
        shape = point.dims(self.config, file_end)
        v = value.detach()
        if point.by_end:
            v = v.reshape(end - start, -1)
            v = torch.nn.functional.pad(v, (0, shape[-1] - v.size(-1)))
        v = v.reshape(end - start, *shape)[max(0, first - start) :]
        v = v.to("cpu", copy=True)
        if v.dtype != point.dtype:
            raise AssertionError(f"{name} at {key}: {v.dtype}, the point is {point.dtype}")
        self._target(key).setdefault(name, []).append(v)

    def _hook(self, key, name):
        def fn(value):
            self.put(key, name, value)

        return fn

    def take(self, f: File) -> dict[str, torch.Tensor]:
        """The file's tensors, each checked to hold rows first_pos .. end; its buffers are freed."""
        held = self.chain_buffers.pop((f.step, f.layer), {}) if f.phase == "chain" else self.buffers.pop(f.layer, {})
        out = {}
        for name, first in f.select.items():
            parts = held.pop(name, None)
            if not parts:
                raise AssertionError(f"{f.relpath}: no {name}")
            out[name] = torch.cat(parts)
            if out[name].size(0) != f.end - first:
                raise AssertionError(f"{f.relpath}: {name} has {out[name].size(0)} rows, need {f.end - first}")
        if held:
            raise AssertionError(f"{f.relpath}: unselected {sorted(held)}")
        return out


def _after_call(
    teacher,
    rec: Recorder,
    hidden: torch.Tensor,
    cache,
    *,
    with_margins: bool = False,
) -> dict[int, int] | dict[int, tuple[int, float]]:
    """The points no hook gives, for the call just run: kv from the cache, ids, logits and argmax. Returns
    {position: argmax} (or {position: (argmax, margin)} when `with_margins`) of the rows the head ran on."""
    _, _, start, end = rec.call
    layers = [rec.resolved.mtp_layer] if rec.resolved.is_mtp else range(len(rec.resolved.kinds))
    for layer in layers:
        sel = rec.selected(layer)
        for name, attr in (("qsa.k", "keys"), ("qsa.v", "values")):
            if name in sel:
                rows = getattr(cache.layers[layer], attr)[0, :, start:end]  # [kv_heads, T, d]
                rec.put(layer, name, rows.permute(1, 0, 2))
    top = rec.selected("top")
    if "ids" in top:
        rec.put("top", "ids", rec.fed)
    first = top.get("logits", end)
    found: dict[int, int] | dict[int, tuple[int, float]] = {}
    for lo in range(start, end, HEAD_ROWS):
        hi = min(end, lo + HEAD_ROWS)
        if hi <= first:
            continue
        logits = teacher.logits(hidden[lo - start : hi - start]).float()
        picks = argmax(logits)
        keep = max(0, first - lo)
        if with_margins:
            two = logits.double().topk(2, dim=-1).values
            margins = (two[:, 0] - two[:, 1]).tolist()
            for i in range(keep, hi - lo):
                found[lo + i] = (int(picks[i]), float(margins[i]))
        else:
            found |= {lo + i: int(picks[i]) for i in range(keep, hi - lo)}
        _put_rows(rec, "logits", logits[keep:])
        _put_rows(rec, "argmax", picks[keep:])
        del logits
    return found


def _put_rows(rec: Recorder, name: str, value: torch.Tensor):
    """A head slice's kept rows, appended to the top buffer."""
    if name not in rec.selected("top"):
        return
    v = value.detach().to("cpu", copy=True)
    point = sites.POINTS[name]
    if v.dtype != point.dtype:
        raise AssertionError(f"{name}: {v.dtype}, the point is {point.dtype}")
    rec._target("top").setdefault(name, []).append(v)


def state_tensors(cache, resolved: Resolved, R: int) -> list[tuple[StateFile, dict[str, torch.Tensor]]]:
    """The state files at R, read from `cache` (the cache after the call ending at R): B dropped, host copies."""
    ratio = resolved.config["indexer_compress_ratio"]
    out = []
    for f in resolved.state_files():
        if f.R != R:
            continue
        tensors = {}
        for name in f.points:
            sp = sites.STATE[name]
            shape = sp.shape(resolved.config, R)
            v = sp.read(cache, f.layer, R, ratio)[0]
            if tuple(v.shape) != shape or v.dtype != sp.dtype:
                raise AssertionError(f"{f.relpath}: {name} {tuple(v.shape)} {v.dtype}, need {shape} {sp.dtype}")
            tensors[name] = v.to("cpu", copy=True).contiguous()
        out.append((f, tensors))
    return out


class _SymbolicR:
    """R in a `cache_layout` shape: `R // k` reads "R // k"."""

    def __floordiv__(self, k: int) -> str:
        return f"R // {k}"


DTYPES = {torch.float32: "F32", torch.int32: "I32", torch.int64: "I64"}


def cache_layout(resolved: Resolved) -> dict:
    """The manifest's `cache_layout`: per state point its layers, HF's getter and setter calls, shape and dtype;
    `kv`, the K/V rows restored from the set's `qsa.k` / `qsa.v`; and `from_R`, the counters `restore` sets from R."""
    cfg = resolved.config
    out: dict = {}
    layers_all = [resolved.mtp_layer] if resolved.is_mtp else list(range(len(resolved.kinds)))
    for name, sp in sites.STATE.items():
        layers = [i for i in layers_all if name in resolved.state_points(i)]
        if layers or not resolved.is_mtp:
            shape = list(sp.shape(cfg, _SymbolicR()))
            out[name] = {"layers": layers, "get": sp.get, "set": sp.set, "shape": shape, "dtype": DTYPES[sp.dtype]}
    qsa_layers = [resolved.mtp_layer] if resolved.is_mtp else [i for i, k in enumerate(resolved.kinds) if k == "qsa"]
    out["kv"] = {
        "layers": qsa_layers,
        "from": "the rows [0, R) of the points qsa.k and qsa.v (prefill and decode files, by first_pos)",
        "get": "layers[l].keys, layers[l].values",
        "set": "update(k, v, l), k and v [1, kv_heads, R, head_dim]",
        "shape": [cfg["num_key_value_heads"], "R", cfg["head_dim"]],
        "dtype": "F32",
    }
    if not resolved.is_mtp:
        out["from_R"] = {
            "cumulative_length_linear": "every GDN layer's counter = R (update_conv_state adds w; get_seq_length() "
            "reads layer 0's, and HF's positions and masks come from it); set after the setters",
        }
    return out


def _metadata(resolved: Resolved, f: File, commit: str) -> dict[str, str]:
    first = min(f.select.values())
    meta = {
        "fixture": f"model/{resolved.plan.name}",
        "prompt": resolved.plan.name,
        "phase": f.phase,
        "step": "" if f.step is None else str(f.step),
        "start_pos": str(f.start_pos),
        "first_pos": str(first),
        "layer": str(f.layer),
        "precision": "fp32",
        "commit": commit,
    }
    return meta | {f"first_pos.{p}": str(x) for p, x in f.select.items() if x > first}


def _state_metadata(resolved: Resolved, f: StateFile, commit: str) -> dict[str, str]:
    return {
        "fixture": f"model/{resolved.plan.name}",
        "prompt": resolved.plan.name,
        "phase": "state",
        "step": "",
        "layer": str(f.layer),
        "position": str(f.R),
        "precision": "fp32",
        "commit": commit,
    }


def _stem(key) -> str:
    return "top" if key == "top" else f"L{key:02d}"


def _build_manifest(
    teacher,
    resolved: Resolved,
    files: list[File],
    *,
    written: int,
    ceiling: str,
    commit: str,
    used,
    cuda: bool,
    base_manifest_sha256: str | None = None,
) -> dict:
    plan = resolved.plan
    select: dict[str, dict] = {}
    for f in files:
        if f.step in (None, 0):
            select.setdefault(f.phase, {})[_stem(f.layer)] = f.select
        elif f.phase == "chain":
            select.setdefault(phase_key(f.phase, f.step), {})[_stem(f.layer)] = f.select
    manifest: dict = {"set": f"model/{plan.name}"}
    if resolved.is_mtp:
        manifest |= {
            "base": plan.base,
            "base_manifest_sha256": base_manifest_sha256,
            "hnorm": plan.hnorm,
            "anchors": resolved.anchors,
        }
    manifest |= {
        "prompt": {"name": plan.name, "n_tokens": resolved.n, "n_decode": plan.n_decode, "sources": resolved.sources},
        "calls": [list(c) for c in resolved.calls],
        "plan": [r.plain() for r in plan.rules],
        "select": select,
        "points": sorted({p for f in files for p in f.select}, key=list(sites.POINTS).index),
        "logits_rows": list(resolved.logits_rows),
        "state_at": resolved.state_at,
        "absent": sites.ABSENT,
        "derived": sites.DERIVED,
        "cache_layout": cache_layout(resolved),
        "budget": plan.budget,
        "estimate_bytes": resolved.estimate_bytes(),
        "bytes": written,
        "ceiling": ceiling,
        "tool": TOOL,
        "checkpoint": teacher.checkpoint_info(),
        "precision": str(teacher.precision),
        "qsa": teacher.qsa,
        "versions": versions(commit=commit),
        "load": teacher.load_info,
        "argv": sys.argv,
        "wall_seconds": round(used.wall_s, 1),
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(teacher.device) if cuda else 0,
        "peak_host_bytes": used.peak_host_bytes,
    }
    return manifest


def _capture_mtp(
    teacher,
    resolved: Resolved,
    writer,
    *,
    ceiling: str,
    held=None,
    commit: str,
    base_manifest_sha256: str | None = None,
    base_decode: Sequence[int] | None = None,
) -> dict:
    teacher.configure(mtp_hnorm=resolved.plan.hnorm)
    files = resolved.files()
    n = resolved.n
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    rec = Recorder(teacher, resolved)
    state_at = set(resolved.state_at)
    anchors_set = set(resolved.anchors)
    drafts_by_anchor: dict[int, list[int]] = {}
    margins_by_anchor: dict[int, list[float]] = {}
    backbone_decode: list[int] = []
    written = 0
    m_cache = teacher.mtp_cache()
    try:
        if held is not None:
            held.attach(teacher)
        with usage() as used:
            for phase, step, start, end, hidden, _, h_streams in run_calls(teacher, resolved, streams=True):
                if phase == "prefill" and end < n:
                    mtp_ids = torch.tensor(resolved.ids[start + 1 : end + 1], dtype=torch.long)
                elif phase == "prefill":
                    d0 = _last_id(teacher, start, hidden)
                    backbone_decode.append(d0)
                    mtp_ids = torch.tensor([*resolved.ids[start + 1 : n], d0], dtype=torch.long)
                else:
                    dk1 = _last_id(teacher, start, hidden)
                    backbone_decode.append(dk1)
                    mtp_ids = torch.tensor([dk1], dtype=torch.long)

                call_anchors = sorted(a for a in anchors_set if start <= a < end)
                pre_cache = (
                    copy.deepcopy(m_cache)
                    if resolved.plan.chain_steps and any(a < end - 1 for a in call_anchors)
                    else None
                )

                rec.begin(phase, step, start, end, mtp_ids)
                if held is not None:
                    held.begin("fill")
                fill_rows = teacher.mtp_rows(h_streams, mtp_ids, m_cache)
                found = _after_call(teacher, rec, fill_rows.final, m_cache, with_margins=True)
                rec.end()
                if held is not None:
                    held.end()

                if end in state_at:
                    for f, tensors in state_tensors(m_cache, resolved, end):
                        writer.add(f.relpath, tensors, _state_metadata(resolved, f, commit))
                        written += sum(t.numel() * t.element_size() for t in tensors.values())
                if end >= n:
                    for f in files:
                        if (f.phase, f.step) == (phase, step):
                            tensors = rec.take(f)
                            writer.add(f.relpath, tensors, _metadata(resolved, f, commit))
                            written += sum(t.numel() * t.element_size() for t in tensors.values())

                if resolved.plan.chain_steps:
                    for a in call_anchors:
                        d1, m1 = found[a]
                        d_list, m_list = [d1], [m1]
                        if a == end - 1:
                            a_cache = copy.deepcopy(m_cache)
                        else:
                            a_cache = copy.deepcopy(pre_cache)
                            teacher.mtp_rows(h_streams[: a - start + 1], mtp_ids[: a - start + 1], a_cache)
                        prev_out, prev_draft = fill_rows.at(a).out, d1
                        for c_step in resolved.plan.chain_steps:
                            c_pos = a + c_step - 1
                            c_ids = torch.tensor([prev_draft], dtype=torch.long)
                            rec.begin("chain", c_step, c_pos, c_pos + 1, c_ids)
                            if held is not None:
                                held.begin(f"chain/{c_step}")
                            c_rows = teacher.mtp_rows(prev_out, c_ids, a_cache)
                            c_found = _after_call(teacher, rec, c_rows.final, a_cache, with_margins=True)
                            rec.end()
                            if held is not None:
                                held.end()
                            di, mi = c_found[c_pos]
                            d_list.append(di)
                            m_list.append(mi)
                            prev_out, prev_draft = c_rows.out, di
                        drafts_by_anchor[a] = d_list
                        margins_by_anchor[a] = m_list
                del hidden, h_streams
            if cuda:
                torch.cuda.synchronize(teacher.device)
    finally:
        rec.remove()
        if held is not None:
            held.remove()

    if base_decode is not None and backbone_decode != list(base_decode):
        raise ValueError(
            f"model/{resolved.plan.name}: greedy decode ids {backbone_decode} differ from base "
            f"model/{resolved.plan.base} {list(base_decode)}"
        )
    for f in files:
        if f.phase == "chain":
            tensors = rec.take(f)
            writer.add(f.relpath, tensors, _metadata(resolved, f, commit))
            written += sum(t.numel() * t.element_size() for t in tensors.values())
    if resolved.plan.chain_steps and resolved.anchors:
        writer.add_json(
            "drafts.json",
            {
                "anchors": resolved.anchors,
                "drafts": [drafts_by_anchor[a] for a in resolved.anchors],
                "margins": [margins_by_anchor[a] for a in resolved.anchors],
            },
        )
    writer.add_json("ids.json", {"prompt": resolved.ids, "decode": backbone_decode})
    return _build_manifest(
        teacher,
        resolved,
        files,
        written=written,
        ceiling=ceiling,
        commit=commit,
        used=used,
        cuda=cuda,
        base_manifest_sha256=base_manifest_sha256,
    )


def capture_set(
    teacher,
    resolved: Resolved,
    writer,
    *,
    ceiling: str,
    held=None,
    commit: str | None = None,
    base_manifest_sha256: str | None = None,
    base_decode: Sequence[int] | None = None,
) -> dict:
    """Captures `resolved` with the fp32 Teacher into `writer` (a ttiom.refdata.SetWriter): each file when its
    phase or step is complete, then ids.json. Returns the manifest (the caller finishes the writer with it). `held`
    (a `ceiling.Held`) is attached for the capture and keeps its values after it."""
    if commit is None:
        commit = dump.commit()
    if resolved.is_mtp:
        return _capture_mtp(
            teacher,
            resolved,
            writer,
            ceiling=ceiling,
            held=held,
            commit=commit,
            base_manifest_sha256=base_manifest_sha256,
            base_decode=base_decode,
        )
    teacher.configure()
    files = resolved.files()
    n = resolved.n
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    rec = Recorder(teacher, resolved)
    state_at = set(resolved.state_at)
    argmaxes: dict[int, int] = {}
    written = 0
    try:
        if held is not None:
            held.attach(teacher)
        with usage() as used:
            for phase, step, start, end, hidden, cache in run_calls(teacher, resolved):
                if rec.call != (phase, step, start, end):
                    raise AssertionError(f"call {(phase, step, start, end)}, the recorder saw {rec.call}")
                if phase == "decode" and int(rec.fed[0]) != argmaxes[start - 1]:
                    raise AssertionError(f"decode step {step} was fed {int(rec.fed[0])}, argmax {argmaxes[start - 1]}")
                argmaxes |= _after_call(teacher, rec, hidden, cache)
                if end in state_at:
                    for f, tensors in state_tensors(cache, resolved, end):
                        writer.add(f.relpath, tensors, _state_metadata(resolved, f, commit))
                        written += sum(t.numel() * t.element_size() for t in tensors.values())
                if end < n:
                    continue
                for f in files:
                    if (f.phase, f.step) == (phase, step):
                        tensors = rec.take(f)
                        writer.add(f.relpath, tensors, _metadata(resolved, f, commit))
                        written += sum(t.numel() * t.element_size() for t in tensors.values())
                del hidden
            if cuda:
                torch.cuda.synchronize(teacher.device)
    finally:
        rec.remove()
        if held is not None:
            held.remove()
    decode = [argmaxes[p] for p in range(n - 1, n + resolved.plan.n_decode)]
    writer.add_json("ids.json", {"prompt": resolved.ids, "decode": decode})
    return _build_manifest(
        teacher,
        resolved,
        files,
        written=written,
        ceiling=ceiling,
        commit=commit,
        used=used,
        cuda=cuda,
    )
