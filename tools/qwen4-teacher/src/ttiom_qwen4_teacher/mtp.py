# SPDX-License-Identifier: Apache-2.0
"""The MTP layer of the checkpoint (`mtp.*`), in HF's own module classes: HF transformers has no MTP forward and
`from_pretrained` drops the keys. `Mtp` keeps the checkpoint's submodule names, so a parameter `<name>` of it is the
key `mtp.<name>`; `load_model` attaches it to the CausalLM as `model.mtp`, where the Teacher's loops (precision parts,
quant classes, placement) find it with no MTP branch (docs/REFDATA.md § Qwen Teacher).
"""

import copy
import dataclasses
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher.load import LoadError, checkpoint_tensor

# checkpoint keys the MTP does not use: {key: reason}. Empty on the real checkpoint: all 31 of its keys are
# parameters of HF's classes, and its mixer has no block_inject_weight (vLLM drops that one).
IGNORE: dict[str, str] = {}
HNORM = ("flat", "per_stream")


@dataclasses.dataclass
class MtpRows:
    """T consecutive MTP rows. `h` is the hidden input [T, 4·hidden] (the Backbone's last layer's out, or the MTP's own
    previous `out` on chains), `ids` the fed tokens [T], `out` the layer's output streams [T, 4·hidden] (pre-mixer),
    `final` the mixer's output [T, hidden]: `Teacher.logits(final)` are the Draft logits. `start` is the RoPE position
    of the first row."""

    start: int
    h: torch.Tensor
    ids: torch.Tensor
    out: torch.Tensor
    final: torch.Tensor

    def at(self, p: int) -> "MtpRows":
        """The 1-row slice at position `p`."""
        i = p - self.start
        return MtpRows(p, self.h[i : i + 1], self.ids[i : i + 1], self.out[i : i + 1], self.final[i : i + 1])


class Mtp(nn.Module):
    """fc_hidden / fc_embedding fuse the normed hidden streams and the normed token embedding into the layer's input
    streams; `layers[0]` is one decoder layer of the Backbone's class at layer index L = num_hidden_layers (HF's cache
    layer and compression mask key on that index); the mixer makes the stream the lm_head reads."""

    def __init__(self, text_config):
        super().__init__()
        if text_config.num_mtp_layers not in (None, 1):
            raise ValueError(f"num_mtp_layers {text_config.num_mtp_layers}: the Teacher's MTP has one layer")
        self.index = text_config.num_hidden_layers  # L
        self.config = copy.deepcopy(text_config)
        self.config.num_hidden_layers = self.index + 1
        self.config.layer_types = [*text_config.layer_types, "indexed_attention"]
        h, c = text_config.hidden_size, text_config.rms_norm_eps
        self.pre_fc_norm_hidden = M.Qwen4MoeTextRMSNorm(h * text_config.hc_count, eps=c)
        self.pre_fc_norm_embedding = M.Qwen4MoeTextRMSNorm(h, eps=c)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.layers = nn.ModuleList([M.Qwen4MoeTextDecoderLayer(self.config, self.index)])
        self.hyper_connection_mixer = M.Qwen4MoeTextGatedResidual(self.config, use_combine=False)

    @property
    def layer(self) -> M.Qwen4MoeTextDecoderLayer:
        return self.layers[0]


def checkpoint_shapes(checkpoint: Path) -> dict[str, tuple[int, ...]]:
    """{key: shape} of the checkpoint's `mtp.*` keys, from its safetensors index (else its one file): headers only."""
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(checkpoint / "model.safetensors", "pt") as f:
            files = dict.fromkeys(f.keys(), "model.safetensors")
    out = {}
    for key, file in sorted(files.items()):
        if key.startswith("mtp."):
            with safe_open(checkpoint / file, "pt") as f:
                out[key] = tuple(f.get_slice(key).get_shape())
    return out


def load(model: nn.Module, checkpoint: Path) -> Mtp:
    """The MTP of the CausalLM `model`, in bf16 on the CPU, filled from the checkpoint's `mtp.*` keys (HF's
    from_pretrained drops them). A LoadError names every missing key, every key neither used nor on IGNORE, and every
    wrongly shaped one; a checkpoint with no `mtp.*` key at all is one too."""
    have = checkpoint_shapes(checkpoint)
    if not have:
        raise LoadError(f"{checkpoint}: no mtp.* keys: the Teacher needs the MTP layer")
    with torch.device("meta"):
        module = Mtp(model.config.get_text_config())
    need = {f"mtp.{n}": tuple(p.shape) for n, p in module.named_parameters()}
    missing = sorted(need.keys() - have.keys())
    unused = sorted(have.keys() - need.keys() - IGNORE.keys())
    shapes = [f"{k}: shape {have[k]}, need {need[k]}" for k in sorted(need.keys() & have.keys()) if have[k] != need[k]]
    if missing or unused or shapes:
        raise LoadError(f"mtp.* keys: missing {missing}, unused {unused}, wrong shape {shapes}")
    module = module.to(torch.bfloat16).to_empty(device="cpu")
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(checkpoint_tensor(checkpoint, f"mtp.{name}"))
    return module


def draft(logits: torch.Tensor) -> torch.Tensor:
    """The Draft of each logits row [..., V]: its argmax, the lowest id among equal maxima."""
    ids = torch.arange(logits.size(-1), device=logits.device)
    return torch.where(logits == logits.amax(-1, keepdim=True), ids, logits.size(-1)).amin(-1)
