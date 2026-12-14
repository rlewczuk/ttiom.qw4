# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's ModelData: its served name, evaluation paths, and chat encoder (rendering with the vendored
encoder as protocol parts and parsing a reply with the vendored tool-call detector). Imports neither ttiom.client
nor ttiom.eval at module load so both can import it."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ttiom.client import Token

__all__ = ["MODEL_DATA", "MODELS", "ROOT", "ChatEncoder", "ModelData", "by_id", "model_data"]

MODELS = ("qwen4",)
# The checkout (the editable install keeps the package inside it): ModelData's checkout paths start here.
ROOT = Path(__file__).resolve().parents[3]

THINK_END = "</think>"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
ENDS = ("<|im_end|>", "<|endoftext|>")


class ChatEncoder(Protocol):
    """A Model's chat format on the client side: renders a conversation as a prompt and parses a reply."""

    ends: tuple[str, ...]  # the end-token texts, the primary first

    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict:
        """The keyword arguments of Engine.generate for `messages` with the generation prompt: {"text": str} or
        {"parts": [str | {"special": str}]}. `effort` in the Model's own names. ValueError: the Model refuses."""
        ...

    def parse(self, tokens: "Sequence[Token]", *, thinking: bool) -> dict | None:
        """The reply's tokens (its end included) as {"role": "assistant", "content", "reasoning_content",
        "tool_calls"} (tool_calls in the OpenAI form); None when they do not parse."""
        ...


@dataclass(frozen=True)
class ModelData:
    id: str  # MODELS' id
    served_name: str  # ready.model
    encoder: Callable[[], ChatEncoder]  # builds a new encoder; no tokenizer, no checkpoint
    ids: Path  # the Teacher set's ids file, in the checkout
    teacher_rows: Mapping[str, Path]  # Teacher set name -> its rows dir, relative to $TTIOM_DATA_DIR
    speed_prompts: Path  # the speed prompts' dir, in the checkout
    think_end: str  # the special token that ends reasoning
    call_markers: tuple[str, ...]  # special tokens that mark a tool call
    bos: int | None  # a speed prompt's lead id; None: none
    eos: int  # the end id of quality rows (rows.write_rows' eos)
    # The ids an assistant turn's prompt ends with (drift's turn boundaries); None: not verified for the Model
    generation_prompt: tuple[int, ...] | None


class _Encoder:
    ends = ENDS

    def __init__(self):
        from ttiom.client.detector import detector
        from ttiom.client.encoder import SPECIALS, encoding, segment_parts

        self._specials = SPECIALS
        self._segment_parts = segment_parts
        self._encoder = encoding().Qwen4ChatEncoder(None)  # encode never calls the tokenizer
        self._detector = detector()

    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict:
        segments = self._encoder.encode(
            messages,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort=effort,
            preserve_thinking=True,
        )
        return {"parts": self._segment_parts(segments)}

    def parse(self, tokens: Sequence, *, thinking: bool) -> dict | None:
        """Markers come from special tokens only: a special token's text ends with its marker, and the text before
        it (ByteCodec's U+FFFD flush) belongs to the text before. Text between or after calls is dropped."""
        reasoning, content, calls = [], [], []
        state = "reasoning" if thinking else "content"  # then "call" (its body in `body`), "after_call"
        body: list[str] = []
        texts = {"reasoning": reasoning, "content": content, "call": body}
        for token in tokens:
            marker = None
            text = token.text
            if token.special:
                marker = max((s for s in self._specials if text.endswith(s)), key=len, default=None)
                if marker is None:
                    return None
                text = text[: -len(marker)]
            if state in texts:
                texts[state].append(text)
            if marker is None:
                continue
            if marker in ENDS:
                if state not in ("content", "after_call"):
                    return None
                return {
                    "role": "assistant",
                    "content": "".join(content),
                    "reasoning_content": "".join(reasoning),
                    "tool_calls": calls,
                }
            if marker == THINK_END and state == "reasoning":
                state = "content"
            elif marker == CALL_OPEN and state in ("content", "after_call"):
                state, body[:] = "call", []
            elif marker == CALL_CLOSE and state == "call":
                call = self._call("".join(body))
                if call is None:
                    return None
                calls.append(call)
                state = "after_call"
            else:
                return None
        return None  # no end

    def _call(self, body: str) -> dict | None:
        """One <tool_call> block's body as an OpenAI tool call (arguments as JSON text, values decoded without a
        schema); None unless the block gives exactly one call."""
        result = self._detector.detect_and_parse(CALL_OPEN + body + CALL_CLOSE, [])
        if len(result.calls) != 1:
            return None
        [call] = result.calls
        return {"type": "function", "function": {"name": call.name, "arguments": call.parameters}}


MODEL_DATA = ModelData(
    id="qwen4",
    served_name="qwen4-35b-a3b",
    encoder=_Encoder,
    ids=ROOT / "data" / "teacher" / "qwen4.ids.json",
    teacher_rows={"set": Path("teacher-qwen4/set"), "long": Path("teacher-qwen4/long")},
    speed_prompts=ROOT / "python" / "src" / "ttiom" / "eval" / "data" / "qwen4",
    think_end=THINK_END,
    call_markers=(CALL_OPEN,),
    bos=None,
    eos=248046,
    generation_prompt=(248045, 74455, 198, 248068),  # <|im_start|>assistant\n<think>
)


def by_id(model_id: str) -> ModelData:
    """The ModelData of the Model with this MODELS id; KeyError naming it for none."""
    if model_id != MODEL_DATA.id:
        raise KeyError(f"{model_id!r}: no Model has this id; known: {', '.join(MODELS)}")
    return MODEL_DATA


def model_data(served_name: str) -> ModelData:
    """The ModelData of the Model served under `served_name`; KeyError naming it for none."""
    if served_name != MODEL_DATA.served_name:
        raise KeyError(f"{served_name!r}: no Model is served under this name; known: {MODEL_DATA.served_name}")
    return MODEL_DATA
