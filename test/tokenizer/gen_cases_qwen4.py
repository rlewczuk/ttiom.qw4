# SPDX-License-Identifier: Apache-2.0
"""Writes the C++ tokenizer's expected values for Qwen4, test/data/tokenizer/qwen4/cases.jsonl, from tiktoken.

    uv run --project python python test/tokenizer/gen_cases_qwen4.py [--check]
    PYTHONPATH=python/src /v/data2/venvs/qwen4-teacher/bin/python -B test/tokenizer/gen_cases_qwen4.py --crosscheck

The oracle is ttiom.qwen4.tokenizer() on $TTIOM_QWEN4_CHECKPOINT_DIR (Qwen4's shipped tokenizer, tiktoken
0.14.0). The texts: DeepSeek's corpus (test/data/tokenizer/corpus/), the Teacher texts (data/teacher/), Qwen4's
corpus (test/data/tokenizer/qwen4/corpus/, one JSON string per line), every special text, class probes, four
64 KiB runs, fuzz cases and decode-only sequences. The output is deterministic (fixed seed). --check regenerates
in memory and exits 1 unless the committed file is identical. --crosscheck also compares every case with the
shipped Qwen4Tokenizer through transformers' AutoTokenizer(trust_remote_code=True), in a venv that has
transformers (the Teacher venv); it writes nothing.

Lines, compact JSON:
- first: {"meta": {"tiktoken", "seed", "tiktoken_model_sha256", "tokenizer_config_sha256"}};
- encode cases: {"name", "text", "ids", "plain", "decoded"}: `ids` with every special text matched
  (tokenize_segment(allow_special=True)), `plain` with none (omitted when equal to `ids`), `decoded` = decode(ids);
- decode-only cases: {"name", "ids", "decoded"}.

Every content minimum of the Acceptance Criteria is asserted here.
"""

import argparse
import json
import os
import random
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "test" / "data" / "tokenizer" / "qwen4"
CORPUS = DATA / "corpus"
DEEPSEEK_CORPUS = ROOT / "test" / "data" / "tokenizer" / "corpus"
TEACHER = ROOT / "data" / "teacher"
TEACHER_TEXTS = ["agent", "code", "docs", "english", "multilingual"]
OVERRIDES = ROOT / "src" / "tokenizer" / "unicode-overrides-qwen4.inc"
SEED = 20261205
MAX_BYTES = 4_000_000  # test/data/tokenizer/qwen4/
RUN = 65536
FUZZ_CASES = 5000
DECODE_CASES = 2000
PROBE_STRIDE = 256
PROBES_PER_CASE = 32


def check(condition: bool, what: str) -> None:
    if not condition:
        raise SystemExit(f"gen_cases_qwen4: content minimum missed: {what}")


def scalar_values():
    yield from range(0xD800)
    yield from range(0xE000, 0x110000)


class Generator:
    def __init__(self, checkpoint: Path):
        from ttiom.qwen4.tokenizer import PINS, tokenizer

        self.tok = tokenizer(checkpoint)
        self.pins = PINS
        self.specials = list(self.tok.special_tokens)
        self.rng = random.Random(SEED)
        self.lines: list[str] = []
        self.texts: dict[str, str] = {}
        self.records: list[dict] = []

    def emit(self, record: dict) -> None:
        self.records.append(record)
        self.lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))

    def encode_case(self, name: str, text: str) -> None:
        check(name not in self.texts, f"unique case name {name}")
        text.encode("utf-8")  # no lone surrogates
        ids = self.tok.tokenize_segment(text, allow_special=True)
        plain = self.tok.tokenize_segment(text, allow_special=False)
        record = {"name": name, "text": text, "ids": ids}
        if plain != ids:
            record["plain"] = plain
        record["decoded"] = self.tok.decode(ids)
        self.emit(record)
        self.texts[name] = text

    def jsonl(self, directory: Path, stem: str, prefix: str) -> None:
        lines = (directory / f"{stem}.jsonl").read_text(encoding="utf-8").removesuffix("\n").split("\n")
        for i, line in enumerate(lines):
            self.encode_case(f"{prefix}{stem}/{i}", json.loads(line))

    def deepseek_corpus(self) -> None:
        for sub in ["code", "multilingual"]:
            for path in sorted((DEEPSEEK_CORPUS / sub).iterdir()):
                self.encode_case(f"deepseek/{sub}/{path.name}", path.read_text(encoding="utf-8"))
        for stem in ["whitespace", "digits", "edge"]:
            self.jsonl(DEEPSEEK_CORPUS, stem, "deepseek/")
        for stem in TEACHER_TEXTS:
            self.encode_case(f"teacher/{stem}", (TEACHER / f"{stem}.txt").read_text(encoding="utf-8"))

    def qwen4_corpus(self) -> None:
        for path in sorted(CORPUS.glob("*.jsonl")):
            self.jsonl(CORPUS, path.stem, "")
        text = "".join(self.texts.values())
        for what, needle in [
            ("'ſ", "'ſ"),
            ("’s", "’s"),
            ("NUL", "\0"),
            ("U+FFFD", "�"),
            ("U+10FFFF", "\U0010ffff"),
            ("U+0085", "\u0085"),
            ("U+2028", " "),
            ("U+3000", "　"),
            ("U+00A0", " "),
            ("a private-use codepoint", ""),
            ("<|reserved_token_999999|>", "<|reserved_token_999999|>"),
        ]:
            check(needle in text, f"the corpus has {what}")
        check(re.search(r"\r(?!\n)", text) is not None, "the corpus has a lone \\r")
        for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'VE", "'M", "'LL", "'D"]:
            check(contraction in text, f"the corpus has {contraction}")

    def special_tokens(self) -> None:
        seps = ["", "word", " ", "\n", "中文", "12", "x", "  ", "<", "|", "'s"]
        chunk = 24
        for k in range(0, len(self.specials), chunk):
            parts = []
            for i, t in enumerate(self.specials[k : k + chunk]):
                parts += [seps[i % len(seps)], t]
            self.encode_case(f"special/{k // chunk}", "".join(parts) + "end")
        # Unterminated prefixes and lone suffixes, which stay ordinary text.
        for k in range(0, len(self.specials), chunk):
            parts = []
            for t in self.specials[k : k + chunk]:
                parts += [t[:-1], " ", t[1:], "\n"]
            self.encode_case(f"special-partial/{k // chunk}", "".join(parts))
        joined = "".join(self.texts[n] for n in self.texts if n.startswith("special/"))
        missing = [t for t in self.specials if t not in joined]
        check(len(self.specials) == 276 and not missing, f"all 276 special texts, missing {missing[:5]}")

    def probes(self) -> None:
        """Each override range's ends and every PROBE_STRIDE-th scalar value, in contexts that ask each class."""
        cps = set(range(0, 0x110000, PROBE_STRIDE)) - set(range(0xD800, 0xE000))
        ranges = re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+), 0x[0-9A-F]+\}", OVERRIDES.read_text(encoding="utf-8"))
        check(len(ranges) > 0, f"override ranges in {OVERRIDES}")
        for first, last in ranges:
            cps |= {int(first, 16), int(last, 16)}
        cps = sorted(cps)
        for k in range(0, len(cps), PROBES_PER_CASE):
            parts = [f"x{c}a {c}{c}1{c}'{c}.{c}\n{c} " for c in map(chr, cps[k : k + PROBES_PER_CASE])]
            self.encode_case(f"probe/{k // PROBES_PER_CASE}", "".join(parts))

    def runs(self) -> None:
        for what, ch in [("letter", "a"), ("space", " "), ("newline", "\n"), ("digit", "7")]:
            self.encode_case(f"run/{what}", ch * RUN)

    def fuzz_alphabet(self) -> list[tuple[int, object]]:
        def rng_range(lo: int, hi: int):
            return lambda r: chr(r.randint(lo, hi))

        def pick(items):
            return lambda r: r.choice(items)

        spaces = [" ", "  ", "\t", "\n", "\r", "\r\n", "\n\n", "\u00a0", "\u3000", "\u2028", "\u2029", "\u0085"]
        spaces += ["\u000b", "\u000c", "\u180e", "\u200b", "\ufeff", "\u1680", "\u202f", "\u205f"]
        spaces += [chr(c) for c in range(0x2000, 0x200B)]
        digits = [chr(c) for base in [0x30, 0x660, 0x6F0, 0x966, 0x9E6, 0xE50, 0xFF10] for c in range(base, base + 10)]
        digits += ["½", "²", "①", "Ⅳ", "〇", "𝟘", "𑁦"]
        emoji = ["😀", "👍🏽", "👨\u200d👩\u200d👧", "❤️", "🏳️\u200d🌈", "🇵🇱", "🧑\u200d💻", "⃣", "#️⃣"]
        marks = [chr(c) for c in [*range(0x300, 0x370), 0x483, 0x591, 0x5B4, 0x64B, 0x93C, 0x94D, 0xE31, 0xE48]]
        marks += [chr(c) for c in [0x1AB0, 0x1DC0, 0x20D0, 0x302A, 0x3099, 0x309A, 0xFE20, 0x1D167, 0xE0100]]
        letters = [rng_range(0x391, 0x3C9), rng_range(0x410, 0x44F), rng_range(0x621, 0x64A), rng_range(0x5D0, 0x5EA)]
        letters += [rng_range(0x905, 0x939), rng_range(0xE01, 0xE2E), rng_range(0xC0, 0x17F), rng_range(0x10A0, 0x10FF)]
        added = self.specials

        def added_fragment(r):
            t = r.choice(added)
            if r.random() < 0.5:
                return t
            a = r.randrange(len(t))
            return t[a : r.randint(a + 1, len(t))]

        def any_scalar(r):
            while True:
                c = r.randrange(0x110000)
                if not 0xD800 <= c <= 0xDFFF:
                    return chr(c)

        return [
            (20, rng_range(0x61, 0x7A)),
            (6, rng_range(0x41, 0x5A)),
            (10, pick(list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))),
            (6, rng_range(0x30, 0x39)),
            (4, pick(digits)),
            (6, rng_range(0x4E00, 0x9FA5)),
            (1, pick([chr(c) for c in [0x4DFF, 0x3400, 0x9FA6, 0x9FFF, 0xF900, 0x20000, 0x3007, 0x3005]])),
            (4, rng_range(0x3040, 0x309F)),
            (4, rng_range(0x30A0, 0x30FF)),
            (2, rng_range(0xFF61, 0xFF9F)),
            (3, rng_range(0xAC00, 0xD7A3)),
            (1, rng_range(0x1100, 0x11FF)),
            (4, pick(marks)),
            (12, pick(spaces)),
            (3, pick(emoji)),
            (4, added_fragment),
            (6, lambda r: r.choice(letters)(r)),
            (3, rng_range(0x2000, 0x2BFF)),
            (2, rng_range(0xFF01, 0xFF5E)),
            (2, rng_range(0x3000, 0x303F)),
            (1, pick([chr(c) for c in [*range(0x00, 0x20), *range(0x7F, 0xA0)]])),
            (2, any_scalar),
        ]

    def fuzz(self) -> None:
        alphabet = self.fuzz_alphabet()
        alphabet.append((4, lambda r: r.choice(["'s", "'S", "'ſ", "'re", "'LL", "’s", "'", "ſ"])))
        weights = [w for w, _ in alphabet]
        makers = [m for _, m in alphabet]
        for i in range(FUZZ_CASES):
            n = self.rng.randint(1, 16)
            parts = []
            for maker in self.rng.choices(makers, weights, k=n):
                s = maker(self.rng)
                parts.append(s * self.rng.randint(2, 5) if self.rng.random() < 0.1 else s)
            self.encode_case(f"fuzz/{i}", "".join(parts))
        check(FUZZ_CASES >= 5000, ">= 5,000 fuzz cases")

    def decode_only(self) -> None:
        size = self.tok.encoding.n_vocab
        check(size == 248_320, f"248,320 ids, have {size}")
        byte_ids = [self.tok.ranks[bytes([b])] for b in range(256)]
        special_ids = list(self.tok.special_tokens.values())
        for i in range(DECODE_CASES):
            ids = []
            for _ in range(self.rng.randint(1, 12)):
                u = self.rng.random()
                if u < 0.45:
                    ids.append(self.rng.choice(byte_ids))
                elif u < 0.55:
                    ids.append(self.rng.choice(special_ids))
                else:
                    ids.append(self.rng.randrange(size))
            self.emit({"name": f"decode/{i}", "ids": ids, "decoded": self.tok.decode(ids)})
        check(DECODE_CASES >= 2000, ">= 2,000 decode-only sequences")

    def run(self) -> bytes:
        import tiktoken

        self.emit(
            {
                "meta": {
                    "tiktoken": tiktoken.__version__,
                    "seed": SEED,
                    "tiktoken_model_sha256": self.pins["tiktoken.model"],
                    "tokenizer_config_sha256": self.pins["tokenizer_config.json"],
                }
            }
        )
        self.deepseek_corpus()
        self.qwen4_corpus()
        self.special_tokens()
        self.probes()
        self.runs()
        self.fuzz()
        self.decode_only()
        return ("\n".join(self.lines) + "\n").encode("utf-8")


def crosscheck(generator: Generator, checkpoint: Path) -> int:
    """Every case against the shipped Qwen4Tokenizer: tokenize_segment both ways and decode."""
    from transformers import AutoTokenizer

    # tokenization_qwen4.py imports xgrammar inside init_xgrammar only (SGLang's hook), but transformers checks
    # every import of the file first: a stub stands in for it.
    sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
    shipped = AutoTokenizer.from_pretrained(str(checkpoint), trust_remote_code=True)
    differences = 0
    cases = 0
    for record in generator.records:
        if "name" not in record:
            continue
        cases += 1
        got = {}
        if "text" in record:
            got["ids"] = shipped.tokenize_segment(record["text"], allow_special=True)
            got["plain"] = shipped.tokenize_segment(record["text"], allow_special=False)
            got["decoded"] = shipped.decode(got["ids"])
            want = {"ids": record["ids"], "plain": record.get("plain", record["ids"]), "decoded": record["decoded"]}
        else:
            got["decoded"] = shipped.decode(record["ids"])
            want = {"decoded": record["decoded"]}
        if got != want:
            differences += 1
            if differences <= 10:
                print(f"gen_cases_qwen4: {record['name']} differs from the shipped tokenizer", file=sys.stderr)
    print(f"gen_cases_qwen4: crosscheck of {cases} cases: {differences} differences")
    return 1 if differences else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DATA / "cases.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    mode.add_argument("--crosscheck", action="store_true", help="compare with the shipped tokenizer (transformers)")
    args = parser.parse_args(argv)
    checkpoint = os.environ.get("TTIOM_QWEN4_CHECKPOINT_DIR")
    if not checkpoint:
        parser.error("TTIOM_QWEN4_CHECKPOINT_DIR is not set")
    generator = Generator(Path(checkpoint))
    data = generator.run()
    if args.crosscheck:
        return crosscheck(generator, Path(checkpoint))
    corpus = sum(p.stat().st_size for p in CORPUS.rglob("*") if p.is_file())
    check(len(data) + corpus <= MAX_BYTES, f"cases.jsonl and the corpus <= 4 MB, have {len(data) + corpus}")
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != data:
            print(f"gen_cases_qwen4: {args.out} differs from a fresh run; regenerate it", file=sys.stderr)
            return 1
        return 0
    args.out.write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
