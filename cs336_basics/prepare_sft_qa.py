#!/usr/bin/env python3
"""
Build a supervised fine-tuning (SFT) question answering dataset from Hugging Face datasets of single-turn factual
questions, tokenized with the Llama 2 SentencePiece tokenizer. By default, both sources are combined:
- `amd/InstructGpt-NaturalQa` (`naturalqa`, ~1.3M rows),
- `amd/InstructGpt-TriviaQa` (`triviaqa`, ~1.1M rows).
They share the same format: a `conversations` column with one user turn followed by one assistant turn.

Each example is formatted as (the question is normalized: capitalized, with a trailing `?` if needed)

    <s>Question: Where was the movie shawshank redemption filmed?
    Answer: Mansfield Reformatory</s>

The prompt (`<s>Question: ...?\\nAnswer:`) and the answer are encoded separately and concatenated, so at inference
the model is prompted with `Question: {question}\\nAnswer:` and generates the answer followed by `</s>`.
The loss is only computed on the answer tokens and the final `</s>`.

The raw datasets are heavily duplicated (e.g. NaturalQa has ~1.3M rows but only ~137k distinct question/answer pairs,
some questions appear tens of thousands of times), so exact duplicates (same case-insensitive question and same answer,
also across sources) are dropped unless `--keep_duplicates` is given.

Examples that don't fit in the context window (more than `--max_tokens` tokens, including `<s>` and `</s>`) are
dropped, never truncated. Malformed rows (not exactly one user turn followed by one assistant turn, or empty) are
dropped too.

The datasets only have a `train` split, so a validation split is carved out deterministically from the hash of the
normalized question: duplicated questions always fall in the same split.

Outputs (read by `cs336_basics.dataset.MemoryMappedSFTDataset`, which memory-maps the `.npy` files):
- `<output_dir>/<prefix>-{train,valid}/`, a directory with
    - `input_ids.npy` (N, max_tokens + 1) uint16, padded with `</s>`
    - `loss_mask.npy` (N, max_tokens + 1) bool, True on the tokens the model must predict (answer + `</s>`)
    - `lengths.npy` (N,) int64, number of real tokens of each example
- `<output_dir>/<prefix>-{train,valid}.jsonl`, the kept examples in text form (for inspection).

The `datasets` package lives in the `data` dependency group, not in the training dependencies.

Usage:
    uv run --group data cs336_basics/prepare_sft_qa.py
    uv run --group data cs336_basics/prepare_sft_qa.py --datasets triviaqa --prefix sft-triviaqa
    uv run --group data cs336_basics/prepare_sft_qa.py --max_examples 10000 --prefix sft-qa-10k
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
from tqdm import tqdm

from cs336_basics.dataset import save_sft_dataset
from cs336_basics.llama2_tokenizer import TOKEN_DTYPE, load_tokenizer

DATASETS = {
    "naturalqa": "amd/InstructGpt-NaturalQa",
    "triviaqa": "amd/InstructGpt-TriviaQa",
}
DEFAULT_MAX_TOKENS = 256
DEFAULT_VALID_FRACTION = 0.01
HASH_BUCKETS = 1_000_000
PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def normalize_question(question: str) -> str:
    """Strip the question, capitalize its first letter and end it with `?` if it has no final punctuation."""
    question = " ".join(question.split())
    if not question:
        return question
    question = question[0].upper() + question[1:]
    if question[-1] not in "?.!":
        question += "?"
    return question


def format_prompt(question: str) -> str:
    """Prompt given to the model (both for SFT and at inference) for an already normalized question."""
    return PROMPT_TEMPLATE.format(question=question)


def parse_conversation(conversations: list[dict[str, str]]) -> tuple[str, str] | None:
    """Return `(question, answer)` from a single user/assistant exchange, or None if the row is malformed."""
    if len(conversations) != 2:
        return None
    user, assistant = conversations
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        return None
    question = normalize_question(user.get("content") or "")
    answer = (assistant.get("content") or "").strip()
    if not question or not answer:
        return None
    return question, answer


def build_example(
    prompt_ids: list[int], answer_ids: list[int], bos_id: int, eos_id: int, max_tokens: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Concatenate `<s> prompt answer </s>` and build its loss mask (True on the answer and `</s>`).
    Returns None if the example has more than `max_tokens` tokens or an empty answer.
    """
    if not answer_ids:
        return None
    ids = [bos_id, *prompt_ids, *answer_ids, eos_id]
    if len(ids) > max_tokens:
        return None
    mask = np.zeros(len(ids), dtype=bool)
    mask[1 + len(prompt_ids) :] = True
    return np.asarray(ids, dtype=TOKEN_DTYPE), mask


def is_validation_question(question: str, valid_fraction: float = DEFAULT_VALID_FRACTION) -> bool:
    """Deterministically assign a question to the validation split based on its hash."""
    bucket = int(hashlib.md5(question.lower().encode("utf-8")).hexdigest(), 16) % HASH_BUCKETS
    return bucket < valid_fraction * HASH_BUCKETS


def batched(iterable: Iterable[Any], batch_size: int) -> Iterator[list[Any]]:
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


class SplitWriter:
    """Accumulate the examples of a split and save them as a directory of `.npy` files (+ `.jsonl` written on the fly)."""

    def __init__(self, output_prefix: Path, width: int, eos_id: int):
        self.output_prefix = output_prefix
        self.width = width
        self.eos_id = eos_id
        self.ids: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        self._jsonl = open(output_prefix.with_suffix(".jsonl"), "w", encoding="utf-8")  # noqa: SIM115

    def add(self, ids: np.ndarray, mask: np.ndarray, record: dict[str, Any]) -> None:
        self.ids.append(ids)
        self.masks.append(mask)
        self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")

    def finalize(self) -> int:
        """Write the `.npy` files to the `output_prefix` directory. Returns the number of examples."""
        self._jsonl.close()
        n = len(self.ids)
        input_ids = np.full((n, self.width), self.eos_id, dtype=TOKEN_DTYPE)
        loss_mask = np.zeros((n, self.width), dtype=bool)
        lengths = np.fromiter((len(ids) for ids in self.ids), dtype=np.int64, count=n)
        for i, (ids, mask) in enumerate(zip(self.ids, self.masks, strict=True)):
            input_ids[i, : len(ids)] = ids
            loss_mask[i, : len(mask)] = mask
        save_sft_dataset(self.output_prefix, input_ids, loss_mask, lengths)
        return n


def process(
    tokenizer: spm.SentencePieceProcessor,
    rows: Iterable[dict[str, Any]],
    writers: dict[str, SplitWriter],
    max_tokens: int,
    valid_fraction: float,
    batch_size: int = 10_000,
    deduplicate: bool = True,
) -> Counter:
    """
    Format, tokenize, filter and route every row (dict with `conversations` and an optional `source` name) to its split
    writer. Returns counters of kept/dropped rows.
    """
    stats: Counter = Counter()
    seen: set[tuple[str, str]] = set()
    bos_id, eos_id = tokenizer.bos_id(), tokenizer.eos_id()
    for batch in batched(rows, batch_size):
        parsed = []
        for row in batch:
            qa = parse_conversation(row["conversations"])
            if qa is None:
                stats["dropped_malformed"] += 1
                continue
            if deduplicate:
                key = (qa[0].lower(), qa[1])
                if key in seen:
                    stats["dropped_duplicate"] += 1
                    continue
                seen.add(key)
            parsed.append((*qa, row.get("source", "")))
        if not parsed:
            continue
        prompts = [format_prompt(question) for question, _, _ in parsed]
        prompt_ids = tokenizer.encode(prompts, num_threads=-1)
        answer_ids = tokenizer.encode([answer for _, answer, _ in parsed], num_threads=-1)
        for (question, answer, source), prompt, p_ids, a_ids in zip(
            parsed, prompts, prompt_ids, answer_ids, strict=True
        ):
            example = build_example(p_ids, a_ids, bos_id, eos_id, max_tokens)
            if example is None:
                stats["dropped_too_long"] += 1
                continue
            split = "valid" if is_validation_question(question, valid_fraction) else "train"
            ids, mask = example
            stats[f"kept_{split}"] += 1
            stats[f"source_{source}"] += 1
            stats[f"length_bucket_{(len(ids) - 1) // 32 * 32}"] += 1
            record = {"id": stats["kept_train"] + stats["kept_valid"], "source": source, "query": question,
                      "answer": answer, "prompt": prompt, "response": answer}  # fmt: skip
            writers[split].add(ids, mask, record)
    return stats


def load_rows(sources: list[str], max_examples: int | None) -> tuple[Iterator[dict[str, Any]], int]:
    """
    Return an iterator over the rows of the given sources (keys of DATASETS), one source after the other, each row
    tagged with its `source`, and the total number of rows. `max_examples` limits the number of rows of each source.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("The `datasets` package is missing. Run this script with `uv run --group data ...`.") from e
    datasets = []
    for source in sources:
        dataset = load_dataset(DATASETS[source], split="train")
        if max_examples is not None:
            dataset = dataset.select(range(min(max_examples, len(dataset))))
        datasets.append((source, dataset))

    def rows() -> Iterator[dict[str, Any]]:
        for source, dataset in datasets:
            for row in dataset:
                yield {"source": source, "conversations": row["conversations"]}

    return rows(), sum(len(dataset) for _, dataset in datasets)


def main():
    parser = argparse.ArgumentParser(description="Build a tokenized SFT question answering dataset")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="Source datasets (default: all)",
    )
    parser.add_argument("--output_dir", type=str, default="data", help="Directory of the output files")
    parser.add_argument("--prefix", type=str, default="sft-qa", help="Output files: <prefix>-{train,valid}")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Context window (with <s>, </s>)")
    parser.add_argument("--valid_fraction", type=float, default=DEFAULT_VALID_FRACTION, help="Validation fraction")
    parser.add_argument("--max_examples", type=int, default=None, help="Only use the first N rows of each source")
    parser.add_argument("--keep_duplicates", action="store_true", help="Keep duplicated question/answer pairs")
    args = parser.parse_args()

    if not 0 < args.valid_fraction < 1:
        parser.error("--valid_fraction must be in (0, 1)")

    tokenizer = load_tokenizer()
    rows, num_rows = load_rows(args.datasets, args.max_examples)
    # One extra column: inputs are ids[:-1] and targets ids[1:].
    width = args.max_tokens + 1
    output_dir = Path(args.output_dir)
    writers = {
        split: SplitWriter(output_dir / f"{args.prefix}-{split}", width, tokenizer.eos_id())
        for split in ("train", "valid")
    }
    stats = process(
        tokenizer,
        tqdm(rows, total=num_rows, desc="examples", unit="ex"),
        writers,
        args.max_tokens,
        args.valid_fraction,
        deduplicate=not args.keep_duplicates,
    )

    for split, writer in writers.items():
        n = writer.finalize()
        print(f"Saved {n:,} {split} examples to {writer.output_prefix}/")
    total = sum(v for k, v in stats.items() if k.startswith(("kept_", "dropped_")))
    print(f"Rows: {total:,}, dropped too long (> {args.max_tokens} tokens): {stats['dropped_too_long']:,}, "
          f"dropped malformed: {stats['dropped_malformed']:,}, dropped duplicates: {stats['dropped_duplicate']:,}")  # fmt: skip
    for source in args.datasets:
        print(f"Kept examples from {DATASETS[source]}: {stats[f'source_{source}']:,}")
    print("Length histogram of kept examples (tokens):")
    for bucket in sorted(int(k.removeprefix("length_bucket_")) for k in stats if k.startswith("length_bucket_")):
        print(f"  ({bucket:3d}, {bucket + 32:3d}]: {stats[f'length_bucket_{bucket}']:,}")


if __name__ == "__main__":
    main()
