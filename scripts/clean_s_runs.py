#!/usr/bin/env python3
"""Shorten anomalously long lowercase-s runs and re-tokenize TinyStories.

The source text is transformed in memory one <|endoftext|>-aligned chunk at a
time.  The original text and token file are never modified.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cs336_basics.bpe import Tokenizer, find_chunk_boundaries  # noqa: E402


TARGET_LENGTHS = frozenset({5, 6, 7, 8, 10, 11, 666, 1100})
S_RUN = re.compile(r"s{5,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace selected long s-runs by 3 or 4 s characters and re-tokenize."
    )
    parser.add_argument(
        "--input-text", default=str(REPO / "data/TinyStoriesV2-GPT4-train.txt")
    )
    parser.add_argument(
        "--output", default=str(REPO / "data/train_tokens_clean_s.bin")
    )
    parser.add_argument("--vocab", default=str(REPO / "bpe_tinystories/vocab_10000.json"))
    parser.add_argument("--merges", default=str(REPO / "bpe_tinystories/merge_10000.txt"))
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--chunks", type=int, default=100)
    args = parser.parse_args()

    input_path = Path(args.input_text)
    output_path = Path(args.output)
    if output_path.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_path.exists():
        raise SystemExit(f"Refusing to overwrite stale temporary file: {temporary_path}")

    tokenizer = Tokenizer.from_files(args.vocab, args.merges, ["<|endoftext|>"])
    rng = random.Random(args.seed)
    original_counts: Counter[int] = Counter()
    replacement_counts: Counter[int] = Counter()
    token_count = 0

    def shorten(match: re.Match[str]) -> str:
        original_length = len(match.group())
        if original_length not in TARGET_LENGTHS:
            return match.group()
        replacement_length = rng.choice((3, 4))
        original_counts[original_length] += 1
        replacement_counts[replacement_length] += 1
        return "s" * replacement_length

    eos_bytes = b"<|endoftext|>"
    try:
        with input_path.open("rb") as source:
            boundaries = find_chunk_boundaries(
                source,
                desired_num_chunks=args.chunks,
                split_special_token=eos_bytes,
            )
            with temporary_path.open("wb") as destination:
                for chunk_index, (start, end) in enumerate(
                    zip(boundaries, boundaries[1:]), start=1
                ):
                    source.seek(start)
                    text = source.read(end - start).decode("utf-8", errors="replace")
                    cleaned = S_RUN.sub(shorten, text)
                    ids = tokenizer.encode(cleaned)
                    np.asarray(ids, dtype=np.uint16).tofile(destination)
                    token_count += len(ids)
                    print(
                        f"chunk {chunk_index}/{len(boundaries) - 1}: "
                        f"{token_count:,} tokens written",
                        flush=True,
                    )
        temporary_path.replace(output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"output: {output_path}")
    print(f"tokens: {token_count:,}")
    print(f"original run counts: {dict(sorted(original_counts.items()))}")
    print(f"replacement counts: {dict(sorted(replacement_counts.items()))}")
    print(f"seed: {args.seed}")


if __name__ == "__main__":
    main()
