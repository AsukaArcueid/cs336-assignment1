"""M1 必做：小语料 BPE 训练 + 前几次合并 trace + roundtrip 验证。

用法:
    python scripts/bpe_trace.py --out <输出目录> [--corpus <文本文件>] [--vocab-size 300]

产出:
    <输出目录>/bpe_trace.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cs336_basics.bpe import merge, tokenize, Tokenizer  # noqa: E402


def show_merges(merges, n: int) -> list[dict]:
    out = []
    for i, (a, b) in enumerate(merges[:n]):
        out.append({
            "index": i,
            "left": a.decode("utf-8", errors="replace"),
            "right": b.decode("utf-8", errors="replace"),
            "left_bytes": list(a),
            "right_bytes": list(b),
            "merged": (a + b).decode("utf-8", errors="replace"),
        })
    return out


def aaa_demo() -> dict:
    """用仓库里的 merge() 展示：统计时 'aaa' 里有 2 个 'aa'，但一轮非重叠合并只产生 (aa,a)。

    注意：仓库里 pre-token 用「字节值的 int 元组」表示，词表是 {int: bytes}。
    """
    word = (97, 97, 97)  # b"aaa"
    total_count = Counter({word: 1})
    counts_of_pairs = Counter({(97, 97): 2})  # 位置 0-1 与 1-2 各一次
    pair_to_words = defaultdict(set)
    pair_to_words[(97, 97)] = {word}
    merges: list = []
    vocab = {i: bytes([i]) for i in range(256)}
    total_count, counts_of_pairs, pair_to_words, merges, vocab = merge(
        total_count, counts_of_pairs, pair_to_words, merges, 256, vocab
    )
    merged_word = total_count.most_common(1)[0][0]
    return {
        "pre_token": "aaa",
        "pair_count_for_aa": 2,
        "pairs_seen": ["(a,a) 出现在位置 0-1", "(a,a) 出现在位置 1-2"],
        "merge_recorded": [merges[0][0].decode(), merges[0][1].decode()],  # 记录的是 (a,a)
        "word_after_one_round": [vocab[x].decode() for x in merged_word],
        "vocab_of_new_token": vocab[256].decode(),
        "explanation": (
            "统计阶段允许 pair 重叠，所以 'aaa' 贡献 2 次 (a,a)；"
            "合并阶段从左到右非重叠，(a,a) 先合并成 'aa'，剩下的 'a' 不再与它合并，"
            "因此一轮之后是 ('aa','a') 而不是 ('aa','aa')。"
        ),
    }


def tie_break_demo() -> dict:
    """同频次时按 bytes 元组字典序取大（仓库 merge() 里的 tie-break）。"""
    vocab = {i: bytes([i]) for i in range(256)}
    a = (122, 122)  # (z,z)
    b = (97, 97)  # (a,a)
    return {
        "pair_A": [vocab[x].decode() for x in a],
        "pair_B": [vocab[x].decode() for x in b],
        "tuple_compare_bytes": "A > B 为 %s" % ((vocab[a[0]], vocab[a[1]]) > (vocab[b[0]], vocab[b[1]])),
        "rule": "频次相同时，比较 bytes 元组的字典序，取字典序更大的 pair。",
    }


def decode_any(tokenizer: Tokenizer, ids: list[int]) -> tuple[str, str | None]:
    """Tokenizer.decode 内部调用 ids.tolist()，只接受 tensor；encode 返回的是 list。

    这里两种都试，并记录哪种能用。
    """
    try:
        return tokenizer.decode(ids), None
    except AttributeError as exc:
        import torch

        return tokenizer.decode(torch.tensor(ids)), f"decode(list) 报错（{exc}），改用 tensor 成功"


def roundtrip(tokenizer: Tokenizer) -> dict:
    cases = [
        "你好，hello world!🙂",
        "Hello, 世界！",
        "emoji: 🙂🚀🎉",
        "mixed 中英文 mixed 123",
        "<|endoftext|>",
        "a" * 300,
    ]
    out = []
    for text in cases:
        ids = tokenizer.encode(text)
        back, err = decode_any(tokenizer, ids)
        out.append({
            "text": text,
            "num_tokens": len(ids),
            "num_bytes": len(text.encode("utf-8")),
            "decoded": back,
            "exact_match": back == text,
            "decode_list_error": err,
        })
    return {
        "cases": out,
        "all_exact": all(c["exact_match"] for c in out),
        "note": (
            "roundtrip 正确只能说明 bytes->token->bytes 没有丢信息；"
            "它无法区分不同的分词规则（不同的 merge 顺序可能编码成不同 token 序列，"
            "但仍然能还原成同样的文本）。要验证编码规则本身，"
            "需要检查 token id 序列是否等于按 merge rank 贪心合并的结果。"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--corpus", default=str(REPO / "tests/fixtures/tinystories_sample_5M.txt"))
    ap.add_argument("--vocab-size", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--special-token", default="<|endoftext|>")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = Path(args.corpus)
    if not corpus.exists():
        raise SystemExit(f"语料不存在: {corpus}")

    t0 = time.perf_counter()
    vocab, merges = tokenize(str(corpus), args.vocab_size, [args.special_token], args.workers)
    t1 = time.perf_counter()

    tokenizer = Tokenizer(vocab, merges, [args.special_token])

    record = {
        "corpus": str(corpus),
        "corpus_bytes": corpus.stat().st_size,
        "vocab_size_target": args.vocab_size,
        "vocab_size_actual": len(vocab),
        "num_merges": len(merges),
        "train_seconds": t1 - t0,
        "first_merges": show_merges(merges, 15),
        "aaa_demo": aaa_demo(),
        "tie_break": tie_break_demo(),
        "roundtrip": roundtrip(tokenizer),
    }
    (out_dir / "bpe_trace.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"语料: {corpus}  ({record['corpus_bytes']:,} bytes)")
    print(f"训练耗时: {record['train_seconds']:.2f}s   词表: {record['vocab_size_actual']}   merges: {record['num_merges']}")
    print("\n前 15 次合并:")
    for m in record["first_merges"]:
        print(f"  {m['index']:>3}: {m['left']!r} + {m['right']!r} -> {m['merged']!r}")
    print("\n'aaa' 语义:", json.dumps(record["aaa_demo"], ensure_ascii=False, indent=2))
    print("\nroundtrip:")
    for c in record["roundtrip"]["cases"]:
        print(f"  {c['text'][:40]!r:45} tokens={c['num_tokens']:<5} bytes={c['num_bytes']:<5} ok={c['exact_match']}")
    print(f"\n写入 {out_dir / 'bpe_trace.json'}")


if __name__ == "__main__":
    main()
