"""§7.2.2 generate：用已有 checkpoint 生成文本并留档。

用法:
    python scripts/generate_sample.py --out <输出目录> [--max-new-tokens 256]

产出:
    <输出目录>/sample_*.json   含 prompt / 采样参数 / 完整 token 序列 / 解码文本
    <输出目录>/sample_*.txt   纯文本，方便直接贴进报告
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from cs336_basics.bpe import Tokenizer  # noqa: E402
from cs336_basics.transformer import Transformer, AdamW, load_checkpoint, decode  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_cfg import infer_model_config  # noqa: E402

MODEL_CFG = dict(
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_layers=4,
    num_heads=16,
    d_ff=1344,
    rope_theta=10000.0,
)

PROMPTS = {
    "story": (
        "Once upon a time, there was a little girl named Lily. She loved to eat gum, "
        "especially the big blue one. One day, Lily's mom asked her to help cook dinner."
    ),
    "question": "The three biggest problems of the ancient world were",
    "animal": "The little fox ran through the forest and found",
    "short": "Lily and Ben",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/zhang/projects/cs336/a1_work/out")
    ap.add_argument("--checkpoint", default=str(REPO / "model/check.pt"))
    ap.add_argument("--vocab", default=str(REPO / "bpe_tinystories/vocab_10000.json"))
    ap.add_argument("--merges", default=str(REPO / "bpe_tinystories/merge_10000.txt"))
    ap.add_argument("--special-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eos-token-id", type=int, default=0)
    ap.add_argument("--no-eos", action="store_true", help="不因 <|endoftext|> 提前停止")
    ap.add_argument("--metrics", default=None,
                    help="训练时的 metrics.jsonl，用它的 config 补上 num_heads / context_length")
    ap.add_argument("--num-heads", type=int, default=None, help="手动指定头数")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_files(args.vocab, args.merges, [args.special_token])
    model_cfg = infer_model_config(Path(args.checkpoint), args.metrics, args.num_heads)
    print("模型结构（从 checkpoint 形状反推）:", model_cfg)
    model = Transformer(**model_cfg, weights=None, device=args.device, dtype=torch.float32)
    optimizer = AdamW(model.parameters())
    iteration = load_checkpoint(args.checkpoint, model, optimizer)
    model.eval()

    for name, prompt_text in PROMPTS.items():
        prompt_ids = tokenizer.encode(prompt_text)
        # 模型 context_length 是 256，prompt + 新 token 不能超过它
        budget = min(args.max_new_tokens, model_cfg["context_length"] - len(prompt_ids))
        eos_id = None if args.no_eos else args.eos_token_id
        torch.manual_seed(args.seed)
        t0 = time.perf_counter()
        out_ids = decode(
            model,
            prompt_ids,
            budget,
            args.temperature,
            args.top_p,
            eos_id,
        )
        dt = time.perf_counter() - t0
        ids = out_ids.tolist()
        new_ids = ids[len(prompt_ids):]
        # Tokenizer.decode 内部调用 ids.tolist()，需要 tensor
        text = tokenizer.decode(torch.tensor(ids))
        continuation = tokenizer.decode(torch.tensor(new_ids))

        record = {
            "name": name,
            "checkpoint": args.checkpoint,
            "iteration": int(iteration),
            "prompt": prompt_text,
            "prompt_num_tokens": len(prompt_ids),
            "sampling": {
                "max_new_tokens": budget,
                "context_budget": model_cfg["context_length"] - len(prompt_ids),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": args.seed,
                "eos_token_id": eos_id,
            },
            "num_generated_tokens": len(new_ids),
            "generated_ids": new_ids,
            "prompt_ids": prompt_ids,
            "generated_text": continuation,
            "full_text": text,
            "seconds": dt,
            "hit_eos": args.eos_token_id in new_ids,
        }
        (out_dir / f"sample_{name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / f"sample_{name}.txt").write_text(text, encoding="utf-8")
        print(f"===== {name} ({len(new_ids)} tokens, {dt:.1f}s) =====")
        print(text)
        print()

    print(f"写入 {out_dir/'sample_story.json'} 等")


if __name__ == "__main__":
    main()
