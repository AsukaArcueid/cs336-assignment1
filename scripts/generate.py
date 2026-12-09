#!/usr/bin/env python3
"""用一个 checkpoint 生成文本，直接把结果打在终端上。

用法:
    python scripts/generate.py --checkpoint model/run_1/check_iter_9999.pt \
                               --prompt "Once upon a time" --temperature 1.0

只需要给三样东西就能跑：模型位置、prompt、temperature。其余都有默认值。

常用:
    --prompt -                 # 从标准输入读 prompt（长文本方便）
    --top-p 0.95               # 核采样阈值
    --max-new-tokens 200       # 最多生成多少 token
    --seed 42                  # 采样随机种子
    --device cpu               # 没卡时用 CPU
    --json out.json            # 顺便把完整记录（prompt/参数/token id/文本）存下来
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

try:
    import torch  # noqa: E402
except ModuleNotFoundError:  # 大概率是用了系统 python 而不是项目环境
    raise SystemExit(
        "这个脚本要用项目环境跑（系统 python 里没装 torch）。任选一种：\n"
        "  uv run python scripts/generate.py ...\n"
        "  .venv/bin/python scripts/generate.py ...\n"
        "  source .venv/bin/activate 之后再跑 python scripts/generate.py ..."
    )

from cs336_basics.bpe import Tokenizer  # noqa: E402
from cs336_basics.transformer import Transformer, AdamW, load_checkpoint, decode  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_cfg import infer_model_config  # noqa: E402

# 兜底配置：实际结构从 checkpoint 的张量形状反推（见 model_cfg.py），
# 这里只在反推不出来时兜底。
MODEL_CFG = dict(
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_layers=4,
    num_heads=16,
    d_ff=1344,
    rope_theta=10000.0,
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="用一个 checkpoint 生成文本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--checkpoint", required=True, help="模型文件位置")
    ap.add_argument("--prompt", required=True, help="输入提示词；填 - 从标准输入读")
    ap.add_argument("--temperature", type=float, default=1.0, help="温度")
    ap.add_argument("--top-p", type=float, default=0.95, help="核采样阈值")
    ap.add_argument("--max-new-tokens", type=int, default=200, help="最多生成多少 token")
    ap.add_argument("--seed", type=int, default=42, help="采样随机种子")
    ap.add_argument("--eos-token-id", type=int, default=0,
                    help="停止符 id；-1 表示不停")
    ap.add_argument("--no-eos", action="store_true", help="不因停止符提前结束")
    ap.add_argument("--vocab", default=str(REPO / "bpe_tinystories/vocab_10000.json"))
    ap.add_argument("--merges", default=str(REPO / "bpe_tinystories/merge_10000.txt"))
    ap.add_argument("--special-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", default=None, help="把完整记录写到这个文件")
    ap.add_argument("--metrics", default=None,
                    help="训练时的 metrics.jsonl，用它的 config 补上 num_heads / context_length")
    ap.add_argument("--num-heads", type=int, default=None, help="手动指定头数")
    args = ap.parse_args()

    prompt_text = sys.stdin.read() if args.prompt == "-" else args.prompt
    if not prompt_text.strip():
        raise SystemExit("prompt 是空的")

    tokenizer = Tokenizer.from_files(args.vocab, args.merges, [args.special_token])
    model_cfg = infer_model_config(Path(args.checkpoint), args.metrics, args.num_heads)
    print("模型结构（从 checkpoint 形状反推）:", model_cfg)
    model = Transformer(**model_cfg, weights=None, device=args.device,
                        dtype=torch.float32)
    optimizer = AdamW(model.parameters())
    iteration = load_checkpoint(args.checkpoint, model, optimizer)
    model.eval()

    prompt_ids = tokenizer.encode(prompt_text)
    ctx = model_cfg["context_length"]
    budget = min(args.max_new_tokens, ctx - len(prompt_ids))
    if budget <= 0:
        raise SystemExit(
            f"prompt 有 {len(prompt_ids)} 个 token，已经顶到 context_length={ctx}，"
            "没有空间生成新 token 了")
    eos_id = None if args.no_eos else args.eos_token_id

    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    out_ids = decode(model, prompt_ids, budget, args.temperature, args.top_p, eos_id)
    dt = time.perf_counter() - t0

    ids = out_ids.tolist()
    new_ids = ids[len(prompt_ids):]
    full_text = tokenizer.decode(torch.tensor(ids))
    continuation = tokenizer.decode(torch.tensor(new_ids))

    print("=" * 72)
    print(f"checkpoint : {args.checkpoint}  (iteration {int(iteration)})")
    print(f"sampling   : temperature={args.temperature}  top_p={args.top_p}  "
          f"seed={args.seed}  max_new_tokens={budget}")
    print(f"prompt     : {len(prompt_ids)} tokens | 生成 {len(new_ids)} tokens "
          f"in {dt:.1f}s")
    print("=" * 72)
    print(full_text)
    print()

    if args.json:
        Path(args.json).write_text(json.dumps({
            "checkpoint": args.checkpoint,
            "iteration": int(iteration),
            "prompt": prompt_text,
            "prompt_num_tokens": len(prompt_ids),
            "sampling": {
                "max_new_tokens": budget,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": args.seed,
                "eos_token_id": eos_id,
            },
            "num_generated_tokens": len(new_ids),
            "prompt_ids": prompt_ids,
            "generated_ids": new_ids,
            "generated_text": continuation,
            "full_text": full_text,
            "seconds": dt,
            "hit_eos": args.eos_token_id in new_ids,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"记录已写入 {args.json}")


if __name__ == "__main__":
    main()
