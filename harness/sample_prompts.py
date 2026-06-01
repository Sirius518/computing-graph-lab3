"""从 T2I-CompBench 数据集为每个子类抽样固定大小的 prompt 子集。

- 真实模式：读取 benchmark.dataset_dir 下各子类 txt，确定性抽样 N 条。
- --dry-run：若数据集文件不存在，则用合成的占位 prompt 走通整条逻辑，
  以便在没有数据/没有 GPU 的机器（如本机 Mac）上先验证管线。

用法：
    python -m harness.sample_prompts            # 真实抽样
    python -m harness.sample_prompts --dry-run  # 占位数据冒烟测试
    python -m harness.sample_prompts --phase1   # 只抽 Phase 1 的子类
"""
from __future__ import annotations

import argparse
import random

from harness import common

# dry-run 用的占位 prompt（仅为验证管线，不用于真实实验）
_DUMMY = {
    "color":       ["a red car and a blue bench", "a green apple and a yellow banana"],
    "shape":       ["a round clock and a square window", "a triangular sign and an oval mirror"],
    "texture":     ["a wooden table and a metallic spoon", "a fluffy pillow and a glass cup"],
    "non_spatial": ["a cat chasing a mouse", "a person riding a horse"],
    "spatial":     ["a book on the left of a lamp", "a dog below a kite"],
    "numeracy":    ["three cats and two dogs", "four red balloons"],
    "complex":     ["a tall wooden chair next to a small round red rug on a tiled floor"],
}


def _categories(cfg: dict, phase1_only: bool) -> list[str]:
    if phase1_only:
        return list(cfg["benchmark"]["phase1_categories"])
    return list(cfg["benchmark"]["categories"].keys())


def sample(cfg: dict, phase1_only: bool, dry_run: bool, limit: int | None = None) -> None:
    bm = cfg["benchmark"]
    n = int(limit) if limit else int(bm["sample_per_category"])  # --limit 仅用于冒烟/调试,不改 config 钉死变量
    rng = random.Random(int(bm.get("sample_seed", 0)))
    dataset_dir = common.resolve(bm["dataset_dir"])
    out_dir = common.resolve(cfg["paths"]["prompts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for cat in _categories(cfg, phase1_only):
        src = dataset_dir / bm["categories"][cat]
        if src.exists():
            prompts = common.read_prompts(src)
            picked = rng.sample(prompts, min(n, len(prompts)))
            origin = f"{src}（共 {len(prompts)} 条）"
        elif dry_run:
            base = _DUMMY.get(cat, [f"a {cat} test prompt"])
            picked = [base[i % len(base)] for i in range(min(n, 8))]
            origin = "DUMMY 占位数据"
        else:
            raise FileNotFoundError(
                f"找不到数据集文件 {src}。请先在 A100 上 clone T2I-CompBench，"
                f"并核对 config.yaml 里 benchmark.categories 的文件名；"
                f"或用 --dry-run 跑占位测试。"
            )
        dst = out_dir / f"{cat}.txt"
        with open(dst, "w", encoding="utf-8") as f:
            f.write("\n".join(picked) + "\n")
        print(f"[{cat:12s}] 抽样 {len(picked):4d} 条  <-  {origin}  ->  {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description="抽样 T2I-CompBench prompt 子集")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true", help="只抽 Phase 1 子类")
    ap.add_argument("--dry-run", action="store_true", help="数据缺失时用占位 prompt")
    ap.add_argument("--limit", type=int, default=None, help="覆盖每类抽样条数(冒烟/调试用,不改 config)")
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    sample(cfg, phase1_only=args.phase1, dry_run=args.dry_run, limit=args.limit)
    print("完成。子集写入：", common.resolve(cfg["paths"]["prompts_dir"]))


if __name__ == "__main__":
    main()
