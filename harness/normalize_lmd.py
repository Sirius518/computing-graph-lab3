"""把 LMD+ 的输出图归一化进统一布局,供 evaluate_parallel 同口径打分。

LMD+ stage2 产物:
    <lmd_repo>/img_generations/img_generations_template<tmpl>_lmd_plus_compbench_<cat><suffix>/run0/{ind}/img_{r}.png
归一化到:
    data/images/lmd_plus/<cat>/samples/<data/prompts/<cat>.txt 第 ind 行>_<r:06d>.png
(命名与 sd15_baseline 完全一致,r=repeat_ind=种子序号 0..repeats-1)

用法:
    python -m harness.normalize_lmd --category color --repeats 4 [--limit 5]
    python -m harness.normalize_lmd --phase1 --repeats 4        # 一次归一化全部 phase1 类
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

from harness import common


def normalize_one(cfg: dict, category: str, repeats: int, limit: int,
                  method_name: str = "lmd_plus", save_suffix: str = "") -> int:
    # prompts(与生成同源同顺序;limit>0 取前 N 条,与生成时 COMPBENCH_LIMIT 对齐)
    prompts = common.read_prompts(common.prompts_file(cfg, category))
    if limit > 0:
        prompts = prompts[:limit]

    # 定位 LMD 仓库的输出目录。消融时多个 save_suffix 的目录并存(主 lmdfull / 弱 weak8b),
    # 用 save_suffix 精确 glob 避免 matches[-1] 选错;默认(无 suffix)保持原行为。
    lmd_repo = next(m["repo_dir"] for m in cfg["methods"] if m["name"] == method_name)
    lmd_dir = common.resolve(lmd_repo)
    if save_suffix:
        pattern = str(lmd_dir / "img_generations" / f"*compbench_{category}_{save_suffix}*" / "run0")
    else:
        pattern = str(lmd_dir / "img_generations" / f"*lmd_plus_compbench_{category}*" / "run0")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"找不到 LMD+ 输出目录: {pattern}(先跑 stage2 generate.py)")
    src_root = matches[-1]  # 最新一个

    dst = common.samples_dir(cfg, method_name, category)
    dst.mkdir(parents=True, exist_ok=True)

    n, missing = 0, 0
    for ind, prompt in enumerate(prompts):
        for r in range(repeats):
            src = os.path.join(src_root, str(ind), f"img_{r}.png")
            if not os.path.exists(src):
                missing += 1
                continue
            shutil.copy(src, dst / common.image_name(prompt, r))
            n += 1
    print(f"[{category}] 归一化 {n} 张 -> {dst}" + (f"  (缺 {missing} 张)" if missing else ""))
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="LMD+ 输出图归一化")
    ap.add_argument("--config", default=None)
    ap.add_argument("--category", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--method-name", default="lmd_plus",
                    help="输出到 data/images/<method-name>/(消融用新名隔离)")
    ap.add_argument("--save-suffix", default="",
                    help="按 stage2 的 --save-suffix 精确定位输出目录(消融多变体并存时必填)")
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    cats = [args.category] if args.category else (
        cfg["benchmark"]["phase1_categories"] if args.phase1
        else list(cfg["benchmark"]["categories"].keys()))
    total = 0
    for cat in cats:
        total += normalize_one(cfg, cat, args.repeats, args.limit, args.method_name, args.save_suffix)
    print(f"完成,共 {total} 张。")


if __name__ == "__main__":
    main()
