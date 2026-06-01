"""消融 D:RPG base_ratio 扫描出图。

base_ratio 是 RPG 区域扩散里"整图 caption 主导 ↔ 分区主导"的旋钮(主 rpg 用 0.5)。
本脚本在固定子集(每类前 N 条)上,把 base_ratio∈{0.0,0.3,0.5,0.7,0.9} 的 RPG 平均分
画成曲线(0.5 点直接复用主 rpg 结果,同子集对齐),并叠加 sd15/lmd_plus 基准线,
回答:有没有某个 base_ratio 能把 RPG 救到 baseline 以上?伤害是否来自区域扩散过度主导?

依赖 per-image 加载器(各 base_ratio 变体需先评测)。matplotlib 缺失时仍出 CSV。
用法(compbench/sd15 env):python -m harness.plot_base_ratio [--subset 30]
输出:results/analysis/base_ratio_curve.png + base_ratio_scan.csv
"""
from __future__ import annotations

import argparse
import csv

from harness import common, perimage

RATIO_METHOD = {0.0: "rpg_br00", 0.3: "rpg_br03", 0.5: "rpg", 0.7: "rpg_br07", 0.9: "rpg_br09"}
RATIOS = sorted(RATIO_METHOD)
BLIP = ["color", "shape", "texture"]
CATS = BLIP + ["non_spatial"]


def subset_mean(cfg, method, cat, subset) -> tuple[float | None, int]:
    """method/cat 在 subset 上的 per-prompt 均值的均值。缺产物返回 (None,0)。"""
    try:
        rows = perimage.load_perimage(cfg, method, cat)
    except FileNotFoundError:
        return None, 0
    rows = [r for r in rows if r["prompt"] in subset]
    if not rows:
        return None, 0
    pp = perimage.per_prompt_mean(rows)
    return sum(pp.values()) / len(pp), len(pp)


def blip_pooled_mean(cfg, method, subsets) -> float | None:
    """BLIP 三类在各自 subset 上 per-prompt 均值合并后的总均值(同量纲)。"""
    vals = []
    for cat in BLIP:
        try:
            rows = perimage.load_perimage(cfg, method, cat)
        except FileNotFoundError:
            return None
        rows = [r for r in rows if r["prompt"] in subsets[cat]]
        vals += list(perimage.per_prompt_mean(rows).values())
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser(description="RPG base_ratio 扫描出图")
    ap.add_argument("--config", default=None)
    ap.add_argument("--subset", type=int, default=30)
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    subsets = {c: set(perimage.subset_prompts(cfg, c, args.subset)) for c in CATS}

    # ---- 收集曲线数据 ----
    rows_csv = [["base_ratio", "method", "scope", "mean_score", "n_prompts"]]
    blip_curve: dict[float, float] = {}
    per_cat_curve: dict[str, dict[float, float]] = {c: {} for c in CATS}
    for ratio in RATIOS:
        m = RATIO_METHOD[ratio]
        bp = blip_pooled_mean(cfg, m, subsets)
        if bp is not None:
            blip_curve[ratio] = bp
            rows_csv.append([ratio, m, "blip_pooled", f"{bp:.4f}", 3 * args.subset])
        for cat in CATS:
            mv, n = subset_mean(cfg, m, cat, subsets[cat])
            if mv is not None:
                per_cat_curve[cat][ratio] = mv
                rows_csv.append([ratio, m, cat, f"{mv:.4f}", n])

    # 基准线(同子集)
    base = {}
    for ref in ["sd15_baseline", "lmd_plus"]:
        base[ref] = blip_pooled_mean(cfg, ref, subsets)
        if base[ref] is not None:
            rows_csv.append(["-", ref, "blip_pooled(baseline)", f"{base[ref]:.4f}", 3 * args.subset])

    out_dir = common.resolve(cfg["paths"]["results_dir"]) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "base_ratio_scan.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows_csv)

    # ---- 文本摘要 ----
    print("base_ratio 扫描(BLIP-pooled, 前%d条子集):" % args.subset)
    for r in RATIOS:
        tag = " <- 主rpg" if r == 0.5 else ""
        v = blip_curve.get(r)
        print(f"  base_ratio={r}: {('%.4f' % v) if v is not None else '(缺)'}{tag}")
    for ref, v in base.items():
        if v is not None:
            print(f"  [基准] {ref}: {v:.4f}")
    best = max((v, r) for r, v in blip_curve.items()) if blip_curve else None
    if best and base.get("sd15_baseline") is not None:
        bv, br = best
        verdict = "可救到baseline以上" if bv > base["sd15_baseline"] else "仍全程低于baseline"
        print(f"  => 最佳 base_ratio={br}(BLIP {bv:.4f}),{verdict}")

    # ---- 画图(matplotlib 可选)----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[warn] matplotlib 不可用({e}),仅出 CSV")
        print(f"已写入 {out_dir/'base_ratio_scan.csv'}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"color": "tab:blue", "shape": "tab:green", "texture": "tab:orange"}
    for cat in BLIP:
        xs = [r for r in RATIOS if r in per_cat_curve[cat]]
        ys = [per_cat_curve[cat][r] for r in xs]
        if xs:
            ax1.plot(xs, ys, "o-", color=colors[cat], alpha=0.55, label=cat)
    xs = [r for r in RATIOS if r in blip_curve]
    if xs:
        ax1.plot(xs, [blip_curve[r] for r in xs], "s-", color="black", lw=2.4, label="BLIP mean")
    if base.get("sd15_baseline") is not None:
        ax1.axhline(base["sd15_baseline"], ls="--", color="red", label="sd15 baseline")
    if base.get("lmd_plus") is not None:
        ax1.axhline(base["lmd_plus"], ls=":", color="purple", label="lmd_plus")
    ax1.axvline(0.5, ls=":", color="gray", alpha=0.6)
    ax1.set_xlabel("base_ratio (整图主导 →)")
    ax1.set_ylabel("BLIP-VQA 分数")
    ax1.set_title("RPG base_ratio 扫描(属性绑定, 前%d条/类)" % args.subset)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    xs = [r for r in RATIOS if r in per_cat_curve["non_spatial"]]
    if xs:
        ax2.plot(xs, [per_cat_curve["non_spatial"][r] for r in xs], "d-", color="tab:brown", label="rpg non_spatial")
    sd_ns, _ = subset_mean(cfg, "sd15_baseline", "non_spatial", subsets["non_spatial"])
    if sd_ns is not None:
        ax2.axhline(sd_ns, ls="--", color="red", label="sd15 baseline")
    ax2.axvline(0.5, ls=":", color="gray", alpha=0.6)
    ax2.set_xlabel("base_ratio")
    ax2.set_ylabel("CLIP cosine")
    ax2.set_title("non_spatial(关系)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "base_ratio_curve.png", dpi=130)
    print(f"已写入 {out_dir/'base_ratio_curve.png'} 和 base_ratio_scan.csv")


if __name__ == "__main__":
    main()
