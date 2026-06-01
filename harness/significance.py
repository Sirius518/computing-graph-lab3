"""消融 B：排序显著性 + 种子方差,给三方排序加统计置信。

主表 lmd_plus(0.454) > sd15(0.368) > rpg(0.268) 现为点估计。本脚本用 per-image
分数做两件事:
  1) 种子方差:每条 prompt 跨 4 个 seed 的 std,再 across-prompt 平均,衡量生成可重复性
     (独立样本只来自 4 个 seed —— annotation1~8_blip 是同图的 8 个名词短语槽,不是样本)。
  2) 配对检验:基于 per-prompt 均值,同 prompt 配对,对相邻排序对做
     Wilcoxon signed-rank(p 值)+ paired bootstrap(mean-diff 95% CI)。

口径:BLIP(color/shape/texture)同量纲可合并配对;non_spatial(CLIP)单列。

用法(compbench env,有 numpy/scipy):
    python -m harness.significance --phase1
输出:results/analysis/significance.{md,csv}
"""
from __future__ import annotations

import argparse
import csv
import math

import numpy as np

from harness import common, perimage


def wilcoxon_p(d: np.ndarray) -> float:
    """Wilcoxon 符号秩两侧 p(正态近似 + 并列秩校正 + 连续性校正)。

    不依赖 scipy:大样本(n>=~20,本项目每对 ≥100)正态近似与 scipy 默认实现一致。
    """
    d = d[d != 0]
    n = len(d)
    if n < 1:
        return float("nan")
    absd = np.abs(d)
    order = np.argsort(absd, kind="mergesort")
    absd_s = absd[order]
    signs_s = np.sign(d)[order]
    ranks = np.empty(n)
    i = 0
    while i < n:  # 并列取平均秩
        j = i
        while j < n and absd_s[j] == absd_s[i]:
            j += 1
        ranks[i:j] = (i + j + 1) / 2.0
        i = j
    w_plus = ranks[signs_s > 0].sum()
    mean = n * (n + 1) / 4.0
    _, counts = np.unique(absd_s, return_counts=True)
    tie = float((counts ** 3 - counts).sum())
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    if var <= 0:
        return float("nan")
    z = max(abs(w_plus - mean) - 0.5, 0.0) / math.sqrt(var)  # 连续性校正
    return float(math.erfc(z / math.sqrt(2)))               # = 2*(1-Φ(z))

METHODS = ["sd15_baseline", "lmd_plus", "rpg"]
BLIP_CATS = ["color", "shape", "texture"]
PAIRS = [("lmd_plus", "sd15_baseline"), ("sd15_baseline", "rpg"), ("lmd_plus", "rpg")]
BOOT_N = 10000
RNG = np.random.default_rng(1234)


def seed_var(rows: list[dict]) -> tuple[float, float]:
    """返回 (within-prompt seed std 的均值, per-(prompt,seed) 全量 std)。"""
    pps = perimage.per_prompt_scores(rows)
    within = [float(np.std(v, ddof=1)) for v in pps.values() if len(v) >= 2]
    allv = [s for v in pps.values() for s in v]
    within_mean = float(np.mean(within)) if within else float("nan")
    overall = float(np.std(allv, ddof=1)) if len(allv) >= 2 else float("nan")
    return within_mean, overall


def paired(a_means: dict[str, float], b_means: dict[str, float]):
    """按 prompt 对齐,返回 (n, mean_diff, ci_lo, ci_hi, wilcoxon_p)。diff = a - b。"""
    keys = sorted(set(a_means) & set(b_means))
    if len(keys) < 2:
        return len(keys), float("nan"), float("nan"), float("nan"), float("nan")
    d = np.array([a_means[k] - b_means[k] for k in keys])
    mean_diff = float(d.mean())
    # paired bootstrap:重采样 prompt 对
    idx = RNG.integers(0, len(d), size=(BOOT_N, len(d)))
    boot = d[idx].mean(axis=1)
    ci_lo, ci_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    p = float("nan") if np.allclose(d, 0) else wilcoxon_p(d)
    return len(keys), mean_diff, ci_lo, ci_hi, p


def main() -> None:
    ap = argparse.ArgumentParser(description="排序显著性 + 种子方差")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--subset", type=int, default=None,
                    help="只取每类前 N 条 prompt(与生成类消融子集对齐)")
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    cats = BLIP_CATS + ["non_spatial"]

    subset_sets = None
    if args.subset:
        subset_sets = {c: set(common.read_prompts(common.prompts_file(cfg, c))[:args.subset]) for c in cats}

    # means[(method,cat)] = {prompt: mean}; rowsd[(method,cat)] = rows
    means: dict[tuple, dict[str, float]] = {}
    sv: dict[tuple, tuple[float, float]] = {}
    for m in METHODS:
        for cat in cats:
            try:
                rows = perimage.load_perimage(cfg, m, cat)
            except FileNotFoundError as e:
                print(f"[skip] {m}/{cat}: {e}")
                continue
            if subset_sets is not None:
                rows = [r for r in rows if r["prompt"] in subset_sets[cat]]
            means[(m, cat)] = perimage.per_prompt_mean(rows)
            sv[(m, cat)] = seed_var(rows)

    lines: list[str] = ["# 排序显著性 + 种子方差(消融 B)\n"]
    csv_rows: list[list] = [["section", "scope", "a", "b", "n_pairs",
                             "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p"]]

    # ---- 种子方差表 ----
    lines.append("## 种子方差(生成可重复性)\n")
    lines.append("| method | " + " | ".join(cats) + " |")
    lines.append("|" + "---|" * (len(cats) + 1))
    for m in METHODS:
        cells = []
        for cat in cats:
            wm, _ = sv.get((m, cat), (float("nan"), float("nan")))
            cells.append(f"{wm:.4f}" if wm == wm else "—")  # noqa: PLR0124
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("\n(数值=每条 prompt 跨 4 seed 的 std 再 across-prompt 平均;越小越稳)\n")

    # ---- 配对检验:逐类 ----
    def emit_pairs(scope: str, get_means):
        lines.append(f"\n### {scope}\n")
        lines.append("| 对比 (a vs b) | n | mean Δ(a−b) | 95% CI | Wilcoxon p | 显著? |")
        lines.append("|---|---|---|---|---|---|")
        for a, b in PAIRS:
            am, bm = get_means(a), get_means(b)
            if am is None or bm is None:
                continue
            n, md, lo, hi, p = paired(am, bm)
            has_p = p == p  # NaN 检测  # noqa: PLR0124
            p_cell = f"{p:.2e}" if has_p else "n/a"
            sig = ("✓" if p < 0.05 else "—") if has_p else "n/a"
            lines.append(f"| {a} vs {b} | {n} | {md:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p_cell} | {sig} |")
            csv_rows.append([scope.split()[0], scope, a, b, n,
                             f"{md:.4f}", f"{lo:.4f}", f"{hi:.4f}",
                             (f"{p:.3e}" if has_p else "")])

    lines.append("## 配对检验(per-prompt 均值,同 prompt 配对)\n")
    # BLIP 三类合并
    def blip_pool_means(method):
        out = {}
        for cat in BLIP_CATS:
            mm = means.get((method, cat))
            if mm is None:
                return None
            for k, v in mm.items():
                out[f"{cat}::{k}"] = v  # 加类前缀防跨类同名 prompt 撞键
        return out
    emit_pairs("BLIP-pooled (color+shape+texture)", blip_pool_means)
    # 逐类
    for cat in cats:
        emit_pairs(f"{cat}", lambda method, _c=cat: means.get((method, _c)))

    md = "\n".join(lines) + "\n"
    out_dir = common.resolve(cfg["paths"]["results_dir"]) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "significance.md").write_text(md, encoding="utf-8")
    with open(out_dir / "significance.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    print(md)
    print(f"已写入 {out_dir/'significance.md'} 和 .csv")


if __name__ == "__main__":
    main()
