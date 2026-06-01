"""消融 A：按 prompt 复杂度分层,看"复杂组合机制是否只在简单 prompt 上吃亏"。

核心论点 "更复杂≠更好" 若是 regime-dependent,则 RPG 相对 baseline 的赤字应随
prompt 复杂度上升而收窄(RPG 本为复杂长 prompt 设计)。本脚本把三方现有 per-image
分数按复杂度分桶重切,量化这个趋势。

复杂度度量:默认用 spaCy 名词短语数(noun_chunks)——与 BLIP-VQA 评测口径同源
(它也按名词短语逐个提问再连乘)。spaCy 不可用时回退到规则(数 " and "/逗号/词数)。
分桶:np<=2 / np==3 / np>=4。

口径注意:BLIP(color/shape/texture,0-1 连乘积)与 CLIP(non_spatial,~0.2-0.35
cosine)量纲不同,不混合平均——BLIP 三类合并出主表,non_spatial 单列。

用法(compbench env,有 spaCy/scipy):
    python -m harness.stratify --phase1
    python -m harness.stratify --phase1 --no-spacy   # 强制规则版
输出:results/analysis/stratification.{md,csv}
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict

from harness import common, perimage

METHODS = ["sd15_baseline", "lmd_plus", "rpg"]
BLIP_CATS = ["color", "shape", "texture"]


def _load_nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception as e:  # noqa: BLE001
        print(f"[warn] spaCy 不可用({e}),回退规则版复杂度")
        return None


def n_phrases(prompt: str, nlp) -> int:
    """名词短语数:spaCy noun_chunks;无 spaCy 时用 " and " + 逗号 粗估。"""
    if nlp is not None:
        return len(list(nlp(prompt).noun_chunks))
    # 规则回退:连接词/逗号分隔的成分数(下界估计)
    parts = re.split(r"\s+and\s+|,", prompt)
    return len([p for p in parts if p.strip()])


def bucket_of(np: int) -> str:
    return "np2" if np <= 2 else ("np3" if np == 3 else "np4+")


BUCKETS = ["np2", "np3", "np4+"]


def main() -> None:
    ap = argparse.ArgumentParser(description="按 prompt 复杂度分层重切分数")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--no-spacy", action="store_true")
    ap.add_argument("--subset", type=int, default=None,
                    help="只取每类前 N 条 prompt(与生成类消融子集对齐时用)")
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    nlp = None if args.no_spacy else _load_nlp()

    # prompt -> 复杂度桶(对每类的 prompt 文本算一次)
    prompt_bucket: dict[str, str] = {}
    prompt_np: dict[str, int] = {}
    for cat in BLIP_CATS + ["non_spatial"]:
        prompts = common.read_prompts(common.prompts_file(cfg, cat))
        if args.subset:
            prompts = prompts[:args.subset]
        for p in prompts:
            np = n_phrases(p, nlp)
            prompt_np[p] = np
            prompt_bucket[p] = bucket_of(np)

    # 收集 per-method 的 per-prompt 均值
    # blip_pool[method][bucket] = [score,...](color+shape+texture 合并)
    blip_pool: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in METHODS}
    # per_cat[(method,cat)][bucket] = [score,...]
    per_cat: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ns_pool: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in METHODS}

    subset_sets = None
    if args.subset:
        subset_sets = {c: set(common.read_prompts(common.prompts_file(cfg, c))[:args.subset])
                       for c in BLIP_CATS + ["non_spatial"]}

    for m in METHODS:
        for cat in BLIP_CATS + ["non_spatial"]:
            try:
                rows = perimage.load_perimage(cfg, m, cat)
            except FileNotFoundError as e:
                print(f"[skip] {m}/{cat}: {e}")
                continue
            pp = perimage.per_prompt_mean(rows)
            for prompt, score in pp.items():
                if subset_sets is not None and prompt not in subset_sets[cat]:
                    continue
                b = prompt_bucket.get(prompt, bucket_of(n_phrases(prompt, nlp)))
                if cat == "non_spatial":
                    ns_pool[m][b].append(score)
                else:
                    blip_pool[m][b].append(score)
                    per_cat[(m, cat)][b].append(score)

    # ---- 组装输出 ----
    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    def fmt(v):
        return f"{v:.4f}" if v is not None else "—"

    lines: list[str] = []
    csv_rows: list[list] = [["scope", "method", "bucket", "n_prompts", "mean_score", "delta_vs_sd15"]]

    def emit_block(title: str, pool: dict[str, dict[str, list[float]]], scope: str):
        lines.append(f"\n### {title}\n")
        # 桶计数(以 sd15 为准)
        cnts = {b: len(pool["sd15_baseline"].get(b, [])) for b in BUCKETS}
        lines.append("桶规模(prompt 数): " + ", ".join(f"{b}={cnts[b]}" for b in BUCKETS))
        header = "| method | " + " | ".join(BUCKETS) + " |"
        sep = "|" + "---|" * (len(BUCKETS) + 1)
        lines.append(header)
        lines.append(sep)
        base = {b: mean(pool["sd15_baseline"].get(b, [])) for b in BUCKETS}
        for m in METHODS:
            cells = []
            for b in BUCKETS:
                mv = mean(pool[m].get(b, []))
                cells.append(fmt(mv))
                d = (mv - base[b]) if (mv is not None and base[b] is not None) else None
                csv_rows.append([scope, m, b, len(pool[m].get(b, [])), fmt(mv), fmt(d)])
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        # Δ vs sd15 行(看赤字随复杂度变化)
        lines.append("")
        lines.append("Δ vs sd15_baseline(正=优于基线):")
        lines.append(header)
        lines.append(sep)
        for m in ["lmd_plus", "rpg"]:
            cells = []
            for b in BUCKETS:
                mv = mean(pool[m].get(b, []))
                d = (mv - base[b]) if (mv is not None and base[b] is not None) else None
                cells.append(f"{d:+.4f}" if d is not None else "—")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines.append("# 难度分层分析(消融 A)\n")
    lines.append(f"复杂度度量: {'spaCy noun_chunks' if nlp else '规则(and/逗号/词数)'};桶: np2 / np3 / np4+")
    emit_block("BLIP 属性绑定(color+shape+texture 合并,0-1 连乘积)", blip_pool, "blip_pooled")
    for cat in BLIP_CATS:
        pc = {m: per_cat[(m, cat)] for m in METHODS}
        emit_block(f"分类细分 — {cat}", pc, f"blip_{cat}")
    emit_block("非空间关系(non_spatial,CLIP cosine)", ns_pool, "non_spatial")

    md = "\n".join(lines) + "\n"
    out_dir = common.resolve(cfg["paths"]["results_dir"]) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stratification.md").write_text(md, encoding="utf-8")
    with open(out_dir / "stratification.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(csv_rows)
    print(md)
    print(f"已写入 {out_dir/'stratification.md'} 和 .csv")


if __name__ == "__main__":
    main()
