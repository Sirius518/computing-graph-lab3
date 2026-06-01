"""汇总 results/<method>/<category>.json，输出对比表（Markdown + CSV）。

用法：
    python -m harness.aggregate
    python -m harness.aggregate --phase1
"""
from __future__ import annotations

import argparse
import csv
import json

from harness import common


def collect(cfg: dict) -> dict[str, dict[str, float]]:
    """-> {method: {category: score}}"""
    results_dir = common.resolve(cfg["paths"]["results_dir"])
    table: dict[str, dict[str, float]] = {}
    for rf in results_dir.glob("*/*.json"):
        with open(rf, "r", encoding="utf-8") as f:
            rec = json.load(f)
        table.setdefault(rec["method"], {})[rec["category"]] = rec["score"]
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description="汇总分数表")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    args = ap.parse_args()
    cfg = common.load_config(args.config)

    cats = (cfg["benchmark"]["phase1_categories"] if args.phase1
            else list(cfg["benchmark"]["categories"].keys()))
    methods = [m["name"] for m in cfg["methods"]]
    table = collect(cfg)

    # ---- Markdown ----
    header = "| method | " + " | ".join(cats) + " | avg |"
    sep = "|" + "---|" * (len(cats) + 2)
    lines = [header, sep]
    for m in methods:
        row = table.get(m, {})
        vals = [row.get(c) for c in cats]
        present = [v for v in vals if v is not None]
        cells = [f"{v:.4f}" if v is not None else "—" for v in vals]
        avg = f"{sum(present)/len(present):.4f}" if present else "—"
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {avg} |")
    md = "\n".join(lines)
    print(md)

    out_md = common.resolve(cfg["paths"]["results_dir"]) / "summary.md"
    out_csv = common.resolve(cfg["paths"]["results_dir"]) / "summary.csv"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md + "\n", encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + cats + ["avg"])
        for m in methods:
            row = table.get(m, {})
            vals = [row.get(c) for c in cats]
            present = [v for v in vals if v is not None]
            avg = sum(present) / len(present) if present else ""
            w.writerow([m] + [("" if v is None else v) for v in vals] + [avg])
    print(f"\n已写入 {out_md} 和 {out_csv}")


if __name__ == "__main__":
    main()
