"""per-image 分数加载器：把某 method/category 的逐图分数对回 (prompt, seed_idx)。

为什么需要：`results/<m>/<c>.json` 只有标量均值；逐图分在
  data/images/<m>/<c>/annotation_blip/vqa_result.json   (BLIP-VQA 连乘后的积)
  data/images/<m>/<c>/annotation_clip/vqa_result.json   (CLIP cosine)
里。`question_id` 仅是写入顺序的下标，必须靠映射文件把它对回图片：
  BLIP : annotation1_blip/vqa_test.json   (T2I-CompBench 原生输出，含 image 路径)
  CLIP : annotation_clip/vqa_test.json    (本项目给 CLIP 脚本补的映射)
图片名形如 `<prompt>_<idx:06d>.png`，故从 basename 正则取 prompt 与 seed_idx。

⚠️ 切勿用 qid 反推 (prompt,seed)：实测 BLIP 是 seed-major（qid 0..99=seed0），
   CLIP 依赖 listdir，公式都不可靠。一律以 vqa_test.json 为权威映射、按下标 join。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from harness import common

_NAME_RE = re.compile(r"^(?P<prompt>.+)_(?P<idx>\d{6})\.png$")


def _paths(cfg: dict, method: str, category: str):
    """-> (kind, test_json_path, result_json_path)"""
    kind = cfg["evaluators"][category]["kind"]
    odir = common.out_dir(cfg, method, category)
    if kind == "blip_vqa":
        return kind, odir / "annotation1_blip" / "vqa_test.json", odir / "annotation_blip" / "vqa_result.json"
    if kind == "clip":
        return kind, odir / "annotation_clip" / "vqa_test.json", odir / "annotation_clip" / "vqa_result.json"
    raise ValueError(f"per-image 加载暂不支持 kind={kind}（仅 blip_vqa / clip）")


def _parse_name(image_field: str):
    base = str(image_field).rsplit("/", 1)[-1]   # 兼容存全路径或仅文件名
    m = _NAME_RE.match(base)
    if not m:
        raise ValueError(f"无法从图片名解析 (prompt,seed)：{base}")
    return m.group("prompt"), int(m.group("idx"))


def load_perimage(cfg: dict, method: str, category: str) -> list[dict]:
    """返回 [{"prompt","seed_idx","score","qid"}]，按 vqa_test.json 顺序。"""
    kind, test_path, result_path = _paths(cfg, method, category)
    if not test_path.exists() or not result_path.exists():
        raise FileNotFoundError(
            f"{method}/{category}: 缺 per-image 产物\n  映射 {test_path}\n  分数 {result_path}\n"
            f"  → 先跑步骤0重评（python -m harness.evaluate --method {method} --categories {category}）"
        )
    with open(test_path, encoding="utf-8") as f:
        test = json.load(f)
    with open(result_path, encoding="utf-8") as f:
        result = json.load(f)
    if len(test) != len(result):
        raise ValueError(f"{method}/{category}: 映射({len(test)}) 与 分数({len(result)}) 长度不一致")
    rows = []
    for i, (t, r) in enumerate(zip(test, result)):
        prompt, seed_idx = _parse_name(t["image"])
        val = r.get("answer", r.get("score"))
        rows.append({"prompt": prompt, "seed_idx": seed_idx, "score": float(val), "qid": i})
    return rows


def per_prompt_mean(rows: list[dict]) -> dict[str, float]:
    """{prompt: 跨 seed 的均值}。"""
    agg: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        agg[r["prompt"]].append(r["score"])
    return {p: sum(v) / len(v) for p, v in agg.items()}


def per_prompt_scores(rows: list[dict]) -> dict[str, list[float]]:
    """{prompt: [各 seed 的分数]}（保留 seed 维度，给方差用）。"""
    agg: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        agg[r["prompt"]].append(r["score"])
    return dict(agg)


def subset_prompts(cfg: dict, category: str, n: int) -> list[str]:
    """data/prompts/<cat>.txt 的前 n 条（生成类消融子集对齐用，保持文件顺序）。"""
    prompts = common.read_prompts(common.prompts_file(cfg, category))
    return prompts[:n]
