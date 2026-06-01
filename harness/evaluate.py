"""统一评测入口：把生成好的图片喂给 T2I-CompBench 官方打分脚本。

设计为"薄封装"——真正打分由 T2I-CompBench 仓库内脚本完成；本模块负责
按统一约定定位图片、调用对应脚本、解析产物、把分数归一化写入
    <results_dir>/<method>/<category>.json   ->  {"score": float, "n": int, ...}

⚠️ 各打分脚本的确切路径/参数会随仓库版本变化。下面 COMMANDS 里的命令模板
   需在 A100 上 clone 仓库后按实际情况核对（已用 {out_dir} 等占位符标出）。
   Phase 1 只用到 blip_vqa / clip 两种（不需要 detectron2）。

用法：
    python -m harness.evaluate --method sd15_baseline --phase1
    python -m harness.evaluate --method lmd_plus --categories color
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

from harness import common

# 命令模板：{repo}=benchmark.repo_dir, {out_dir}=含 samples/ 的目录
# 【上 A100 后核对脚本名与参数】
COMMANDS = {
    "blip_vqa": {
        "script": "BLIPvqa_eval/BLIP_vqa.py",
        "args": ["--out_dir", "{out_dir}"],
        # BLIP-VQA 通常把结果写到 {out_dir}/annotation_blip/vqa_result.json
        "result_glob": "annotation_blip/vqa_result.json",
    },
    "clip": {
        # transformers 后端(openai/clip-vit-base-patch32):openai 的 azureedge CDN 本机不可达,
        # 改用 HF 同权重等价实现(数值口径一致)。cwd 逻辑会自动设为 CLIPScore_eval/。
        "script": "CLIPScore_eval/CLIP_similarity_hf.py",
        "args": ["--outpath", "{out_dir}"],
        "result_glob": "annotation_clip/vqa_result.json",
    },
    "unidet_2d":  {"script": "UniDet_eval/2D_spatial_eval.py", "args": ["--outpath", "{out_dir}"], "result_glob": "annotation_obj_detection_2d/vqa_result.json"},
    "unidet_num": {"script": "UniDet_eval/numeracy_eval.py",   "args": ["--outpath", "{out_dir}"], "result_glob": "annotation_num/vqa_result.json"},
    "three_in_one": {"script": "3_in_1_eval/3_in_1.py",        "args": ["--outpath", "{out_dir}"], "result_glob": "annotation_3_in_1/vqa_result.json"},
}


def _parse_score(result_path) -> tuple[float, int]:
    """从 T2I-CompBench 产物里提取平均分。产物多为 [{'answer': '0.83', ...}, ...]
    或直接含 'score' 字段；这里尽量鲁棒，必要时上 A100 按实际格式微调。"""
    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "score" in data:
        return float(data["score"]), int(data.get("n", 1))
    scores = []
    for item in data if isinstance(data, list) else []:
        v = item.get("answer", item.get("score"))
        try:
            scores.append(float(v))
        except (TypeError, ValueError):
            continue
    if not scores:
        raise ValueError(f"无法从 {result_path} 解析分数，请按实际产物格式调整 _parse_score")
    return sum(scores) / len(scores), len(scores)


def evaluate_one(cfg: dict, method: str, category: str) -> dict:
    repo = common.resolve(cfg["benchmark"]["repo_dir"])
    odir = common.out_dir(cfg, method, category)
    samples = common.samples_dir(cfg, method, category)
    n_imgs = len(list(samples.glob("*.png"))) if samples.exists() else 0
    if n_imgs == 0:
        raise FileNotFoundError(f"{samples} 下没有图片，请先生成。")

    kind = cfg["evaluators"][category]["kind"]
    spec = COMMANDS[kind]
    # ⚠️ T2I-CompBench 各打分脚本都按「在自己所在目录内运行」设计：
    #   - BLIP_vqa.py 依赖 `from BLIP.train_vqa_func import VQA_main` + 其内 sys.path.append("..")
    #   - VQA_main 用相对路径读 'configs/vqa.yaml'
    #   若以仓库根为 cwd 会 ModuleNotFoundError / FileNotFoundError。
    #   故 cwd 必须设为脚本所在目录，脚本名用 basename。out_dir 已是绝对路径，不受 cwd 影响。
    script_dir = repo / os.path.dirname(spec["script"])
    script_name = os.path.basename(spec["script"])
    cmd = [sys.executable, script_name] + [a.format(out_dir=str(odir)) for a in spec["args"]]
    print(f"[eval] {method}/{category} ({kind}, {n_imgs} imgs)\n  cwd={script_dir}\n  $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(script_dir), check=True)

    score, n = _parse_score(odir / spec["result_glob"])
    rec = {"method": method, "category": category, "kind": kind, "score": score, "n": n, "n_images": n_imgs}
    rf = common.result_file(cfg, method, category)
    rf.parent.mkdir(parents=True, exist_ok=True)
    with open(rf, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print(f"  -> score={score:.4f}  写入 {rf}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="调用 T2I-CompBench 打分")
    ap.add_argument("--method", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    cats = args.categories or (cfg["benchmark"]["phase1_categories"] if args.phase1
                               else list(cfg["benchmark"]["categories"].keys()))
    for cat in cats:
        evaluate_one(cfg, args.method, cat)


if __name__ == "__main__":
    main()
