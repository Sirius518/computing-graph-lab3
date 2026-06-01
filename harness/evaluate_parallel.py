"""图片分片 + 多卡并行评测。

把每个 category 的图片均匀分成 N 片(--shards),所有 (category, shard) 任务丢进一个
任务池,按 --gpus 指定的卡动态调度(每卡一个 slot,空了就领下一个任务,始终满载),
最后把每个 category 的各片结果合并成一个分数。

数值等价性:BLIP-VQA / CLIP 的分数都是 per-image 分的平均,所以"分片各自平均再按
图数加权合并" == "整类一次性平均",分数精确一致(分片只改并行方式,不改口径)。

⚠️ 局限:BLIP_vqa.py 每个 out_dir 会重载模型(且内部对 8 个名词短语各加载一次),
分片会让 BLIP 的模型加载次数随分片数增加。所以纯分片对 BLIP 的提速有限,主要价值是
消除"按 category 分卡"的尾部空转、让多卡满载(对 Phase 2 多方法×多类评测收益最大)。
要让分片对 BLIP 也显著提速,需配合"模型加载 8→1"改造。

用法:
  python -m harness.evaluate_parallel --method sd15_baseline --phase1 --gpus 0 1 --shards 2
评测环境变量(同 evaluate):HF_HOME / TORCH_HOME / TRANSFORMERS_OFFLINE=1 / HF_HUB_OFFLINE=1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict

from harness import common
from harness.evaluate import COMMANDS


def make_shards(samples_dir, out_dir, shards: int):
    """把 samples 的图按跨步均匀分 shards 片,各片建 _shardk/samples/ 软链。返回片目录列表。"""
    imgs = sorted(samples_dir.glob("*.png"))
    dirs = []
    for k in range(shards):
        sub = imgs[k::shards]            # 跨步切片,均匀
        if not sub:
            continue
        sdir = out_dir / f"_shard{k}"
        if sdir.exists():
            shutil.rmtree(sdir)
        (sdir / "samples").mkdir(parents=True)
        for img in sub:
            (sdir / "samples" / img.name).symlink_to(img.resolve())
        dirs.append(sdir)
    return dirs


def build_cmd(cfg, category, shard_dir):
    """构造对一个 shard 目录跑打分脚本的命令 + cwd(脚本内有相对 import,须在其目录跑)。"""
    repo = common.resolve(cfg["benchmark"]["repo_dir"])
    spec = COMMANDS[cfg["evaluators"][category]["kind"]]
    script_dir = repo / os.path.dirname(spec["script"])
    script_name = os.path.basename(spec["script"])
    cmd = [sys.executable, script_name] + [a.format(out_dir=str(shard_dir)) for a in spec["args"]]
    return cmd, script_dir


def merge(cfg, method, category, shard_dirs):
    """合并各片的 per-image 分,求总平均,写 results/<method>/<category>.json。返回 (score, n)。"""
    kind = cfg["evaluators"][category]["kind"]
    spec = COMMANDS[kind]
    scores = []
    for sdir in shard_dirs:
        with open(sdir / spec["result_glob"], "r", encoding="utf-8") as f:
            for item in json.load(f):
                try:
                    scores.append(float(item.get("answer", item.get("score"))))
                except (TypeError, ValueError):
                    pass
    score = sum(scores) / len(scores)
    rec = {"method": method, "category": category, "kind": kind,
           "score": score, "n": len(scores), "n_images": len(scores)}
    rf = common.result_file(cfg, method, category)
    rf.parent.mkdir(parents=True, exist_ok=True)
    with open(rf, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return score, len(scores)


def main():
    ap = argparse.ArgumentParser(description="图片分片 + 多卡并行评测")
    ap.add_argument("--method", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--gpus", nargs="*", type=int, default=[0])
    ap.add_argument("--shards", type=int, default=2)
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    cats = args.categories or (cfg["benchmark"]["phase1_categories"] if args.phase1
                               else list(cfg["benchmark"]["categories"].keys()))

    # ---- 建分片任务 ----
    tasks = []                       # [(category, shard_dir), ...]
    cat_shards = defaultdict(list)
    for cat in cats:
        samples = common.samples_dir(cfg, args.method, cat)
        if not samples.exists() or not list(samples.glob("*.png")):
            print(f"[skip] {cat}: 无图片")
            continue
        odir = common.out_dir(cfg, args.method, cat)
        for sdir in make_shards(samples, odir, args.shards):
            tasks.append((cat, sdir))
            cat_shards[cat].append(sdir)
    print(f"[plan] {len(tasks)} 个分片任务 -> GPUs {args.gpus} (shards={args.shards})")

    # ---- 任务池调度:每卡一个 slot,始终满载 ----
    pending = list(tasks)
    running = {}                     # gpu -> (Popen, filehandle, label)
    free = list(args.gpus)
    while pending or running:
        while free and pending:
            gpu = free.pop()
            cat, sdir = pending.pop(0)
            cmd, cwd = build_cmd(cfg, cat, sdir)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            fh = open(sdir.parent / f"_log_{cat}_{sdir.name}.log", "w")
            p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[gpu] = (p, fh, f"{cat}/{sdir.name}")
            print(f"[launch] {cat}/{sdir.name} -> GPU{gpu}")
        time.sleep(2)
        for gpu in list(running):
            p, fh, label = running[gpu]
            if p.poll() is not None:
                fh.close()
                if p.returncode != 0:
                    raise RuntimeError(f"{label} 失败 (GPU{gpu}),见 _log_*.log")
                print(f"[done] {label} (GPU{gpu})")
                del running[gpu]
                free.append(gpu)

    # ---- 合并 + 清理临时分片 ----
    for cat, sdirs in cat_shards.items():
        score, n = merge(cfg, args.method, cat, sdirs)
        print(f"[merge] {cat}: score={score:.4f} (n={n})")
        for sdir in sdirs:
            shutil.rmtree(sdir, ignore_errors=True)
        for log in common.out_dir(cfg, args.method, cat).glob(f"_log_{cat}_*.log"):
            log.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
