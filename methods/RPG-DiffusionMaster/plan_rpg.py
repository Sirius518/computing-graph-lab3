"""RPG 阶段1:并发规划(网络 I/O,不占 GPU)。

线程池一次性并发调 GPT4(OpenRouter qwen)把每类所有 prompt 规划好,合并已有的分片/统一缓存,
写出统一缓存 rpg_layout_cache/<cat>.json。之后 gen_rpg 只读它、纯 GPU 生成、两卡满载。

须在 RPG-DiffusionMaster 目录、rpg env 运行;先 export OPENAI_API_KEY。
  python plan_rpg.py --phase1 --workers 16 [--limit 5]
"""
import os
import json
import glob
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from mllm import GPT4

LAB = "/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3"
PROMPT_DIR = f"{LAB}/data/prompts"
CACHE_DIR = "rpg_layout_cache"
PHASE1 = ["color", "shape", "texture", "non_spatial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache-dir", default="rpg_layout_cache",
                    help="规划缓存目录;默认主缓存(消融C换规划器时用新目录,不污染主缓存)")
    args = ap.parse_args()
    cats = args.categories or PHASE1
    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)

    for cat in cats:
        prompts = [l for l in open(f"{PROMPT_DIR}/{cat}.txt").read().splitlines() if l.strip()]
        if args.limit > 0:
            prompts = prompts[:args.limit]
        # 合并已有缓存(统一 <cat>.json + 旧分片 <cat>_s*.json),避免重调
        cache = {}
        for f in [f"{cache_dir}/{cat}.json"] + sorted(glob.glob(f"{cache_dir}/{cat}_s*.json")):
            if os.path.exists(f):
                try:
                    cache.update(json.load(open(f)))
                except Exception:
                    pass
        todo = [p for p in prompts if p not in cache]
        print(f"[{cat}] 共 {len(prompts)} 条, 已缓存 {len(cache)}, 待规划 {len(todo)} (workers={args.workers})", flush=True)

        def plan(p):
            try:
                return p, GPT4(p)
            except Exception as e:
                print(f"  [err] {p[:40]}: {type(e).__name__}: {e}", flush=True)
                return p, None

        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(plan, p): p for p in todo}
            for fut in as_completed(futs):
                p, para = fut.result()
                if para is not None:
                    cache[p] = para
                done += 1
                if done % 20 == 0:
                    print(f"  [{cat}] 规划 {done}/{len(todo)}", flush=True)
        json.dump(cache, open(f"{cache_dir}/{cat}.json", "w"), ensure_ascii=False)
        print(f"[{cat}] 完成,统一缓存 {len(cache)} 条 -> {cache_dir}/{cat}.json", flush=True)


if __name__ == "__main__":
    main()
