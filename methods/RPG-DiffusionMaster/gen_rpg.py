"""RPG 生成:对 T2I-CompBench 子集用 SD1.5 RegionalDiffusionPipeline 生图,直接归一化保存。

- 规划(mllm.GPT4 -> OpenRouter qwen)结果缓存到 rpg_layout_cache/<cat>.json,4 个 seed 复用 1 次 API。
- 图片直接存成统一命名 data/images/rpg/<cat>/samples/<prompt>_<idx:06d>.png(对齐 sd15_baseline)。
- seed 用 idx+1(1..4)规避 RegionalDiffusion_base 的 `if seed>0` 坑(seed=0 不生效)。
- 支持 --skip-prompts/--num-prompts 做 2 卡分片;--limit 取前 N 条做冒烟。

须在 RPG-DiffusionMaster 目录、rpg env 运行;先 export OPENAI_API_KEY 和 HF_HOME。
  python gen_rpg.py --categories color --limit 5
  CUDA_VISIBLE_DEVICES=0 python gen_rpg.py --phase1 --skip-prompts 0  --num-prompts 50
"""
import os
import json
import argparse

import torch
from RegionalDiffusion_base import RegionalDiffusionPipeline
from diffusers.schedulers import DPMSolverMultistepScheduler
from mllm import GPT4

LAB = "/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3"
PROMPT_DIR = f"{LAB}/data/prompts"
OUT_DIR = f"{LAB}/data/images/rpg"
CACHE_DIR = "rpg_layout_cache"
PHASE1 = ["color", "shape", "texture", "non_spatial"]


def load_pipe():
    print("加载 SD1.5 RegionalDiffusionPipeline...")
    pipe = RegionalDiffusionPipeline.from_pretrained(
        "sd-legacy/stable-diffusion-v1-5", torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception as e:
        print("xformers 不可用,跳过:", e)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--skip-prompts", type=int, default=0)
    ap.add_argument("--num-prompts", type=int, default=0)   # 0=到末尾
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.0)
    # ↓ 消融用,默认值保持原行为(逐字节等价现状)
    ap.add_argument("--base-ratio", type=float, default=None,
                    help="区域vs整图主导旋钮;None=沿用默认0.5(消融D base_ratio扫描)")
    ap.add_argument("--output-method", default="rpg",
                    help="产物落 data/images/<output-method>/;默认 rpg(消融用新名隔离)")
    ap.add_argument("--cache-dir", default="rpg_layout_cache",
                    help="规划缓存目录;默认主缓存只读(消融C换规划器用新目录)")
    args = ap.parse_args()
    cats = args.categories or PHASE1

    out_dir = f"{LAB}/data/images/{args.output_method}"
    cache_dir = args.cache_dir
    base_ratio = args.base_ratio if args.base_ratio is not None else 0.5
    print(f"[cfg] output_method={args.output_method} cache_dir={cache_dir} base_ratio={base_ratio}")

    os.makedirs(cache_dir, exist_ok=True)
    pipe = load_pipe()

    for cat in cats:
        prompts = [l for l in open(f"{PROMPT_DIR}/{cat}.txt").read().splitlines() if l.strip()]
        if args.limit > 0:
            prompts = prompts[:args.limit]
        start = args.skip_prompts
        end = start + args.num_prompts if args.num_prompts > 0 else len(prompts)
        end = min(end, len(prompts))

        cache_path = f"{cache_dir}/{cat}.json"  # 读 plan_rpg 写好的统一缓存(只读, 2卡无 race)
        cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
        sdir = f"{out_dir}/{cat}/samples"
        os.makedirs(sdir, exist_ok=True)

        for i in range(start, end):
            prompt = prompts[i]
            # ---- 规划(优先用 plan_rpg 统一缓存; 极少数漏的现调, 不回写避免 2卡 race)----
            if prompt in cache:
                para = cache[prompt]
            else:
                para = GPT4(prompt)
            # ---- 4 个 seed 区域扩散 ----
            for idx in range(args.seeds):
                out = f"{sdir}/{prompt}_{idx:06d}.png"
                if os.path.exists(out):
                    continue
                try:
                    img = pipe(prompt=para['Regional Prompt'], split_ratio=para['Final split ratio'],
                               base_prompt=prompt, base_ratio=base_ratio, batch_size=1,
                               num_inference_steps=args.steps, height=512, width=512,
                               guidance_scale=args.guidance, seed=idx + 1).images[0]
                    img.save(out)
                except Exception as e:
                    print(f"[err] {cat} '{prompt[:40]}' seed{idx}: {type(e).__name__}: {e}")
            print(f"[{cat}] {i + 1}/{len(prompts)}: {prompt[:50]}")
    print("RPG 生成完成。")


if __name__ == "__main__":
    main()
