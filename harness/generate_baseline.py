"""baseline：用纯 SD1.5（无任何组合方法）为子集生成图片。

输出布局与评测器对齐：
    <images_dir>/sd15_baseline/<category>/samples/<prompt>_<idx>.png

需在 A100（CUDA）环境运行；torch/diffusers 在 main() 内惰性导入，
因此本机仅 --help / 静态检查不需要这些依赖。

用法：
    python -m harness.generate_baseline --phase1
    python -m harness.generate_baseline --categories color shape
"""
from __future__ import annotations

import argparse

from harness import common

METHOD = "sd15_baseline"


def _categories(cfg, args) -> list[str]:
    if args.categories:
        return args.categories
    if args.phase1:
        return list(cfg["benchmark"]["phase1_categories"])
    return list(cfg["benchmark"]["categories"].keys())


def main() -> None:
    ap = argparse.ArgumentParser(description="纯 SD1.5 baseline 生成")
    ap.add_argument("--config", default=None)
    ap.add_argument("--phase1", action="store_true")
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    bm = cfg["base_model"]
    seeds = list(cfg["experiment"]["seed_list"])

    # 惰性导入：仅在真正生成时才需要 GPU 依赖
    import torch
    from diffusers import StableDiffusionPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"加载 SD1.5: {bm['sd15_id']}  (device={device}, dtype={dtype})")
    pipe = StableDiffusionPipeline.from_pretrained(bm["sd15_id"], torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    for cat in _categories(cfg, args):
        pfile = common.prompts_file(cfg, cat)
        if not pfile.exists():
            print(f"[跳过] 无子集文件 {pfile}（先跑 sample_prompts）")
            continue
        prompts = common.read_prompts(pfile)
        sdir = common.samples_dir(cfg, METHOD, cat)
        sdir.mkdir(parents=True, exist_ok=True)
        print(f"[{cat}] {len(prompts)} prompts × {len(seeds)} seeds -> {sdir}")

        for prompt in prompts:
            for idx, seed in enumerate(seeds):
                out = sdir / common.image_name(prompt, idx)
                if out.exists():
                    continue
                g = torch.Generator(device=device).manual_seed(int(seed))
                image = pipe(
                    prompt,
                    height=bm["height"], width=bm["width"],
                    num_inference_steps=bm["num_inference_steps"],
                    guidance_scale=bm["guidance_scale"],
                    generator=g,
                ).images[0]
                image.save(out)
    print("baseline 生成完成。")


if __name__ == "__main__":
    main()
