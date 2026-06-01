"""诊断 RPG 丢物体根因:对同一条(规划完整的)prompt 用不同 base_ratio 生成,
看哪个 base_ratio 能保住两个物体。base_ratio 高=整体 caption 主导,低=分区主导。"""
import os
import json
import torch
from RegionalDiffusion_base import RegionalDiffusionPipeline
from diffusers.schedulers import DPMSolverMultistepScheduler

RPG = "/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3/methods/RPG-DiffusionMaster"
OUT = "/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3/diag_rpg"
os.makedirs(OUT, exist_ok=True)

c = json.load(open(f"{RPG}/rpg_layout_cache/shape.json"))
prompt = sr = rp = None
for k, v in c.items():
    if "clock" in k.lower():
        prompt, sr, rp = k, v["Final split ratio"], v["Regional Prompt"]
        break
print("prompt:", prompt, "| SR:", sr, flush=True)

pipe = RegionalDiffusionPipeline.from_pretrained(
    "sd-legacy/stable-diffusion-v1-5", torch_dtype=torch.float16,
    safety_checker=None, requires_safety_checker=False).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)

for br in [0.1, 0.3, 0.5, 0.7]:
    img = pipe(prompt=rp, split_ratio=sr, base_prompt=prompt, base_ratio=br,
               batch_size=1, num_inference_steps=20, height=512, width=512,
               guidance_scale=7.0, seed=1).images[0]
    img.save(f"{OUT}/clock_br{br}.png")
    print("saved base_ratio", br, flush=True)
print("DONE", flush=True)
