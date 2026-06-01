import os
import json
import requests

RPG = "/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3/methods/RPG-DiffusionMaster"
tmpl = open(f"{RPG}/template/template.txt").read()
p = "a circular clock and a triangular wall art"
txt = tmpl + " \n Caption:" + p + " \n Let's think step by step:"
key = os.environ["OPENAI_API_KEY"]


def call(max_tokens=None):
    body = {"model": "qwen/qwen3.7-max",
            "messages": [{"role": "user", "content": txt}],
            "reasoning": {"enabled": False}}
    if max_tokens:
        body["max_tokens"] = max_tokens
    r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                      headers={"Authorization": "Bearer " + key},
                      json=body, timeout=90)
    o = r.json()
    ch = o["choices"][0]
    c = ch["message"]["content"]
    print(f"  max_tokens={max_tokens}: finish_reason={ch.get('finish_reason')!r}, "
          f"out_tokens={o.get('usage', {}).get('completion_tokens')}, "
          f"有Final_split={('Final split ratio' in c)}, 有BREAK={('BREAK' in c)}")
    print(f"    末尾: {c[-90:]!r}")


print("=== 当前配置(不设 max_tokens, 与跑全量时一致)===")
call(None)
print("=== 对照(显式 max_tokens=8000)===")
call(8000)

print("=== 缓存里 clock 那条(看 regional 是否完整/有两区)===")
cache = json.load(open(f"{RPG}/rpg_layout_cache/shape.json"))
for k, v in cache.items():
    if "clock" in k.lower():
        print(f"  SR={v['Final split ratio']!r}")
        print(f"  RP={v['Regional Prompt']!r}")
        break
