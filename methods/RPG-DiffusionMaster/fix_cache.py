"""修复 RPG 统一缓存里会触发 split_ratio2 UnboundLocalError 的单区条目:
无 BREAK 或 split 只有单值的,统一改成水平 2 区(两区同用 caption)。"""
import os
import re
import json
import glob

CACHE_DIR = "rpg_layout_cache"

for f in sorted(glob.glob(f"{CACHE_DIR}/*.json")):
    if re.search(r"_s\d", os.path.basename(f)):   # 跳过旧分片缓存 _s0/_s50(注意 "non_spatial" 也含 "_s",不能用裸子串)
        continue
    c = json.load(open(f))
    n = 0
    for k, v in c.items():
        sr = v.get("Final split ratio", "")
        rp = v.get("Regional Prompt", "")
        if ("BREAK" not in rp) or (("," not in sr) and (";" not in sr)):
            v["Final split ratio"] = "1,1"
            v["Regional Prompt"] = f"{k} BREAK {k}"
            n += 1
    json.dump(c, open(f, "w"), ensure_ascii=False)
    print(f"  {os.path.basename(f)}: 共 {len(c)} 条, 修复单区 {n} 条")
