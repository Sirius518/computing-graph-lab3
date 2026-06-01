"""CLIPScore (non-spatial) —— transformers 后端等价实现。

原 T2I-CompBench `CLIPScore_eval/CLIP_similarity.py` 用 openai-clip 包的
`clip.load("ViT-B/32")`，权重从 openai 的 azureedge CDN 下载；该 CDN 在本机
不可达(代理/直连均 000)。本脚本改用 transformers 的 `openai/clip-vit-base-patch32`
(HuggingFace，走代理可达)——与 openai-clip **同一份权重**，算的图文 cosine
**数值等价**，彻底绕开不通的 CDN。

输入/输出契约与原脚本完全一致(harness 与 _parse_score 无需改动)：
  读  <outpath>/samples/<prompt>_<idx>.png
  写  <outpath>/annotation_clip/vqa_result.json  = [{"question_id":i,"answer":cosine}, ...]
  写  <outpath>/annotation_clip/score_avg.txt

用法(与原脚本一致)：
  python CLIP_similarity_hf.py --outpath <dir-containing-samples>
"""
import os
import json
import argparse

import torch
from PIL import Image
import spacy
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"
nlp = spacy.load("en_core_web_sm")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outpath", type=str, required=True,
                   help="读 samples/ 并输出分数的目录")
    p.add_argument("--complex", type=lambda s: s.lower() in ("1", "true", "yes"),
                   default=False, help="complex 类:编码前去掉形容词(与原脚本一致)")
    return p.parse_args()


def main():
    args = parse_args()
    outpath = args.outpath
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)

    image_folder = os.path.join(outpath, "samples")
    file_names = os.listdir(image_folder)
    file_names.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))  # 与原脚本一致

    total = []
    for cnt, file_name in enumerate(file_names, 1):
        image = Image.open(os.path.join(image_folder, file_name)).convert("RGB")
        prompt = file_name.split("_")[0]
        if args.complex:
            doc = nlp(prompt)
            prompt = " ".join(t.text for t in doc if t.pos_ != "ADJ")  # 去形容词

        inputs = processor(text=[prompt], images=image, return_tensors="pt",
                           padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model(**inputs)
            img = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
            txt = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
            cosine = (img @ txt.T).squeeze().item()  # 归一化 cosine == openai-clip 口径
        total.append(cosine)
        if cnt % 100 == 0:
            print(f"CLIP image-text: {cnt} prompt(s) processed")

    sim_dict = [{"question_id": i, "answer": total[i]} for i in range(len(total))]
    # 额外落一份 per-image 映射(question_id -> 图片文件名),供下游 per-prompt 分析把
    # 分数对回 prompt。原脚本不输出映射,且 question_id 顺序依赖 listdir(file_names),
    # 不写出来就无法复原(prompt,seed)。test 与 result 同源于 file_names,天然对齐。
    # 向后兼容:仅新增 vqa_test.json,不改 vqa_result.json / score_avg 口径。
    test_dict = [{"question_id": i, "image": file_names[i]} for i in range(len(file_names))]
    savepath = os.path.join(outpath, "annotation_clip")
    os.makedirs(savepath, exist_ok=True)
    with open(os.path.join(savepath, "vqa_result.json"), "w") as f:
        json.dump(sim_dict, f)
    with open(os.path.join(savepath, "vqa_test.json"), "w") as f:
        json.dump(test_dict, f)
    avg = sum(total) / len(total) if total else 0.0
    with open(os.path.join(savepath, "score_avg.txt"), "w") as f:
        f.write("score avg:" + str(avg))
    print(f"save to {savepath}")
    print("score avg:", avg)


if __name__ == "__main__":
    main()
