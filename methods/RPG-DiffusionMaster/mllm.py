import requests
import json
import os
from transformers import AutoTokenizer
import transformers
import torch
import re
import torch
from transformers import LlamaForCausalLM, LlamaTokenizer


def GPT4(prompt, key=None):
    # 接 OpenRouter(OpenAI 兼容);model 用 qwen,key 走环境变量 OPENAI_API_KEY,关 reasoning(规划是结构化任务)。
    url = "https://openrouter.ai/api/v1/chat/completions"
    api_key = key or os.environ["OPENAI_API_KEY"]
    with open('template/template.txt', 'r') as f:
        template=f.readlines()
    user_textprompt=f"Caption:{prompt} \n Let's think step by step:"

    textprompt= f"{' '.join(template)} \n {user_textprompt}"

    payload = json.dumps({
    # 默认 qwen-max;消融C换规划器只需 export RPG_PLANNER_MODEL=<弱模型>,不改代码
    "model": os.environ.get("RPG_PLANNER_MODEL", "qwen/qwen3.7-max"),
    "messages": [
        {
            "role": "user",
            "content": textprompt
        }
    ],
    "reasoning": {"enabled": False},
    "max_tokens": 8000,
    })
    headers = {
    'Accept': 'application/json',
    'Authorization': f'Bearer {api_key}',
    'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
    'Content-Type': 'application/json'
    }
    print('waiting for LLM (OpenRouter) response')
    response = requests.request("POST", url, headers=headers, data=payload)
    obj=response.json()
    text=obj['choices'][0]['message']['content']
    print(text)
    # Extract the split ratio and regional prompt

    return get_params_dict(text, fallback_prompt=prompt)

def local_llm(prompt,version,model_path=None):
    if model_path==None:
        model_id = "Llama-2-13b-chat-hf" 
    else:
        model_id=model_path
    print('Using model:',model_id)
    tokenizer = LlamaTokenizer.from_pretrained(model_id)
    model = LlamaForCausalLM.from_pretrained(model_id, load_in_8bit=False, device_map='auto', torch_dtype=torch.float16)
    with open('template/template.txt', 'r') as f:
        template=f.readlines()
    user_textprompt=f"Caption:{prompt} \n Let's think step by step:"
    textprompt= f"{' '.join(template)} \n {user_textprompt}"
    model_input = tokenizer(textprompt, return_tensors="pt").to("cuda")
    model.eval()
    with torch.no_grad():
        print('waiting for LLM response')
        res = model.generate(**model_input, max_new_tokens=1024)[0]
        output=tokenizer.decode(res, skip_special_tokens=True)
        output = output.replace(textprompt,'')
    return get_params_dict(output)

def get_params_dict(output_text, fallback_prompt=None):
    response = output_text
    # Find Final split ratio(放宽容忍空格;失败回退单区 "1")
    split_ratio_match = re.search(r"Final split ratio:\s*([\d.,;\s]+)", response)
    if split_ratio_match:
        final_split_ratio = split_ratio_match.group(1).strip().replace(" ", "")
        print("Final split ratio:", final_split_ratio)
    else:
        print("Final split ratio not found -> 回退单区 '1'")
        final_split_ratio = "1"
    # Find Regional Prompt(失败回退原 caption 作单区)
    prompt_match = re.search(r"Regional Prompt:\s*(.*?)(?=\n\n|\Z)", response, re.DOTALL)
    if prompt_match:
        regional_prompt = prompt_match.group(1).strip()
        print("Regional Prompt:", regional_prompt)
    else:
        print("Regional Prompt not found -> 回退原 caption")
        regional_prompt = fallback_prompt if fallback_prompt else response.strip()

    # 区域数与 split_ratio 网格不符 -> 回退单区(避免 attention 切片越界 / NameError)
    try:
        n_regions = sum(len(row.split(",")) for row in final_split_ratio.split(";") if row)
        n_break = len([s for s in regional_prompt.split("BREAK") if s.strip()])
        if n_break != n_regions:
            print(f"区域数不符(split={n_regions} vs BREAK={n_break}) -> 回退单区")
            final_split_ratio = "1"
            regional_prompt = fallback_prompt if fallback_prompt else regional_prompt.replace("BREAK", " ").strip()
    except Exception as e:
        print(f"split_ratio 校验异常 {e} -> 回退单区")
        final_split_ratio = "1"
        regional_prompt = fallback_prompt if fallback_prompt else regional_prompt

    # 最终保险:RPG 的 matrixdealer 要求 regional_prompt 含 BREAK(≥2区),
    # 单区(无 BREAK / split 只有单值)会触发 split_ratio2 UnboundLocalError。
    # 统一兜底成水平 2 区、两区同用 caption,等效整图按 caption 生成。
    if ("BREAK" not in regional_prompt) or (("," not in final_split_ratio) and (";" not in final_split_ratio)):
        base = (fallback_prompt or regional_prompt.replace("BREAK", " ")).strip()
        final_split_ratio = "1,1"
        regional_prompt = f"{base} BREAK {base}"

    image_region_dict = {'Final split ratio': final_split_ratio, 'Regional Prompt': regional_prompt}
    return image_region_dict
