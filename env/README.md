# 环境搭建 recipe（在 A100 / Linux+CUDA 上执行）

> 各框架依赖差异大，**每个用独立 conda 环境**，互不污染。评测器再单独一个环境。
> 下面的"已知坑/修复"来自对各仓库 issue 的核实，照做能省很多时间。

---

## 0) 通用
```bash
# 项目根目录下
mkdir -p methods
# 大模型权重走 HF 缓存；如需登录（Llama-2 等 gated 模型）：
huggingface-cli login
```

---

## 1) 评测器：T2I-CompBench（最先搭，Phase 1）
```bash
cd methods
git clone https://github.com/Karine-Huang/T2I-CompBench
cd T2I-CompBench
conda create -n compbench python=3.9 -y && conda activate compbench
# 仓库自带 diffusers.zip，按其 README 安装；再装 requirements
pip install -r requirements.txt
```
- **Phase 1（BLIP-VQA + CLIP）不需要 detectron2**，先把这两条跑通。
  - 属性（颜色/形状/纹理）→ `BLIPvqa_eval/BLIP_vqa.py`
  - 非空间关系 → `CLIPScore_eval/CLIP_similarity.py`
- **Phase 2** 才需要 UniDet：装 detectron2（最大的坑），下 UniDet 权重
  （`Unified_learned_OCIM_RS200_6x+2x.pth` + MiDaS + 一个 gdown 文件）。
  - 已知坑 #29：detectron2 在新卡(CUDA12)上编译 `mismatch 11.7`；优先匹配 CUDA 版本，或用 conda 装匹配的 cudatoolkit。
- 核对 `examples/dataset/` 里各子类 txt 的**真实文件名**，更新 `harness/config.yaml`。

## 2) baseline：SD1.5（diffusers）
```bash
conda create -n sd15 python=3.10 -y && conda activate sd15
pip install "torch" "diffusers>=0.27" transformers accelerate safetensors pyyaml
# 注意 runwayml/stable-diffusion-v1-5 已下架，config 里已用 sd-legacy 镜像
```
跑：`python -m harness.generate_baseline --phase1`

## 3) LMD+（② 布局，最友好）
```bash
cd methods && git clone https://github.com/TonyLianLong/LLM-groundedDiffusion
cd LLM-groundedDiffusion
conda create -n lmd python=3.10 -y && conda activate lmd
pip install -r requirements.txt
```
- **已知坑**：必须严格 `diffusers==0.18.0`；`requirements.txt` 里 `--extra-index-url .../cu113` 与 torch2.0 不匹配，改成你 CUDA 对应的 index。
- **省心点**：仓库 `cache/` 自带 GPT-3.5/4 的布局缓存 → **可不接 LLM、零 API** 直接跑 SD1.5 的 stage-2 生成。
- 用 SD1.5 + LMD+ 路径（GLIGEN 适配器 `longlian/lmd_plus`），与我们锚定的底座一致。

## 4) RPG（③ 规划）
```bash
cd methods && git clone https://github.com/YangLing0818/RPG-DiffusionMaster
cd RPG-DiffusionMaster
conda create -n rpg python=3.9 -y && conda activate rpg
pip install -r requirements.txt   # 已 pin: torch2.2.2 / diffusers0.27.2 ...
# 按其 README 再 clone diffusers
```
- **走 SD1.5 路径**（`RegionalDiffusionPipeline`）——SDXL 路径有 #41 版本兼容 bug。
- 规划器：本地 Llama-2-13B（A100 跑得动，免 API）；或把 OpenAI 客户端 base_url 指向免费兼容端点。
- 本身**不带评测代码** → 生成后图片归一化进我们的 `data/images/rpg/<cat>/samples/`，再用统一 evaluate。

## 5) LayoutGPT（② 布局，可选第 3 个）
```bash
cd methods && git clone https://github.com/weixi-feng/LayoutGPT
cd LayoutGPT
# 用其 environment.yml（已 pin openai==0.27.x）；若用 requirements.txt 必须 pin openai==0.28
```
- **只做 2D 分支**（`run_layoutgpt_2d.py`，`--llm_type llama-13b` 本地规划器免 API）；**跳过 3D/ATISS/Blender**（GPT-only 且 bug 多）。
- 需要 GLIGEN(SD1.4) 文生图权重 + GLIP 评测权重。

---

## 外部方法输出 → 统一布局
各框架用自己的脚本生成后，把图片**重命名并放入**：
```
data/images/<method>/<category>/samples/<prompt>_<idx:06d>.png
```
（命名规则见 `harness/common.py:image_name`，与 T2I-CompBench 评测脚本一致）
之后统一用 `python -m harness.evaluate --method <method> ...` 打分。
