# 环境搭建结果记录（2026-05-30 执行）

> 按 `ENV_SETUP_PLAN.md` 执行的实际结果。4 个 conda env 软件层**全部就绪、import 全部干净**。
> 本节点是**下载节点、无 GPU**，故 `torch.cuda.is_available()` 一律 False（预期）；
> GPU 验收延到有卡节点，跑 `bash env/verify_gpu.sh`。

## 入口
- 统一脚本：`source env/project_env.sh`（设代理 + 清华 pip 源 + conda + HF_HOME，并切到我们自己的 base）
- conda 安装位置：`/inspire/.../ynan/miniconda3`（独立，不碰 xfli 的）
- channel：`$MINICONDA/.condarc` 指向清华 conda-forge 镜像

## ⚠️ 与旧 plan 不同的网络现实（实测，2026-05-30）
旧 plan 记录这些走代理可达，**现在走代理全部 000 被拦，但直连(关代理) 200**：
| 资源 | 走代理 | 直连 | 对策 |
|---|---|---|---|
| `repo.anaconda.com`(miniconda) | ❌000 | ✅200 | 改用清华 miniconda 镜像（走代理可达）下载 |
| `download.pytorch.org`(torch wheel) | ❌000 | ✅200 | **装 torch 时关代理**：`http_proxy= https_proxy= pip install ... --index-url .../cuXXX` |
| `conda.anaconda.org`(conda-forge) | ❌000 | — | conda channel 改指清华 `mirrors.tuna.../anaconda/cloud/conda-forge` |
| 清华 pip / 清华 anaconda 镜像 / github / huggingface.co | ✅200 | — | 正常走代理 |

清华**没有** pytorch wheel 镜像（`/pytorch-wheels/` 404），所以 torch 只能官方源 + 关代理。

## 4 个环境最终状态
| env | python | torch | 关键包 | 判定 |
|---|---|---|---|---|
| **compbench** | 3.9 | 2.0.1+cu118 | spacy 3.5.3 / transformers 4.30.2 / numpy 1.25.0 / clip(git) / en_core_web_sm 3.5.0 | 软件 PASS |
| **sd15** | 3.10 | 2.2.2+cu121 | diffusers 0.27.2 / transformers 4.40.2 / accelerate 0.29.3 / hub 0.22.2 / numpy 1.26.4 | 软件 PASS |
| **lmd** | 3.10 | 2.0.1+cu118 | diffusers **0.18.0**(严格) / transformers 4.29.2 / accelerate 0.18.0 / hub 0.16.4 / numpy 1.26.4 | 软件 PASS |
| **rpg** | 3.9 | 2.2.2+cu121 | diffusers 0.27.2 / transformers 4.39.3 / xformers 0.0.25.post1 / numpy 1.23.0 | 软件 PASS |

torch cuda 版本与 plan 一致：compbench/lmd=cu118，sd15/rpg=cu121。

## 各 env 为跑通而做的「计划外」修复（重要，排障时看这里）
**compbench**
- 清华源不托管 `en-core-web-sm` → 改用 spaCy 官方 github release wheel 直装（代理可达）3.5.0。

**sd15**（按原脚本会装出 3 处不兼容，已钉定修复）
- `numpy<2`(1.26.4)：numpy 2.x 与 torch 2.2.2 ABI 不兼容（`_ARRAY_API not found`）。
- `diffusers==0.27.2`：默认装成 0.38.0 会 `torch has no attribute 'xpu'`。
- `huggingface_hub 0.22.2 / transformers 4.40.2 / accelerate 0.29.3`：0.27.2 需要 `cached_download`，新版 hub 已删。

**lmd**（为让 diffusers 0.18.0 真能 import，额外修 4 处）
- `setuptools<81`(80.10.2)：新版删了 `pkg_resources`，老 accelerate 0.18.0 仍 import 它。
- `huggingface_hub 0.16.4`：diffusers 0.18.0 需 `cached_download`。
- `gradio_client 0.2.7`(--no-deps)：默认 2.5.0 强制 hub≥0.19.3，与上面冲突。
- `numpy<2` + `opencv-python-headless 4.7.0.72`：numpy ABI + headless 容器缺 libGL。
- `pip check` 最终干净。

**rpg**
- 按 README 做了 `git clone diffusers`，但 clone 的是匹配 tag `v0.27.2`、**不执行 `pip install -e .`**（README 未要求，避免 main 覆盖 pin 的 0.27.2）。git 不读环境代理，用 `git -c http.proxy=...` 显式代理才 clone 成功。
- `RegionalDiffusionPipeline` import 报 `libGL.so.1 缺失`（headless）→ `conda install -n rpg -c conda-forge libgl` 修复（apt 镜像经代理 502 不可用）。
- 正确入口：`cd methods/RPG-DiffusionMaster && from RegionalDiffusion_base import RegionalDiffusionPipeline`。

## Phase 1 模型预下载（2026-05-30 完成，全部落个人盘、跨节点持久）
用户要求「不走代理直连」。实测各下载点直连情况：
| 模型 | 落盘 | 大小 | 直连情况 |
|---|---|---|---|
| BLIP-VQA `model_base_vqa_capfilt_large.pth` | `$TORCH_HOME/hub/checkpoints/` | 1.4G | Google Storage 直连✅（先前代理下的，已比对远端字节一致后保留） |
| CLIP `ViT-B-32.pt` | `$CLIP_CACHE/` | 338M | Azure CDN 直连✅ |
| SD1.5 diffusers 全套 + bert tokenizer | `$HF_HOME/hub/` | ~11G(含 .bin/.safetensors 双份) | **HF 官方站 LFS 直连被卡(超时/000)** → 改用 `HF_ENDPOINT=https://hf-mirror.com` 镜像直连✅ |

下载脚本：`env/download_phase1_models.sh`（curl 直连 BLIP/CLIP；`env/_dl_hf.py` 经 HF 镜像下 SD1.5/bert）。
- ⚠️ 踩坑：`conda run -n X python - <<heredoc` **不转发 stdin**，python 空跑会假成功（hf_cache 当时为空却报 ✅）→ 已改为独立 `.py` 文件运行。
- `project_env.sh` 已加 `HF_ENDPOINT=https://hf-mirror.com`，GPU 节点联网校验也走可达镜像。

## 代码改动（Phase 1 必需）
- `harness/evaluate.py`：修 cwd bug——每个 T2I-CompBench 评测脚本以「自身目录」为 cwd 运行（原来用仓库根，BLIP_vqa 的相对 import / `configs/vqa.yaml` 会崩）。
- `methods/T2I-CompBench/CLIPScore_eval/CLIP_similarity.py`：`clip.load(..., download_root=$CLIP_CACHE)`，权重落个人盘而非节点本地 `~/.cache/clip`。

## 待办：到 GPU 节点验收
```bash
bash /inspire/.../ynan/fudan-lab/graph-lab/lab-3/env/verify_gpu.sh
```
期望：4 env 全部 `cuda.is_available = True` 且 device 为 NVIDIA H100。全绿即可进 Phase 1（模型已全部预下，无需再等下载）。

## Phase 1 evaluate 调试(冒烟暴露并修复,2026-05-30)
跑通 SD1.5 baseline 的 BLIP+CLIP 评测时连环踩 4 坑,均已修复+固化(全量流程见 `env/run_phase1.sh`):
1. **`| tee` 掩盖退出码**:`cmd | tee log` 的 exit code 取自 tee(总 0),掩盖真实失败 → 后台跑用 `> log 2>&1` 直接重定向,勿用 tee。
2. **`evaluate.py` 子进程用字面量 `"python"`**:解析到 PATH 里错误的解释器(xfli base 无 spacy)→ `ModuleNotFoundError`。已改 `sys.executable`(固化在 harness/evaluate.py)。
3. **compbench 的 opencv 缺 libGL**:BLIP `import cv2` 报 `libGL.so.1`。已 `pip install opencv-python-headless==4.7.0.72` 替换 opencv-python。
4. **BLIP 评测 HF SSL 抖动**:`BertTokenizer.from_pretrained('bert-base-uncased')` 联网失败 → 评测必须带 `TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1`(权重已预下,bert/clip 用缓存),并设 `HF_HOME=hf_cache` `TORCH_HOME=torch_cache`(BLIP 权重在 torch_cache/hub/checkpoints/)。
5. **CLIP 的 openai CDN(azureedge)不通**:改用 transformers 后端 `CLIPScore_eval/CLIP_similarity_hf.py`(openai/clip-vit-base-patch32,同权重数值等价),evaluate.py 的 clip 已指向它。报告 limitation 注明此等价替代。
6. **性能**:BLIP_vqa.py 对每条 prompt 的 8 个名词短语各重载一次模型(原版设计),全量加载占 ~30%。提速靠 **2 卡并行**(category 分卡,~2×,零代码风险);改脚本(模型加载 8→1)仅省 ~15%、且要验口径,暂不做。
