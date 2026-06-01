#!/usr/bin/env bash
# 预下载 Phase 1 的 3 个小模型到「个人盘」（跨节点持久）。走代理（三个点实测代理 200）。
#   bash env/download_phase1_models.sh
set -u
source /inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan/fudan-lab/graph-lab/lab-3/env/project_env.sh
# 全程直连，不走代理（curl 与 huggingface_hub 都靠 env 代理变量，unset 即直连）
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# HF 官方站 LFS 直连被卡，改用 hf-mirror 镜像（实测直连 200，含 LFS）
export HF_ENDPOINT=https://hf-mirror.com
echo "[net] 已禁用代理，全程直连；HF 经镜像 $HF_ENDPOINT"

BLIP_DIR="$TORCH_HOME/hub/checkpoints"
mkdir -p "$BLIP_DIR" "$CLIP_CACHE" "$HF_HOME"

ok=0; fail=0
note() { echo "[$(date +%H:%M:%S)] $*"; }

# ---------- 1) BLIP-VQA 权重 (~1.4GB) -> torch hub 缓存 ----------
note "下载 BLIP-VQA model_base_vqa_capfilt_large.pth ..."
BLIP_PATH="$BLIP_DIR/model_base_vqa_capfilt_large.pth"
if [ -s "$BLIP_PATH" ]; then
  note "  已存在，跳过 ($(du -h "$BLIP_PATH" | cut -f1))"
else
  curl -fL --retry 3 --connect-timeout 15 -o "$BLIP_PATH" \
    https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth \
    && { note "  ✅ BLIP OK ($(du -h "$BLIP_PATH" | cut -f1))"; ok=$((ok+1)); } \
    || { note "  ❌ BLIP 失败"; rm -f "$BLIP_PATH"; fail=$((fail+1)); }
fi

# ---------- 2) CLIP ViT-B/32 (~350MB) -> 个人盘 clip 缓存 ----------
note "下载 CLIP ViT-B-32.pt ..."
CLIP_PATH="$CLIP_CACHE/ViT-B-32.pt"
if [ -s "$CLIP_PATH" ]; then
  note "  已存在，跳过 ($(du -h "$CLIP_PATH" | cut -f1))"
else
  curl -fL --retry 3 --connect-timeout 15 -o "$CLIP_PATH" \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    && { note "  ✅ CLIP OK ($(du -h "$CLIP_PATH" | cut -f1))"; ok=$((ok+1)); } \
    || { note "  ❌ CLIP 失败"; rm -f "$CLIP_PATH"; fail=$((fail+1)); }
fi

# ---------- 3+4) bert tokenizer + SD1.5 via HF 镜像 ----------
# 用独立 .py 文件跑：`conda run python - <<heredoc` 不转发 stdin，会空跑假成功（踩过坑）
note "下载 bert tokenizer + SD1.5（HF 镜像直连）... 这步是大头(~5GB)"
conda run -n sd15 python "$PROJECT_ROOT/env/_dl_hf.py" \
  && { note "  ✅ bert + SD1.5 OK"; ok=$((ok+1)); } \
  || { note "  ❌ bert/SD1.5 失败"; fail=$((fail+1)); }

note "===== 下载汇总：成功段=$ok 失败段=$fail ====="
note "落盘检查："
du -sh "$TORCH_HOME" "$CLIP_CACHE" "$HF_HOME" 2>/dev/null
