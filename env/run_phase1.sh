#!/usr/bin/env bash
# =============================================================================
# Phase 1 全量复现:SD1.5 baseline 在 T2I-CompBench 上同口径打分
#   color/shape/texture -> BLIP-VQA   |   non_spatial -> CLIP(transformers 后端)
# 2 卡并行。冒烟阶段踩的 4 个坑的修复已全部固化在此(详见 SETUP_RESULT.md Phase1 段)。
# 用法:  bash env/run_phase1.sh
# =============================================================================
set -u
PROOT=/inspire/qb-ilm/project/qproject-fundationmodel/lixuefeng-253208120280/ynan
LAB=$PROOT/fudan-lab/graph-lab/lab-3
SD15=$PROOT/miniconda3/envs/sd15/bin/python      # 生成环境
CB=$PROOT/miniconda3/envs/compbench/bin/python   # 评测环境
# 权重缓存都在个人盘;离线模式避开本机 HF/CDN 的 SSL 抖动(权重已预下)
export HF_HOME=$PROOT/hf_cache
export TORCH_HOME=$PROOT/torch_cache             # BLIP-VQA 权重在 hub/checkpoints/
export HF_HUB_OFFLINE=1
mkdir -p "$LAB/logs"; cd "$LAB"

echo "[1/4] 抽样每类 100 条(config sample_per_category)..."
$SD15 -m harness.sample_prompts --phase1

echo "[2/4] 2 卡并行生成 1600 张(卡0 color+shape | 卡1 texture+non_spatial)..."
CUDA_VISIBLE_DEVICES=0 $SD15 -u -m harness.generate_baseline --categories color shape        > logs/gen_full_g0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $SD15 -u -m harness.generate_baseline --categories texture non_spatial > logs/gen_full_g1.log 2>&1 &
wait
echo "  图片数: $(find data/images/sd15_baseline -name '*.png' | wc -l) (预期 1600)"

echo "[3/4] 2 卡并行评测(离线模式)..."
export TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 $CB -u -m harness.evaluate --method sd15_baseline --categories color texture     > logs/eval_full_g0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $CB -u -m harness.evaluate --method sd15_baseline --categories shape non_spatial > logs/eval_full_g1.log 2>&1 &
wait

echo "[4/4] 汇总..."
$SD15 -m harness.aggregate --phase1
cat results/summary.md
echo "完成。分数表见 results/summary.{md,csv}"
